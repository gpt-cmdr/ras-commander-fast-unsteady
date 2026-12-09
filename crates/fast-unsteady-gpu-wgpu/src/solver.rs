//! Pure-Rust `wgpu` `AoSoA-32` `Fixed64` explicit 2D subgrid Local-Inertial solver (`P08`).

use crate::layout::{
    GpuBatchReport, GpuBoundaryTerm, GpuMeshInput, GpuSolverConfig, GpuSolverInfo,
    HilbertPermutation,
};
use fast_unsteady_accel_abi::AccelError;

#[cfg(feature = "gpu-wgpu")]
mod inner {
    use super::*;
    use crate::backend::select_best_adapter;
    use crate::layout::{
        BC_KIND_CLOSED, BC_KIND_FLUX, BC_KIND_NORMAL_DEPTH, BC_KIND_STAGE, BcTermGpu, CellMetaGpu,
        FACE_FLAG_AXIS_Y, FACE_FLAG_IS_BOUNDARY, FACE_FLAG_ORIENT_NEG, FaceMetaGpu, GHOST_CELL,
        MANNING_ENGLISH_SCALE, PARAM_FLAG_CELL_BUDGET, PARAM_FLAG_ENABLE_LIMITER,
        PARAM_FLAG_RECORD_BC_ACCUM, PARAM_FLAG_USE_VEL, ParamsGpu, VOLUME_QUANTUM_INV,
        WORKGROUP_SIZE, fixed64_to_u64, pack_aosoa32_warps, pack_u8_hints, volume_ft3_to_fixed64,
    };
    use crate::shaders::{WGSL_CELL_LIMIT, WGSL_CELL_UPDATE, WGSL_FACE_FLUX, WGSL_FACE_LIMIT};
    use fast_unsteady_accel_abi::MemoryBudget;
    use std::time::Instant;
    use wgpu::util::DeviceExt;

    /// Words of the `diag` buffer: clamp firings and clamp-created quanta, each a 64-bit
    /// `[lo, hi]` pair.
    const DIAG_WORDS: usize = 4;
    const DIAG_BYTES: u64 = (DIAG_WORDS * 4) as u64;
    /// A cell's outflow sum stays below `2^62` quanta with transfers capped at `2^54`.
    const MAX_FACES_PER_CELL: u32 = 256;

    struct TimestampResources {
        query_set: wgpu::QuerySet,
        resolve_buf: wgpu::Buffer,
        read_buf: wgpu::Buffer,
        period_ns: f64,
    }

    struct BoundaryFaceMap {
        orig_face: usize,
        #[allow(dead_code)]
        gpu_face: usize,
    }

    /// GPU-resident explicit Local-Inertial subgrid solver backed by `wgpu` compute shaders.
    pub struct WgpuExplicitSolver {
        device: wgpu::Device,
        queue: wgpu::Queue,
        info: GpuSolverInfo,
        config: GpuSolverConfig,
        perm: HilbertPermutation,
        datum_ft: f64,

        n_cells: usize,
        n_faces: usize,
        face_wg: u32,
        cell_wg: u32,
        boundary_faces: Vec<BoundaryFaceMap>,

        // Pipelines & bind groups.
        face_flux_pipeline: wgpu::ComputePipeline,
        cell_limit_pipeline: wgpu::ComputePipeline,
        face_limit_pipeline: wgpu::ComputePipeline,
        cell_update_pipeline: wgpu::ComputePipeline,
        face_flux_bg: wgpu::BindGroup,
        cell_limit_bg: wgpu::BindGroup,
        face_limit_bg: wgpu::BindGroup,
        cell_update_bg: wgpu::BindGroup,

        // Writable / readable device buffers.
        params_buf: wgpu::Buffer,
        bc_terms_buf: wgpu::Buffer,
        bc_accum_buf: wgpu::Buffer,
        cell_source_buf: wgpu::Buffer,
        face_qu_buf: wgpu::Buffer,
        cell_vol_u64_buf: wgpu::Buffer,
        cell_z_buf: wgpu::Buffer,
        diag_buf: wgpu::Buffer,
        cell_source_total_buf: wgpu::Buffer,

        // Persistent staging readback buffers (zero per-step allocations).
        vol_read_buf: wgpu::Buffer,
        z_read_buf: wgpu::Buffer,
        qu_read_buf: wgpu::Buffer,
        bc_accum_read_buf: wgpu::Buffer,
        diag_read_buf: wgpu::Buffer,
        source_total_read_buf: wgpu::Buffer,
        ts: Option<TimestampResources>,

        // Host copies of source rates (GPU order) and zeroed BC accum staging.
        source_gpu_f32: Vec<f32>,
        has_nonzero_source: bool,
        bc_terms_host: Vec<BcTermGpu>,
        bc_accum_zero: Vec<[u32; 4]>,

        // Native-order host state (updated on `new` and `readback_state`).
        stage: Vec<f64>,
        volume: Vec<f64>,
        discharge: Vec<f64>,
        velocity: Vec<f64>,
        initial_total_volume_u128: u128,
        total_volume_u128: u128,
        clamp_firings: u64,
        clamp_created_quanta: u128,

        // Static mesh data retained only for `initialize_manning_equilibrium_velocity`.
        cell_min_elev_gpu: Vec<f32>,
        face_meta_gpu: Vec<FaceMetaGpu>,
        face_htab_packed: crate::layout::AoSoA32Packed<[f32; 4]>,
    }

    impl WgpuExplicitSolver {
        /// Construct and upload a 2D subgrid mesh onto the best available `wgpu` hardware GPU.
        ///
        /// Enforces [`MemoryBudget`] admission BEFORE allocating VRAM buffers.
        pub fn new(
            mesh: &GpuMeshInput,
            initial_stage: &[f64],
            config: GpuSolverConfig,
        ) -> Result<Self, AccelError> {
            mesh.validate().map_err(AccelError::Backend)?;
            config.validate().map_err(AccelError::Backend)?;

            let n_cells = mesh.physical_cell_count;
            let n_faces = mesh.face_count;
            if initial_stage.len() != n_cells {
                return Err(AccelError::Backend(format!(
                    "initial_stage length {} disagrees with physical_cell_count {n_cells}",
                    initial_stage.len()
                )));
            }

            let (adapter, adapter_info) = select_best_adapter()?;

            // 1. Hilbert spatial renumbering (or identity when disabled).
            let perm = HilbertPermutation::build(
                &mesh.cell_center_x,
                &mesh.cell_center_y,
                &mesh.face_cell_a,
                &mesh.face_cell_b,
                config.enable_hilbert,
            );

            // 2. Global elevation datum so local-datum `f32` stages keep full mantissa precision
            //    even at high NAVD88 elevations (e.g. +5,280 ft Denver).
            let mut datum_ft = f64::INFINITY;
            for &z in &mesh.cell_min_elev {
                let zd = f64::from(z);
                if zd.is_finite() && zd < datum_ft {
                    datum_ft = zd;
                }
            }
            for &z in &mesh.face_min_elev {
                let zd = f64::from(z);
                if zd.is_finite() && zd < datum_ft {
                    datum_ft = zd;
                }
            }
            if !datum_ft.is_finite() {
                datum_ft = 0.0;
            }

            // 3. Build GPU-ordered cell HTABs (normalized to >= 2 knots) and pack into AoSoA-32.
            let mut cell_curves: Vec<Vec<[f32; 2]>> = Vec::with_capacity(n_cells);
            for gpu_c in 0..n_cells {
                let orig_c = perm.gpu_to_orig_cell[gpu_c];
                let z0 = f64::from(mesh.cell_min_elev[orig_c]);
                let a_surf = f64::from(mesh.cell_surface_area[orig_c]).max(1e-6);
                let start = mesh.cell_htab_offsets[orig_c] as usize;
                let end = mesh.cell_htab_offsets[orig_c + 1] as usize;
                let mut curve = Vec::with_capacity((end - start).max(2));
                if end > start {
                    for k in start..end {
                        let dz = (f64::from(mesh.cell_htab_elev[k]) - z0).max(0.0) as f32;
                        let vol = mesh.cell_htab_volume[k].max(0.0);
                        curve.push([dz, vol]);
                    }
                }
                if curve.is_empty() {
                    curve.push([0.0, 0.0]);
                    curve.push([1.0, a_surf as f32]);
                } else if curve.len() == 1 {
                    let [dz0, v0] = curve[0];
                    curve.push([dz0 + 1.0, v0 + a_surf as f32]);
                }
                cell_curves.push(curve);
            }
            let cell_htab_packed = pack_aosoa32_warps(&cell_curves);

            // 4. Build GPU-ordered face HTABs (normalized to >= 2 knots) and pack into AoSoA-32.
            let manning_override_eng = config
                .manning_n_override
                .map(|n_si| (n_si * MANNING_ENGLISH_SCALE) as f32);
            let mut face_curves: Vec<Vec<[f32; 4]>> = Vec::with_capacity(n_faces);
            for gpu_f in 0..n_faces {
                let orig_f = perm.gpu_to_orig_face[gpu_f];
                let z0 = f64::from(mesh.face_min_elev[orig_f]);
                let len = f64::from(mesh.face_length[orig_f]).max(1e-6);
                let start = mesh.face_htab_offsets[orig_f] as usize;
                let end = mesh.face_htab_offsets[orig_f + 1] as usize;
                let mut curve = Vec::with_capacity((end - start).max(2));
                if end > start {
                    for k in start..end {
                        let dz = (f64::from(mesh.face_htab_elev[k]) - z0).max(0.0) as f32;
                        let area = mesh.face_htab_area[k].max(0.0);
                        let perim = mesh.face_htab_perimeter[k].max(0.0);
                        let rad = if perim > 0.0 { area / perim } else { 0.0 };
                        let n_eng = manning_override_eng.unwrap_or_else(|| {
                            (f64::from(mesh.face_htab_manning_n[k]) * MANNING_ENGLISH_SCALE) as f32
                        });
                        curve.push([dz, area, rad, n_eng]);
                    }
                }
                if curve.is_empty() {
                    let n_eng =
                        manning_override_eng.unwrap_or((0.035 * MANNING_ENGLISH_SCALE) as f32);
                    curve.push([0.0, 0.0, 0.0, n_eng]);
                    curve.push([1.0, len as f32, 1.0, n_eng]);
                } else if curve.len() == 1 {
                    let [dz0, a0, _, n0] = curve[0];
                    curve.push([dz0 + 1.0, a0 + len as f32, 1.0, n0]);
                }
                face_curves.push(curve);
            }
            let face_htab_packed = pack_aosoa32_warps(&face_curves);

            // 5. Build face metadata, boundary map, and cell-face CSR incidence lists.
            let mut cell_face_counts = vec![0u32; n_cells];
            let mut face_meta_gpu = Vec::with_capacity(n_faces);
            let mut boundary_faces = Vec::new();
            let mut face_axis_bits = vec![0u32; n_faces];

            for (gpu_f, axis_slot) in face_axis_bits.iter_mut().enumerate() {
                let orig_f = perm.gpu_to_orig_face[gpu_f];
                let orig_a = mesh.face_cell_a[orig_f] as usize;
                let orig_b = mesh.face_cell_b[orig_f] as usize;
                let ga = if orig_a < n_cells {
                    perm.orig_to_gpu_cell[orig_a]
                } else {
                    GHOST_CELL
                };
                let gb = if orig_b < n_cells {
                    perm.orig_to_gpu_cell[orig_b]
                } else {
                    GHOST_CELL
                };

                if ga != GHOST_CELL {
                    cell_face_counts[ga as usize] += 1;
                }
                if gb != GHOST_CELL {
                    cell_face_counts[gb as usize] += 1;
                }

                let dx = mesh.face_dx[orig_f];
                if !(dx.is_finite() && dx > 0.0) {
                    return Err(AccelError::Backend(format!(
                        "face {orig_f}: invalid separation distance {dx}"
                    )));
                }

                let nx = mesh.face_normal_x[orig_f].abs();
                let ny = mesh.face_normal_y[orig_f].abs();
                let axis_y = u32::from(ny > nx);
                *axis_slot = axis_y;

                let mut len_flags = face_htab_packed.entity_lens[gpu_f] & 0xFFFF;
                if axis_y != 0 {
                    len_flags |= FACE_FLAG_AXIS_Y;
                }
                let mut bc_index = 0u32;
                match (ga != GHOST_CELL, gb != GHOST_CELL) {
                    (true, false) => {
                        len_flags |= FACE_FLAG_IS_BOUNDARY;
                        bc_index = boundary_faces.len() as u32;
                        boundary_faces.push(BoundaryFaceMap {
                            orig_face: orig_f,
                            gpu_face: gpu_f,
                        });
                    }
                    (false, true) => {
                        len_flags |= FACE_FLAG_IS_BOUNDARY | FACE_FLAG_ORIENT_NEG;
                        bc_index = boundary_faces.len() as u32;
                        boundary_faces.push(BoundaryFaceMap {
                            orig_face: orig_f,
                            gpu_face: gpu_f,
                        });
                    }
                    (false, false) => {
                        len_flags |= FACE_FLAG_IS_BOUNDARY;
                    }
                    (true, true) => {}
                }

                face_meta_gpu.push(FaceMetaGpu {
                    cell_a: ga,
                    cell_b: gb,
                    inv_dx: (1.0 / dx) as f32,
                    length: mesh.face_length[orig_f],
                    z_min_rel: (f64::from(mesh.face_min_elev[orig_f]) - datum_ft) as f32,
                    table_base: face_htab_packed.entity_bases[gpu_f],
                    table_len_flags: len_flags,
                    bc_index,
                });
            }

            if let Some(&count) = cell_face_counts.iter().max()
                && count > MAX_FACES_PER_CELL
            {
                return Err(AccelError::Backend(format!(
                    "a cell has {count} faces; the Fixed64 kernels support {MAX_FACES_PER_CELL}"
                )));
            }

            let mut cell_face_offsets = vec![0u32; n_cells];
            let mut total_inc = 0u32;
            for i in 0..n_cells {
                cell_face_offsets[i] = total_inc;
                total_inc += cell_face_counts[i];
            }
            let mut cell_faces = vec![0u32; (total_inc as usize).max(1)];
            let mut cursor = cell_face_offsets.clone();
            for (gpu_f, fm) in face_meta_gpu.iter().enumerate() {
                let axis_bit = face_axis_bits[gpu_f] & 1;
                if fm.cell_a != GHOST_CELL {
                    let ca = fm.cell_a as usize;
                    cell_faces[cursor[ca] as usize] = ((gpu_f as u32) << 2) | (axis_bit << 1);
                    cursor[ca] += 1;
                }
                if fm.cell_b != GHOST_CELL {
                    let cb = fm.cell_b as usize;
                    cell_faces[cursor[cb] as usize] = ((gpu_f as u32) << 2) | (axis_bit << 1) | 1;
                    cursor[cb] += 1;
                }
            }

            // 6. Initialize cell state (`Fixed64` volume, local-datum `f32` stage, `u8` hints).
            let mut cell_meta_gpu = Vec::with_capacity(n_cells);
            let mut cell_vol_u64_init = Vec::with_capacity(n_cells);
            let mut cell_z_init = Vec::with_capacity(n_cells);
            let mut cell_hints_u8 = vec![0u8; n_cells];
            let mut cell_min_elev_gpu = Vec::with_capacity(n_cells);
            let mut stage_host = vec![0.0_f64; n_cells];
            let mut volume_host = vec![0.0_f64; n_cells];
            let mut init_vol_u128: u128 = 0;

            for gpu_c in 0..n_cells {
                let orig_c = perm.gpu_to_orig_cell[gpu_c];
                let z_min = f64::from(mesh.cell_min_elev[orig_c]);
                let z_min_rel = (z_min - datum_ft) as f32;
                let a_surf = f64::from(mesh.cell_surface_area[orig_c]).max(1e-6);
                let z0 = initial_stage[orig_c];
                if !z0.is_finite() || z0 < z_min {
                    return Err(AccelError::Backend(format!(
                        "cell {orig_c}: invalid initial stage {z0} below invert {z_min}"
                    )));
                }
                let curve = &cell_curves[gpu_c];
                let dz0 = (z0 - z_min).max(0.0);
                let (v0, hint0) = eval_cell_volume_cpu(curve, a_surf, dz0);
                let v_pair = volume_ft3_to_fixed64(v0);
                let v_quanta = fixed64_to_u64(v_pair);
                init_vol_u128 += u128::from(v_quanta);
                let v_exact_ft3 = v_quanta as f64 * VOLUME_QUANTUM_INV;
                let z_rel = if v_quanta == 0 {
                    z_min_rel
                } else {
                    (z0 - datum_ft) as f32
                };

                cell_vol_u64_init.push(v_pair);
                cell_z_init.push([z_rel, z_min_rel]);
                cell_hints_u8[gpu_c] = hint0;
                cell_min_elev_gpu.push(z_min_rel);
                stage_host[orig_c] = datum_ft + f64::from(z_rel);
                volume_host[orig_c] = v_exact_ft3;

                cell_meta_gpu.push(CellMetaGpu {
                    z_min_rel,
                    a_surf: a_surf as f32,
                    face_offset: cell_face_offsets[gpu_c],
                    face_count: cell_face_counts[gpu_c],
                    table_base: cell_htab_packed.entity_bases[gpu_c],
                    table_len: cell_htab_packed.entity_lens[gpu_c],
                    _pad0: 0,
                    _pad1: 0,
                });
            }

            // Initialize face segment hints from initial stages.
            let mut face_hints_u8 = vec![0u8; n_faces];
            for (gpu_f, fm) in face_meta_gpu.iter().enumerate() {
                let za = if fm.cell_a != GHOST_CELL {
                    cell_z_init[fm.cell_a as usize][0]
                } else {
                    fm.z_min_rel
                };
                let zb = if fm.cell_b != GHOST_CELL {
                    cell_z_init[fm.cell_b as usize][0]
                } else {
                    fm.z_min_rel
                };
                let dz_f = za.max(zb) - fm.z_min_rel;
                if dz_f > 1e-6 {
                    let curve = &face_curves[gpu_f];
                    let max_seg = curve.len().saturating_sub(2);
                    let mut seg = 0usize;
                    while seg < max_seg && curve[seg + 1][0] <= dz_f {
                        seg += 1;
                    }
                    face_hints_u8[gpu_f] = seg.min(255) as u8;
                }
            }

            let cell_hint_words = pack_u8_hints(&cell_hints_u8);
            let face_hint_words = pack_u8_hints(&face_hints_u8);
            let n_bc_slots = boundary_faces.len().max(1);

            // 7. Compute exact VRAM footprint and enforce MemoryBudget admission BEFORE allocation!
            let params_bytes = std::mem::size_of::<ParamsGpu>() as u64;
            let face_meta_bytes = (face_meta_gpu.len() * std::mem::size_of::<FaceMetaGpu>()) as u64;
            let face_htab_bytes =
                (face_htab_packed.data.len() * std::mem::size_of::<[f32; 4]>()) as u64;
            let bc_terms_bytes = (n_bc_slots * std::mem::size_of::<BcTermGpu>()) as u64;
            let bc_accum_bytes = (n_bc_slots * std::mem::size_of::<[u32; 4]>()) as u64;
            let face_qu_bytes = (n_faces * std::mem::size_of::<[f32; 2]>()) as u64;
            let face_hint_bytes = (face_hint_words.len() * 4) as u64;
            let cell_meta_bytes = (cell_meta_gpu.len() * std::mem::size_of::<CellMetaGpu>()) as u64;
            let cell_faces_bytes = (cell_faces.len() * 4) as u64;
            let cell_htab_bytes =
                (cell_htab_packed.data.len() * std::mem::size_of::<[f32; 2]>()) as u64;
            let cell_source_bytes = (n_cells * 4) as u64;
            let cell_vol_bytes = (n_cells * std::mem::size_of::<[u32; 2]>()) as u64;
            let cell_z_bytes = (n_cells * std::mem::size_of::<[f32; 2]>()) as u64;
            let cell_hint_bytes = (cell_hint_words.len() * 4) as u64;
            let cell_budget_bytes = (n_cells * std::mem::size_of::<[u32; 4]>()) as u64;
            let cell_source_carry_bytes = (n_cells * 4) as u64;
            let cell_source_total_bytes = (n_cells * std::mem::size_of::<[u32; 2]>()) as u64;
            let face_dv_bytes = (n_faces * std::mem::size_of::<[u32; 2]>()) as u64;
            let face_carry_bytes = (n_faces * 4) as u64;
            let cell_vel_bytes = (n_cells * std::mem::size_of::<[f32; 2]>()) as u64;

            let resident_vram_bytes = params_bytes
                + face_meta_bytes
                + face_htab_bytes
                + bc_terms_bytes
                + bc_accum_bytes
                + face_qu_bytes
                + face_hint_bytes
                + cell_meta_bytes
                + cell_faces_bytes
                + cell_htab_bytes
                + cell_source_bytes
                + cell_vol_bytes
                + cell_z_bytes
                + cell_hint_bytes
                + cell_budget_bytes
                + cell_source_carry_bytes
                + cell_source_total_bytes
                + face_dv_bytes
                + face_carry_bytes
                + DIAG_BYTES
                + cell_vel_bytes;
            let staging_bytes = cell_vol_bytes
                + cell_z_bytes
                + face_qu_bytes
                + bc_accum_bytes
                + cell_source_total_bytes
                + DIAG_BYTES;
            let total_required_bytes = resident_vram_bytes + staging_bytes;

            let budget = config
                .memory_budget_override
                .unwrap_or_else(|| MemoryBudget::for_device(&adapter_info.capabilities));
            let usable_budget_bytes = budget.usable_bytes();
            budget.admit(total_required_bytes)?;

            let largest_storage_buf = face_htab_bytes
                .max(cell_htab_bytes)
                .max(face_meta_bytes)
                .max(cell_meta_bytes)
                .max(face_qu_bytes)
                .max(cell_budget_bytes);
            if largest_storage_buf > adapter_info.max_storage_binding_size {
                return Err(AccelError::Backend(format!(
                    "largest storage buffer ({} MiB) exceeds adapter max_storage_buffer_binding_size ({} MiB)",
                    largest_storage_buf / (1 << 20),
                    adapter_info.max_storage_binding_size / (1 << 20),
                )));
            }

            let face_wg = (n_faces as u32).div_ceil(WORKGROUP_SIZE);
            let cell_wg = (n_cells as u32).div_ceil(WORKGROUP_SIZE);
            if face_wg > adapter_info.max_workgroups_per_dim
                || cell_wg > adapter_info.max_workgroups_per_dim
            {
                return Err(AccelError::Backend(format!(
                    "dispatch workgroups ({face_wg}/{cell_wg}) exceed adapter limit {}",
                    adapter_info.max_workgroups_per_dim
                )));
            }

            // 8. Request wgpu Device & Queue (zero SHADER_F64 required!).
            let timestamps_enabled = config.enable_timestamps && adapter_info.supports_timestamps;
            let mut required_features = wgpu::Features::empty();
            if timestamps_enabled {
                required_features |= wgpu::Features::TIMESTAMP_QUERY;
            }
            let adapter_limits = adapter.limits();
            let required_limits = wgpu::Limits {
                max_buffer_size: adapter_limits.max_buffer_size,
                max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
                max_storage_buffers_per_shader_stage: adapter_limits
                    .max_storage_buffers_per_shader_stage
                    .clamp(11, 16),
                ..wgpu::Limits::default()
            };

            let (device, queue) = {
                let _guard = crate::backend::wgpu_init_lock()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("fast-unsteady-wgpu-explicit"),
                    required_features,
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                }))
            }
            .map_err(|e| AccelError::Backend(format!("wgpu request_device failed: {e}")))?;

            // 9. Allocate & upload GPU buffers.
            let initial_params = ParamsGpu {
                n_cells: n_cells as u32,
                n_faces: n_faces as u32,
                dt: 0.1,
                g: config.gravity as f32,
                theta_stab: config.theta_stab,
                r_min: config.r_min,
                flags: 0,
                n_bc_faces: boundary_faces.len() as u32,
            };
            let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&initial_params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let face_meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("face_meta"),
                contents: bytemuck::cast_slice(&face_meta_gpu),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let face_htab_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("face_htab_aosoa32"),
                contents: bytemuck::cast_slice(&face_htab_packed.data),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let bc_terms_host = vec![
                BcTermGpu {
                    kind: BC_KIND_CLOSED,
                    value: 0.0,
                };
                n_bc_slots
            ];
            let bc_terms_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bc_terms"),
                contents: bytemuck::cast_slice(&bc_terms_host),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            let bc_accum_zero = vec![[0u32; 4]; n_bc_slots];
            let bc_accum_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bc_accum"),
                contents: bytemuck::cast_slice(&bc_accum_zero),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            });
            let face_qu_init = vec![[0.0f32; 2]; n_faces];
            let face_qu_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("face_qu"),
                contents: bytemuck::cast_slice(&face_qu_init),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            });
            let face_hint_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("face_hint"),
                contents: bytemuck::cast_slice(&face_hint_words),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let cell_meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cell_meta"),
                contents: bytemuck::cast_slice(&cell_meta_gpu),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let cell_faces_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cell_faces"),
                contents: bytemuck::cast_slice(&cell_faces),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let cell_htab_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cell_htab_aosoa32"),
                contents: bytemuck::cast_slice(&cell_htab_packed.data),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let source_gpu_f32 = vec![0.0f32; n_cells];
            let cell_source_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cell_source"),
                contents: bytemuck::cast_slice(&source_gpu_f32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            let cell_vol_u64_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cell_vol_u64"),
                contents: bytemuck::cast_slice(&cell_vol_u64_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let cell_z_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cell_z"),
                contents: bytemuck::cast_slice(&cell_z_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let cell_hint_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cell_hint"),
                contents: bytemuck::cast_slice(&cell_hint_words),
                usage: wgpu::BufferUsages::STORAGE,
            });
            // Zero-initialised by wgpu, which is the required starting remainder.
            let zeroed_storage = |label: &str, size: u64| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };
            let cell_budget_buf = zeroed_storage("cell_budget", cell_budget_bytes);
            let cell_source_carry_buf =
                zeroed_storage("cell_source_carry", cell_source_carry_bytes);
            let face_dv_buf = zeroed_storage("face_dv", face_dv_bytes);
            let face_carry_buf = zeroed_storage("face_carry", face_carry_bytes);
            let cell_source_total_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cell_source_total"),
                size: cell_source_total_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let source_total_read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("source_total_read"),
                size: cell_source_total_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let diag_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("diag"),
                size: DIAG_BYTES,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let cell_vel_init = vec![[0.0f32; 2]; n_cells];
            let cell_vel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cell_vel"),
                contents: bytemuck::cast_slice(&cell_vel_init),
                usage: wgpu::BufferUsages::STORAGE,
            });

            // Staging readback buffers.
            let vol_read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vol_read"),
                size: cell_vol_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let z_read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("z_read"),
                size: cell_z_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let qu_read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("qu_read"),
                size: face_qu_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bc_accum_read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bc_accum_read"),
                size: bc_accum_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let diag_read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("diag_read"),
                size: DIAG_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let ts = if timestamps_enabled {
                let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("batch_ts"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                });
                let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("batch_ts_resolve"),
                    size: 16,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("batch_ts_read"),
                    size: 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                Some(TimestampResources {
                    query_set,
                    resolve_buf,
                    read_buf,
                    period_ns: f64::from(queue.get_timestamp_period()),
                })
            } else {
                None
            };

            // 10. Compile WGSL shaders & pipelines.
            let face_flux_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("face_flux"),
                source: wgpu::ShaderSource::Wgsl(WGSL_FACE_FLUX.into()),
            });
            let cell_limit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cell_limit"),
                source: wgpu::ShaderSource::Wgsl(WGSL_CELL_LIMIT.into()),
            });
            let face_limit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("face_limit"),
                source: wgpu::ShaderSource::Wgsl(WGSL_FACE_LIMIT.into()),
            });
            let cell_update_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cell_update"),
                source: wgpu::ShaderSource::Wgsl(WGSL_CELL_UPDATE.into()),
            });

            let make_pipeline = |label: &str, module: &wgpu::ShaderModule| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let face_flux_pipeline = make_pipeline("face_flux_pipeline", &face_flux_mod);
            let cell_limit_pipeline = make_pipeline("cell_limit_pipeline", &cell_limit_mod);
            let face_limit_pipeline = make_pipeline("face_limit_pipeline", &face_limit_mod);
            let cell_update_pipeline = make_pipeline("cell_update_pipeline", &cell_update_mod);

            let face_flux_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("face_flux_bg"),
                layout: &face_flux_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: face_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cell_z_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: face_htab_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: bc_terms_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: face_qu_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: face_hint_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: cell_vel_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: face_dv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: face_carry_buf.as_entire_binding(),
                    },
                ],
            });
            let cell_limit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cell_limit_bg"),
                layout: &cell_limit_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cell_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cell_faces_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: face_dv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cell_vol_u64_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: cell_source_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: cell_source_carry_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: cell_budget_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: cell_source_total_buf.as_entire_binding(),
                    },
                ],
            });
            let face_limit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("face_limit_bg"),
                layout: &face_limit_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: face_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cell_budget_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: face_qu_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: bc_accum_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: face_dv_buf.as_entire_binding(),
                    },
                ],
            });
            let cell_update_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cell_update_bg"),
                layout: &cell_update_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cell_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cell_faces_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: face_qu_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cell_htab_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: cell_budget_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: cell_vol_u64_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: cell_z_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: cell_hint_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: cell_vel_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: face_dv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: diag_buf.as_entire_binding(),
                    },
                ],
            });

            let info = GpuSolverInfo {
                adapter_name: adapter_info.capabilities.name,
                backend_name: adapter_info.backend_name,
                vram_bytes: resident_vram_bytes,
                usable_budget_bytes,
                native_f64: adapter_info.capabilities.native_f64,
                timestamps_enabled,
                hilbert_enabled: config.enable_hilbert,
                positivity_limiter_enabled: config.enable_positivity_limiter,
                physical_cells: n_cells,
                faces: n_faces,
                boundary_faces: boundary_faces.len(),
                datum_ft,
            };

            Ok(Self {
                device,
                queue,
                info,
                config,
                perm,
                datum_ft,
                n_cells,
                n_faces,
                face_wg,
                cell_wg,
                boundary_faces,
                face_flux_pipeline,
                cell_limit_pipeline,
                face_limit_pipeline,
                cell_update_pipeline,
                face_flux_bg,
                cell_limit_bg,
                face_limit_bg,
                cell_update_bg,
                params_buf,
                bc_terms_buf,
                bc_accum_buf,
                cell_source_buf,
                face_qu_buf,
                cell_vol_u64_buf,
                cell_z_buf,
                diag_buf,
                cell_source_total_buf,
                vol_read_buf,
                z_read_buf,
                qu_read_buf,
                bc_accum_read_buf,
                diag_read_buf,
                source_total_read_buf,
                ts,
                source_gpu_f32,
                has_nonzero_source: false,
                bc_terms_host,
                bc_accum_zero,
                stage: stage_host,
                volume: volume_host,
                discharge: vec![0.0; n_faces],
                velocity: vec![0.0; n_faces],
                initial_total_volume_u128: init_vol_u128,
                total_volume_u128: init_vol_u128,
                clamp_firings: 0,
                clamp_created_quanta: 0,
                cell_min_elev_gpu,
                face_meta_gpu,
                face_htab_packed,
            })
        }

        pub fn info(&self) -> &GpuSolverInfo {
            &self.info
        }

        pub fn permutation(&self) -> &HilbertPermutation {
            &self.perm
        }

        pub fn stage(&self) -> &[f64] {
            &self.stage
        }

        pub fn volume(&self) -> &[f64] {
            &self.volume
        }

        pub fn discharge(&self) -> &[f64] {
            &self.discharge
        }

        pub fn velocity(&self) -> &[f64] {
            &self.velocity
        }

        pub fn total_volume_u128(&self) -> u128 {
            self.total_volume_u128
        }

        pub fn initial_total_volume_u128(&self) -> u128 {
            self.initial_total_volume_u128
        }

        pub fn total_volume(&self) -> f64 {
            self.total_volume_u128 as f64 * VOLUME_QUANTUM_INV
        }

        /// Negative-volume clamp firings since construction. The positivity limiter should keep
        /// this at zero; any other value means water was created.
        pub fn clamp_firings(&self) -> u64 {
            self.clamp_firings
        }

        /// Water created by the negative-volume clamp since construction, in ft³.
        pub fn clamp_created_volume(&self) -> f64 {
            self.clamp_created_quanta as f64 * VOLUME_QUANTUM_INV
        }

        /// Initialize interior face velocities to local Manning equilibrium for sloping initial
        /// water surfaces (eliminating `u=0` startup transients against Diffusion Wave).
        pub fn initialize_manning_equilibrium_velocity(&mut self) {
            let mut face_qu_gpu = vec![[0.0f32; 2]; self.n_faces];
            for (gpu_f, fm) in self.face_meta_gpu.iter().enumerate() {
                if (fm.table_len_flags & FACE_FLAG_IS_BOUNDARY) != 0 {
                    continue;
                }
                let ga = fm.cell_a as usize;
                let gb = fm.cell_b as usize;
                let orig_a = self.perm.gpu_to_orig_cell[ga];
                let orig_b = self.perm.gpu_to_orig_cell[gb];
                let za = (self.stage[orig_a] - self.datum_ft) as f32;
                let zb = (self.stage[orig_b] - self.datum_ft) as f32;
                let z_min_a = self.cell_min_elev_gpu[ga];
                let z_min_b = self.cell_min_elev_gpu[gb];
                let z_min_f = fm.z_min_rel;
                let a_wet = za > z_min_a && za > z_min_f;
                let b_wet = zb > z_min_b && zb > z_min_f;
                if (!a_wet && !b_wet)
                    || (a_wet && !b_wet && za <= zb)
                    || (!a_wet && b_wet && zb <= za)
                {
                    continue;
                }
                let dz = za.max(z_min_f) - zb.max(z_min_f);
                if dz == 0.0 {
                    continue;
                }
                let face_stage = za.max(zb);
                let dz_f = face_stage - z_min_f;
                if dz_f <= 1e-6 {
                    continue;
                }
                let n_knots = (fm.table_len_flags & 0xFFFF) as usize;
                let (area, rad, n_eng) = eval_face_aosoa_cpu(
                    &self.face_htab_packed.data,
                    fm.table_base as usize,
                    n_knots,
                    fm.length,
                    dz_f,
                );
                if area <= 1e-8 || rad <= self.config.r_min || n_eng <= 0.0 {
                    continue;
                }
                let slope = (dz.abs() * fm.inv_dx).max(0.0);
                let r23 = rad.cbrt().powi(2);
                let speed = (r23 / n_eng) * slope.sqrt();
                let u = dz.signum() * speed;
                let q = area * u;
                face_qu_gpu[gpu_f] = [q, u];
                let orig_f = self.perm.gpu_to_orig_face[gpu_f];
                self.discharge[orig_f] = f64::from(q);
                self.velocity[orig_f] = f64::from(u);
            }
            self.queue
                .write_buffer(&self.face_qu_buf, 0, bytemuck::cast_slice(&face_qu_gpu));
        }

        /// Upload per-physical-cell volumetric source rates (cfs, native HEC-RAS cell order).
        pub fn set_sources(&mut self, source_rates_orig: &[f64]) -> Result<(), AccelError> {
            if source_rates_orig.len() != self.n_cells {
                return Err(AccelError::Backend(format!(
                    "source_rates length {} disagrees with physical_cell_count {}",
                    source_rates_orig.len(),
                    self.n_cells
                )));
            }
            let mut any_nz = false;
            for (gpu_c, dst) in self.source_gpu_f32.iter_mut().enumerate() {
                let v = source_rates_orig[self.perm.gpu_to_orig_cell[gpu_c]] as f32;
                if !v.is_finite() {
                    return Err(AccelError::Backend(
                        "non-finite cell source rate passed to GPU solver".into(),
                    ));
                }
                any_nz |= v != 0.0;
                *dst = v;
            }
            self.has_nonzero_source = any_nz;
            self.queue.write_buffer(
                &self.cell_source_buf,
                0,
                bytemuck::cast_slice(&self.source_gpu_f32),
            );
            Ok(())
        }

        /// Upload external boundary conditions (native HEC-RAS face order, or `&[]` for all closed).
        pub fn set_boundaries(
            &mut self,
            bc_terms_orig: &[GpuBoundaryTerm],
        ) -> Result<(), AccelError> {
            if !bc_terms_orig.is_empty() && bc_terms_orig.len() != self.n_faces {
                return Err(AccelError::Backend(format!(
                    "boundary_terms length {} disagrees with face_count {}",
                    bc_terms_orig.len(),
                    self.n_faces
                )));
            }
            if self.boundary_faces.is_empty() {
                return Ok(());
            }
            for (bc_idx, bf) in self.boundary_faces.iter().enumerate() {
                let term = bc_terms_orig
                    .get(bf.orig_face)
                    .copied()
                    .unwrap_or(GpuBoundaryTerm::Closed);
                self.bc_terms_host[bc_idx] = match term {
                    GpuBoundaryTerm::Closed => BcTermGpu {
                        kind: BC_KIND_CLOSED,
                        value: 0.0,
                    },
                    GpuBoundaryTerm::Flux { discharge } => BcTermGpu {
                        kind: BC_KIND_FLUX,
                        value: discharge as f32,
                    },
                    GpuBoundaryTerm::Stage { elevation } => BcTermGpu {
                        kind: BC_KIND_STAGE,
                        value: (elevation - self.datum_ft) as f32,
                    },
                    GpuBoundaryTerm::NormalDepth { energy_slope } => BcTermGpu {
                        kind: BC_KIND_NORMAL_DEPTH,
                        value: energy_slope as f32,
                    },
                };
            }
            self.queue.write_buffer(
                &self.bc_terms_buf,
                0,
                bytemuck::cast_slice(&self.bc_terms_host),
            );
            Ok(())
        }

        /// Execute `n_steps` explicit substeps of size `dt` in a SINGLE batched GPU command encoder.
        ///
        /// Does not read back full cell/face arrays (call [`Self::readback_state`] when output is due).
        pub fn step_batch(
            &mut self,
            dt: f64,
            n_steps: usize,
        ) -> Result<GpuBatchReport, AccelError> {
            if !(dt.is_finite() && dt > 0.0) {
                return Err(AccelError::Backend(format!("invalid GPU dt={dt}")));
            }
            if n_steps == 0 {
                return Ok(GpuBatchReport::default());
            }

            let dt_f32 = dt as f32;
            let use_vel = self.config.theta_stab < 0.999;
            let has_bc = !self.boundary_faces.is_empty();
            let enable_limiter = self.config.enable_positivity_limiter;
            // Pass 2a builds the per-cell budget: sources and the limiter's inputs.
            let run_cell_limit = enable_limiter || self.has_nonzero_source;
            let run_face_limit = enable_limiter || has_bc;

            let mut flags = 0u32;
            if use_vel {
                flags |= PARAM_FLAG_USE_VEL;
            }
            if enable_limiter {
                flags |= PARAM_FLAG_ENABLE_LIMITER;
            }
            if has_bc {
                flags |= PARAM_FLAG_RECORD_BC_ACCUM;
            }
            if run_cell_limit {
                flags |= PARAM_FLAG_CELL_BUDGET;
            }

            let params = ParamsGpu {
                n_cells: self.n_cells as u32,
                n_faces: self.n_faces as u32,
                dt: dt_f32,
                g: self.config.gravity as f32,
                theta_stab: self.config.theta_stab,
                r_min: self.config.r_min,
                flags,
                n_bc_faces: self.boundary_faces.len() as u32,
            };
            self.queue
                .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
            if has_bc {
                self.queue.write_buffer(
                    &self.bc_accum_buf,
                    0,
                    bytemuck::cast_slice(&self.bc_accum_zero),
                );
            }

            self.queue
                .write_buffer(&self.diag_buf, 0, bytemuck::cast_slice(&[0u32; DIAG_WORDS]));
            let source_total_bytes = (self.n_cells * std::mem::size_of::<[u32; 2]>()) as u64;

            let t0 = Instant::now();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgpu_lia_batch"),
                });

            if self.has_nonzero_source {
                encoder.clear_buffer(&self.cell_source_total_buf, 0, None);
            }

            for step_idx in 0..n_steps {
                let first_pass_ts = if step_idx == 0 {
                    self.ts.as_ref().map(|ts| wgpu::ComputePassTimestampWrites {
                        query_set: &ts.query_set,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: None,
                    })
                } else {
                    None
                };
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("face_flux"),
                        timestamp_writes: first_pass_ts,
                    });
                    pass.set_pipeline(&self.face_flux_pipeline);
                    pass.set_bind_group(0, &self.face_flux_bg, &[]);
                    pass.dispatch_workgroups(self.face_wg, 1, 1);
                }

                if run_cell_limit {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("cell_limit"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.cell_limit_pipeline);
                    pass.set_bind_group(0, &self.cell_limit_bg, &[]);
                    pass.dispatch_workgroups(self.cell_wg, 1, 1);
                }

                if run_face_limit {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("face_limit"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.face_limit_pipeline);
                    pass.set_bind_group(0, &self.face_limit_bg, &[]);
                    pass.dispatch_workgroups(self.face_wg, 1, 1);
                }

                let last_pass_ts = if step_idx + 1 == n_steps {
                    self.ts.as_ref().map(|ts| wgpu::ComputePassTimestampWrites {
                        query_set: &ts.query_set,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(1),
                    })
                } else {
                    None
                };
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("cell_update"),
                        timestamp_writes: last_pass_ts,
                    });
                    pass.set_pipeline(&self.cell_update_pipeline);
                    pass.set_bind_group(0, &self.cell_update_bg, &[]);
                    pass.dispatch_workgroups(self.cell_wg, 1, 1);
                }
            }

            if has_bc {
                let copy_bytes =
                    (self.boundary_faces.len() * std::mem::size_of::<[u32; 4]>()) as u64;
                encoder.copy_buffer_to_buffer(
                    &self.bc_accum_buf,
                    0,
                    &self.bc_accum_read_buf,
                    0,
                    copy_bytes,
                );
            }
            encoder.copy_buffer_to_buffer(&self.diag_buf, 0, &self.diag_read_buf, 0, DIAG_BYTES);
            if self.has_nonzero_source {
                encoder.copy_buffer_to_buffer(
                    &self.cell_source_total_buf,
                    0,
                    &self.source_total_read_buf,
                    0,
                    source_total_bytes,
                );
            }
            if let Some(ts) = &self.ts {
                encoder.resolve_query_set(&ts.query_set, 0..2, &ts.resolve_buf, 0);
                encoder.copy_buffer_to_buffer(&ts.resolve_buf, 0, &ts.read_buf, 0, 16);
            }

            self.queue.submit(Some(encoder.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let wall_seconds = t0.elapsed().as_secs_f64();

            let gpu_timestamp_seconds = if let Some(ts) = &self.ts {
                let raw = map_read_bytes(&self.device, &ts.read_buf, 16)?;
                let stamps: &[u64] = bytemuck::cast_slice(&raw);
                if stamps.len() >= 2 && stamps[1] >= stamps[0] {
                    Some((stamps[1] - stamps[0]) as f64 * ts.period_ns * 1e-9)
                } else {
                    None
                }
            } else {
                None
            };

            let mut bc_in_quanta: u128 = 0;
            let mut bc_out_quanta: u128 = 0;
            if has_bc {
                let copy_bytes =
                    (self.boundary_faces.len() * std::mem::size_of::<[u32; 4]>()) as u64;
                let raw = map_read_bytes(&self.device, &self.bc_accum_read_buf, copy_bytes)?;
                let rows: &[[u32; 4]] = bytemuck::cast_slice(&raw);
                for &[in_lo, in_hi, out_lo, out_hi] in rows {
                    bc_in_quanta += u128::from(fixed64_to_u64([in_lo, in_hi]));
                    bc_out_quanta += u128::from(fixed64_to_u64([out_lo, out_hi]));
                }
            }

            let raw = map_read_bytes(&self.device, &self.diag_read_buf, DIAG_BYTES)?;
            let diag: &[[u32; 2]] = bytemuck::cast_slice(&raw);
            let clamp_firings = fixed64_to_u64(diag[0]);
            let clamp_created_quanta = fixed64_to_u64(diag[1]);
            self.clamp_firings += clamp_firings;
            self.clamp_created_quanta += u128::from(clamp_created_quanta);
            let mut source_quanta_total: i128 = 0;
            if self.has_nonzero_source {
                let raw = map_read_bytes(
                    &self.device,
                    &self.source_total_read_buf,
                    source_total_bytes,
                )?;
                let totals: &[[u32; 2]] = bytemuck::cast_slice(&raw);
                // Two's complement: a net sink is negative.
                source_quanta_total = totals
                    .iter()
                    .map(|&t| i128::from(fixed64_to_u64(t) as i64))
                    .sum();
            }
            let net_inflow_quanta =
                source_quanta_total + (bc_in_quanta as i128) - (bc_out_quanta as i128);

            Ok(GpuBatchReport {
                steps_executed: n_steps,
                dt,
                wall_seconds,
                gpu_timestamp_seconds,
                bc_inflow_volume_ft3: bc_in_quanta as f64 * VOLUME_QUANTUM_INV,
                bc_outflow_volume_ft3: bc_out_quanta as f64 * VOLUME_QUANTUM_INV,
                source_volume_ft3: source_quanta_total as f64 * VOLUME_QUANTUM_INV,
                net_inflow_quanta,
                clamp_firings,
                clamp_created_volume_ft3: clamp_created_quanta as f64 * VOLUME_QUANTUM_INV,
            })
        }

        /// Copy GPU cell volumes, stages, and face discharges/velocities back to host memory
        /// and un-permute from Hilbert GPU order into native HEC-RAS cell/face ordering.
        pub fn readback_state(&mut self) -> Result<(), AccelError> {
            let vol_bytes = (self.n_cells * std::mem::size_of::<[u32; 2]>()) as u64;
            let z_bytes = (self.n_cells * std::mem::size_of::<[f32; 2]>()) as u64;
            let qu_bytes = (self.n_faces * std::mem::size_of::<[f32; 2]>()) as u64;

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("readback_state"),
                });
            encoder.copy_buffer_to_buffer(
                &self.cell_vol_u64_buf,
                0,
                &self.vol_read_buf,
                0,
                vol_bytes,
            );
            encoder.copy_buffer_to_buffer(&self.cell_z_buf, 0, &self.z_read_buf, 0, z_bytes);
            encoder.copy_buffer_to_buffer(&self.face_qu_buf, 0, &self.qu_read_buf, 0, qu_bytes);
            self.queue.submit(Some(encoder.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

            let vol_raw = map_read_bytes(&self.device, &self.vol_read_buf, vol_bytes)?;
            let z_raw = map_read_bytes(&self.device, &self.z_read_buf, z_bytes)?;
            let qu_raw = map_read_bytes(&self.device, &self.qu_read_buf, qu_bytes)?;

            let vol_gpu: &[[u32; 2]] = bytemuck::cast_slice(&vol_raw);
            let z_gpu: &[[f32; 2]] = bytemuck::cast_slice(&z_raw);
            let qu_gpu: &[[f32; 2]] = bytemuck::cast_slice(&qu_raw);

            let mut total_u128: u128 = 0;
            for gpu_c in 0..self.n_cells {
                let orig_c = self.perm.gpu_to_orig_cell[gpu_c];
                let q = fixed64_to_u64(vol_gpu[gpu_c]);
                total_u128 += u128::from(q);
                self.volume[orig_c] = q as f64 * VOLUME_QUANTUM_INV;
                self.stage[orig_c] = self.datum_ft + f64::from(z_gpu[gpu_c][0]);
            }
            for (gpu_f, &[q, u]) in qu_gpu.iter().enumerate() {
                let orig_f = self.perm.gpu_to_orig_face[gpu_f];
                self.discharge[orig_f] = f64::from(q);
                self.velocity[orig_f] = f64::from(u);
            }
            self.total_volume_u128 = total_u128;
            Ok(())
        }
    }

    fn map_read_bytes(
        device: &wgpu::Device,
        buf: &wgpu::Buffer,
        len: u64,
    ) -> Result<Vec<u8>, AccelError> {
        let slice = buf.slice(0..len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| AccelError::Backend(format!("wgpu map_async channel error: {e}")))?
            .map_err(|e| AccelError::Backend(format!("wgpu buffer map failed: {e}")))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| AccelError::Backend(format!("wgpu mapped range error: {e}")))?
            .to_vec();
        buf.unmap();
        Ok(data)
    }

    fn eval_cell_volume_cpu(curve: &[[f32; 2]], a_surf: f64, dz: f64) -> (f64, u8) {
        if dz <= 0.0 {
            return (0.0, 0);
        }
        let n = curve.len();
        let max_seg = n - 2;
        let top = curve[n - 1];
        if dz >= f64::from(top[0]) {
            let v = f64::from(top[1]) + (dz - f64::from(top[0])) * a_surf;
            return (v, max_seg.min(255) as u8);
        }
        let mut seg = 0usize;
        while seg < max_seg && f64::from(curve[seg + 1][0]) <= dz {
            seg += 1;
        }
        let k0 = curve[seg];
        let k1 = curve[seg + 1];
        let d_z = f64::from(k1[0]) - f64::from(k0[0]);
        let v = if d_z > 1e-12 {
            let t = ((dz - f64::from(k0[0])) / d_z).clamp(0.0, 1.0);
            f64::from(k0[1]) + t * (f64::from(k1[1]) - f64::from(k0[1]))
        } else {
            f64::from(k0[1])
        };
        (v, seg.min(255) as u8)
    }

    fn eval_face_aosoa_cpu(
        data: &[[f32; 4]],
        base: usize,
        n_knots: usize,
        length: f32,
        dz_f: f32,
    ) -> (f32, f32, f32) {
        let max_seg = n_knots - 2;
        let top = data[base + ((n_knots - 1) << 5)];
        if dz_f >= top[0] {
            let depth_above = dz_f - top[0];
            let area = top[1] + depth_above * length;
            let rad = if top[2] > 0.0 && top[1] > 0.0 {
                top[2] * (area / top[1].max(1e-12))
            } else {
                depth_above
            };
            return (area, rad, top[3]);
        }
        let mut seg = 0usize;
        while seg < max_seg && data[base + ((seg + 1) << 5)][0] <= dz_f {
            seg += 1;
        }
        let k0 = data[base + (seg << 5)];
        let k1 = data[base + ((seg + 1) << 5)];
        let t = ((dz_f - k0[0]) / (k1[0] - k0[0]).max(1e-12)).clamp(0.0, 1.0);
        let area = k0[1] + t * (k1[1] - k0[1]);
        let rad = k0[2] + t * (k1[2] - k0[2]);
        let n_eng = k0[3] + t * (k1[3] - k0[3]);
        (area, rad, n_eng)
    }
}

#[cfg(feature = "gpu-wgpu")]
pub use inner::WgpuExplicitSolver;

/// Unavailable stub when compiled without `--features gpu-wgpu`.
#[cfg(not(feature = "gpu-wgpu"))]
pub struct WgpuExplicitSolver {
    _private: (),
}

#[cfg(not(feature = "gpu-wgpu"))]
impl WgpuExplicitSolver {
    pub fn new(
        _mesh: &GpuMeshInput,
        _initial_stage: &[f64],
        _config: GpuSolverConfig,
    ) -> Result<Self, AccelError> {
        Err(AccelError::Unavailable(
            "fast-unsteady-gpu-wgpu compiled without --features gpu-wgpu".into(),
        ))
    }

    pub fn info(&self) -> &GpuSolverInfo {
        unreachable!("stub cannot be constructed")
    }

    pub fn permutation(&self) -> &HilbertPermutation {
        unreachable!("stub cannot be constructed")
    }

    pub fn stage(&self) -> &[f64] {
        &[]
    }

    pub fn volume(&self) -> &[f64] {
        &[]
    }

    pub fn discharge(&self) -> &[f64] {
        &[]
    }

    pub fn velocity(&self) -> &[f64] {
        &[]
    }

    pub fn total_volume_u128(&self) -> u128 {
        0
    }

    pub fn initial_total_volume_u128(&self) -> u128 {
        0
    }

    pub fn total_volume(&self) -> f64 {
        0.0
    }

    pub fn clamp_firings(&self) -> u64 {
        0
    }

    pub fn clamp_created_volume(&self) -> f64 {
        0.0
    }

    pub fn initialize_manning_equilibrium_velocity(&mut self) {}

    pub fn set_sources(&mut self, _source_rates_orig: &[f64]) -> Result<(), AccelError> {
        Err(AccelError::Unavailable("gpu-wgpu feature disabled".into()))
    }

    pub fn set_boundaries(&mut self, _bc_terms_orig: &[GpuBoundaryTerm]) -> Result<(), AccelError> {
        Err(AccelError::Unavailable("gpu-wgpu feature disabled".into()))
    }

    pub fn step_batch(&mut self, _dt: f64, _n_steps: usize) -> Result<GpuBatchReport, AccelError> {
        Err(AccelError::Unavailable("gpu-wgpu feature disabled".into()))
    }

    pub fn readback_state(&mut self) -> Result<(), AccelError> {
        Err(AccelError::Unavailable("gpu-wgpu feature disabled".into()))
    }
}

#[cfg(all(test, feature = "gpu-wgpu"))]
mod gpu_tests {
    use super::*;
    use crate::backend::{WgpuExplicitBackend, probe_wgpu_adapters};
    use fast_unsteady_accel_abi::{MemoryBudget, UnsteadyAccelBackend};

    /// Build a synthetic structured 2D subgrid mesh with irregular terrain & compound-channel HTABs.
    fn build_synthetic_mesh(
        nx: usize,
        ny: usize,
        dx: f64,
        knots: usize,
        datum_ft: f64,
        irregular_terrain: bool,
    ) -> (GpuMeshInput, Vec<usize>, Vec<usize>) {
        let n_cells = nx * ny;
        let a_surf = dx * dx;
        let mut cell_center_x = Vec::with_capacity(n_cells);
        let mut cell_center_y = Vec::with_capacity(n_cells);
        let mut cell_min_elev = Vec::with_capacity(n_cells);
        let cell_surface_area = vec![a_surf as f32; n_cells];

        for j in 0..ny {
            for i in 0..nx {
                cell_center_x.push((i as f64 + 0.5) * dx);
                cell_center_y.push((j as f64 + 0.5) * dx);
                let z = if irregular_terrain {
                    let mound = if i > nx / 3 && i < (2 * nx) / 3 && j > ny / 3 && j < (2 * ny) / 3
                    {
                        6.5 // Dry island protruding above a 4 ft lake!
                    } else {
                        0.0
                    };
                    let ripple = 1.2 * ((i as f64 * 0.7).sin() + (j as f64 * 0.5).cos()).abs();
                    datum_ft + ripple + mound
                } else {
                    datum_ft + 0.001 * dx * ((nx - 1 - i) as f64)
                };
                cell_min_elev.push(z as f32);
            }
        }

        let mut cell_htab_offsets = Vec::with_capacity(n_cells + 1);
        let mut cell_htab_elev = Vec::with_capacity(n_cells * knots);
        let mut cell_htab_volume = Vec::with_capacity(n_cells * knots);
        cell_htab_offsets.push(0u32);
        for &z_min in &cell_min_elev {
            let z0 = f64::from(z_min);
            let mut v_cum = 0.0;
            let mut prev_dz = 0.0;
            for k in 0..knots {
                let u = k as f64 / (knots - 1) as f64;
                let dz = 20.0 * (0.3 * u + 0.7 * u * u);
                if k > 0 {
                    let mid = 0.5 * (prev_dz + dz);
                    // Subgrid compound-channel storage curve
                    let frac = if mid < 3.0 { 0.35 } else { 1.0 };
                    v_cum += (dz - prev_dz) * a_surf * frac;
                }
                cell_htab_elev.push((z0 + dz) as f32);
                cell_htab_volume.push(v_cum as f32);
                prev_dz = dz;
            }
            cell_htab_offsets.push(cell_htab_elev.len() as u32);
        }

        let mut face_cell_a = Vec::new();
        let mut face_cell_b = Vec::new();
        let mut face_length = Vec::new();
        let mut face_min_elev = Vec::new();
        let mut face_dx = Vec::new();
        let mut face_normal_x = Vec::new();
        let mut face_normal_y = Vec::new();
        let mut left_bc_faces = Vec::new();
        let mut right_bc_faces = Vec::new();

        // Interior x-faces
        for j in 0..ny {
            for i in 0..nx - 1 {
                let ca = j * nx + i;
                let cb = j * nx + i + 1;
                face_cell_a.push(ca as u32);
                face_cell_b.push(cb as u32);
                face_length.push(dx as f32);
                face_min_elev.push(cell_min_elev[ca].max(cell_min_elev[cb]));
                face_dx.push(dx);
                face_normal_x.push(1.0);
                face_normal_y.push(0.0);
            }
        }
        // Interior y-faces
        for j in 0..ny - 1 {
            for i in 0..nx {
                let ca = j * nx + i;
                let cb = (j + 1) * nx + i;
                face_cell_a.push(ca as u32);
                face_cell_b.push(cb as u32);
                face_length.push(dx as f32);
                face_min_elev.push(cell_min_elev[ca].max(cell_min_elev[cb]));
                face_dx.push(dx);
                face_normal_x.push(0.0);
                face_normal_y.push(1.0);
            }
        }
        // Left boundary faces (ghost on cell_b, outward normal = -x)
        let mut ghost_id = n_cells as u32;
        for j in 0..ny {
            let c = j * nx;
            left_bc_faces.push(face_cell_a.len());
            face_cell_a.push(c as u32);
            face_cell_b.push(ghost_id);
            ghost_id += 1;
            face_length.push(dx as f32);
            face_min_elev.push(cell_min_elev[c]);
            face_dx.push(0.5 * dx);
            face_normal_x.push(-1.0);
            face_normal_y.push(0.0);
        }
        // Right boundary faces (ghost on cell_b, outward normal = +x)
        for j in 0..ny {
            let c = j * nx + (nx - 1);
            right_bc_faces.push(face_cell_a.len());
            face_cell_a.push(c as u32);
            face_cell_b.push(ghost_id);
            ghost_id += 1;
            face_length.push(dx as f32);
            face_min_elev.push(cell_min_elev[c]);
            face_dx.push(0.5 * dx);
            face_normal_x.push(1.0);
            face_normal_y.push(0.0);
        }

        let n_faces = face_cell_a.len();
        let mut face_htab_offsets = Vec::with_capacity(n_faces + 1);
        let mut face_htab_elev = Vec::with_capacity(n_faces * knots);
        let mut face_htab_area = Vec::with_capacity(n_faces * knots);
        let mut face_htab_perimeter = Vec::with_capacity(n_faces * knots);
        let mut face_htab_manning_n = Vec::with_capacity(n_faces * knots);
        face_htab_offsets.push(0u32);
        for &z_min in &face_min_elev {
            let z0 = f64::from(z_min);
            let mut a_cum = 0.0;
            let mut prev_dz = 0.0;
            for k in 0..knots {
                let u = k as f64 / (knots - 1) as f64;
                let dz = 20.0 * (0.3 * u + 0.7 * u * u);
                if k > 0 {
                    let mid = 0.5 * (prev_dz + dz);
                    let w = if mid < 3.0 { 0.4 * dx } else { dx };
                    a_cum += (dz - prev_dz) * w;
                }
                let perim = if dz > 0.0 { dx + 2.0 * dz } else { 0.0 };
                face_htab_elev.push((z0 + dz) as f32);
                face_htab_area.push(a_cum as f32);
                face_htab_perimeter.push(perim as f32);
                face_htab_manning_n.push(0.035);
                prev_dz = dz;
            }
            face_htab_offsets.push(face_htab_elev.len() as u32);
        }

        (
            GpuMeshInput {
                physical_cell_count: n_cells,
                face_count: n_faces,
                cell_center_x,
                cell_center_y,
                cell_min_elev,
                cell_surface_area,
                cell_htab_offsets,
                cell_htab_elev,
                cell_htab_volume,
                face_cell_a,
                face_cell_b,
                face_length,
                face_min_elev,
                face_dx,
                face_normal_x,
                face_normal_y,
                face_htab_offsets,
                face_htab_elev,
                face_htab_area,
                face_htab_perimeter,
                face_htab_manning_n,
            },
            left_bc_faces,
            right_bc_faces,
        )
    }

    fn has_gpu_adapter() -> bool {
        probe_wgpu_adapters().is_ok_and(|v| !v.is_empty())
    }

    const QUANTUM_FT3: f64 = 1.0 / 65_536.0;

    /// One flat 1 ft² cell with its invert at elevation 0, walled by `n_faces` boundary faces.
    /// Volume in ft³ equals depth in ft, so initial volumes can be set to exact quanta.
    fn single_cell_mesh(n_faces: usize, a_surf: f64) -> GpuMeshInput {
        let f = n_faces;
        GpuMeshInput {
            physical_cell_count: 1,
            face_count: f,
            cell_center_x: vec![0.5],
            cell_center_y: vec![0.5],
            cell_min_elev: vec![0.0],
            cell_surface_area: vec![a_surf as f32],
            cell_htab_offsets: vec![0, 2],
            cell_htab_elev: vec![0.0, 10.0],
            cell_htab_volume: vec![0.0, (10.0 * a_surf) as f32],
            face_cell_a: vec![0; f],
            face_cell_b: (0..f).map(|i| 1 + i as u32).collect(),
            face_length: vec![1.0; f],
            face_min_elev: vec![0.0; f],
            face_dx: vec![1.0; f],
            face_normal_x: vec![1.0; f],
            face_normal_y: vec![0.0; f],
            face_htab_offsets: (0..=f).map(|i| 2 * i as u32).collect(),
            face_htab_elev: [0.0, 10.0].repeat(f),
            face_htab_area: [0.0, 10.0].repeat(f),
            face_htab_perimeter: [0.0, 1.0].repeat(f),
            face_htab_manning_n: vec![0.035; 2 * f],
        }
    }

    /// Final volume must equal initial volume plus the reported net inflow, to the quantum.
    fn assert_ledger_closes(solver: &WgpuExplicitSolver, initial: u128, net_inflow: i128) {
        assert_eq!(
            solver.total_volume_u128() as i128,
            initial as i128 + net_inflow,
            "water was created or destroyed (quanta)"
        );
    }

    /// A cell holding 10 quanta asked to give 6.9 + 5.9 quanta in one step: scaling the `f32`
    /// discharges and flooring again drains 11, and the negative-volume clamp then makes water.
    #[test]
    fn gpu_limited_cell_never_drains_more_than_it_holds() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let mesh = single_cell_mesh(2, 1.0);
        let mut solver =
            WgpuExplicitSolver::new(&mesh, &[10.0 * QUANTUM_FT3], GpuSolverConfig::default())
                .unwrap();
        let initial = solver.initial_total_volume_u128();
        assert_eq!(initial, 10);
        solver
            .set_boundaries(&[
                GpuBoundaryTerm::Flux {
                    discharge: 6.9 * QUANTUM_FT3,
                },
                GpuBoundaryTerm::Flux {
                    discharge: 5.9 * QUANTUM_FT3,
                },
            ])
            .unwrap();
        let report = solver.step_batch(1.0, 1).unwrap();
        solver.readback_state().unwrap();

        let drained = (report.bc_outflow_volume_ft3 / QUANTUM_FT3).round() as u64;
        assert!(drained <= 10, "drained {drained} quanta out of 10");
        assert_ledger_closes(&solver, initial, report.net_inflow_quanta);
        assert_eq!(report.clamp_firings, 0);
    }

    /// A sink larger than the stored volume may only take what is there.
    #[test]
    fn gpu_sink_takes_no_more_than_the_cell_holds() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let mesh = single_cell_mesh(1, 1.0);
        let mut solver =
            WgpuExplicitSolver::new(&mesh, &[1.0], GpuSolverConfig::default()).unwrap();
        let initial = solver.initial_total_volume_u128();
        solver.set_sources(&[-5.0]).unwrap();
        let report = solver.step_batch(1.0, 3).unwrap();
        solver.readback_state().unwrap();

        assert_eq!(solver.total_volume_u128(), 0);
        assert_ledger_closes(&solver, initial, report.net_inflow_quanta);
        assert_eq!(report.clamp_firings, 0);
    }

    /// 1e-4 cfs for an hour is 0.36 ft³ however the hour is cut up. At dt = 0.1 s one substep is
    /// 0.66 quanta, which flooring each substep on its own turns into no flow at all.
    #[test]
    fn gpu_small_face_flux_is_not_lost_at_small_dt() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let rate = 1.0e-4_f32;
        for (dt, steps) in [(1.0_f32, 3_600_usize), (0.25, 14_400), (0.1, 36_000)] {
            let mesh = single_cell_mesh(1, 100.0);
            let mut solver =
                WgpuExplicitSolver::new(&mesh, &[1.0], GpuSolverConfig::default()).unwrap();
            let initial = solver.initial_total_volume_u128();
            solver
                .set_boundaries(&[GpuBoundaryTerm::Flux {
                    discharge: f64::from(rate),
                }])
                .unwrap();
            let mut net = 0_i128;
            for _ in 0..4 {
                net += solver
                    .step_batch(f64::from(dt), steps / 4)
                    .unwrap()
                    .net_inflow_quanta;
            }
            solver.readback_state().unwrap();

            let exact = f64::from(rate) * f64::from(dt) * steps as f64 / QUANTUM_FT3;
            let moved = (-net) as f64;
            assert!(
                (moved - exact).abs() <= 2.0,
                "dt={dt}: moved {moved} quanta, exact {exact:.2}"
            );
            assert_ledger_closes(&solver, initial, net);
        }
    }

    /// The same deadband applies to a light cell source such as drizzle.
    #[test]
    fn gpu_small_cell_source_is_not_lost_at_small_dt() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let rate = 1.0e-4_f32;
        let dt = 0.1_f32;
        let steps = 36_000_usize;
        let mesh = single_cell_mesh(1, 100.0);
        let mut solver =
            WgpuExplicitSolver::new(&mesh, &[1.0], GpuSolverConfig::default()).unwrap();
        let initial = solver.initial_total_volume_u128();
        solver.set_sources(&[f64::from(rate)]).unwrap();
        let mut net = 0_i128;
        for _ in 0..4 {
            net += solver
                .step_batch(f64::from(dt), steps / 4)
                .unwrap()
                .net_inflow_quanta;
        }
        solver.readback_state().unwrap();

        let exact = f64::from(rate) * f64::from(dt) * steps as f64 / QUANTUM_FT3;
        let added = net as f64;
        assert!(
            (added - exact).abs() <= 2.0,
            "added {added} quanta, exact {exact:.2}"
        );
        assert_ledger_closes(&solver, initial, net);
    }

    #[test]
    fn gpu_adapter_probe_and_memory_budget_enforcement() {
        let adapters = probe_wgpu_adapters().expect("probe_wgpu_adapters should succeed");
        if adapters.is_empty() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }

        let backend = WgpuExplicitBackend;
        let devs = backend.probe_devices().expect("probe_devices failed");
        assert!(!devs.is_empty());
        assert_eq!(devs[0].name, adapters[0].capabilities.name);
        eprintln!(
            "Probed GPU: {} ({}, vram_est={} MiB, f64={}, ts={})",
            adapters[0].capabilities.name,
            adapters[0].backend_name,
            adapters[0].capabilities.vram_bytes / (1 << 20),
            adapters[0].capabilities.native_f64,
            adapters[0].supports_timestamps,
        );

        let (mesh, _, _) = build_synthetic_mesh(16, 16, 50.0, 20, 5280.0, false);
        let init_stage: Vec<f64> = mesh
            .cell_min_elev
            .iter()
            .map(|&z| f64::from(z) + 1.0)
            .collect();

        // Enforce MemoryBudget rejection BEFORE VRAM allocation!
        let tiny_budget = MemoryBudget {
            total_bytes: 1024,
            reserve_bytes: 512,
            max_fraction: 0.5,
            unified_memory: false,
        };
        let cfg = GpuSolverConfig {
            memory_budget_override: Some(tiny_budget),
            ..Default::default()
        };
        let err = WgpuExplicitSolver::new(&mesh, &init_stage, cfg)
            .err()
            .expect("tiny MemoryBudget must reject allocation");
        assert!(
            matches!(err, AccelError::BudgetExceeded(_)),
            "expected BudgetExceeded, got {err:?}"
        );
    }

    /// The shader's 64-bit `floor(m * avail / out)` against `u128` arithmetic, from a few quanta
    /// to volumes whose product needs far more than 64 bits.
    #[test]
    fn gpu_limited_transfers_are_exact_integer_shares() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        for (volume_ft3, area) in [
            (10.0 * QUANTUM_FT3, 1.0),
            (12_345.0 * QUANTUM_FT3, 1.0),
            (17.000_3, 4.0),
            (131_072.7, 65_536.0),
            (16_777_217.3, 1_048_576.0),
        ] {
            let mesh = single_cell_mesh(3, area);
            let mut solver =
                WgpuExplicitSolver::new(&mesh, &[volume_ft3 / area], GpuSolverConfig::default())
                    .unwrap();
            let held = solver.initial_total_volume_u128();
            assert!(held > 0);
            // Three uneven outflows asking for roughly 2.2 times what the cell holds.
            let rates = [1.3, 0.77, 0.131].map(|share| (share * held as f64 * QUANTUM_FT3) as f32);
            solver
                .set_boundaries(&rates.map(|q| GpuBoundaryTerm::Flux {
                    discharge: f64::from(q),
                }))
                .unwrap();
            let report = solver.step_batch(1.0, 1).unwrap();
            solver.readback_state().unwrap();

            let asked = rates.map(|q| (q * 65_536.0_f32) as u128);
            let total: u128 = asked.iter().sum();
            assert!(total > held);
            let expected: u128 = asked.iter().map(|&m| m * held / total).sum();
            assert_eq!(
                solver.total_volume_u128(),
                held - expected,
                "held {held} quanta, asked {asked:?}"
            );
            assert_ledger_closes(&solver, held, report.net_inflow_quanta);
            assert_eq!(report.clamp_firings, 0);
        }
    }

    /// The remainder is signed, so reversing a trickle neither loses nor invents water.
    #[test]
    fn gpu_flux_remainder_survives_flow_reversal() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let mesh = single_cell_mesh(1, 100.0);
        let mut solver =
            WgpuExplicitSolver::new(&mesh, &[1.0], GpuSolverConfig::default()).unwrap();
        let initial = solver.initial_total_volume_u128();
        let (rate, dt) = (1.0e-4_f32, 0.1_f32);
        let mut net = 0_i128;
        let mut exact_in = 0.0_f64;
        for (batch, steps) in [701_usize, 1_303, 97, 2_001, 5].into_iter().enumerate() {
            let sign = if batch % 2 == 0 { -1.0 } else { 1.0 };
            solver
                .set_boundaries(&[GpuBoundaryTerm::Flux {
                    discharge: sign * f64::from(rate),
                }])
                .unwrap();
            net += solver
                .step_batch(f64::from(dt), steps)
                .unwrap()
                .net_inflow_quanta;
            exact_in -= sign * f64::from(rate) * f64::from(dt) * steps as f64 / QUANTUM_FT3;
            assert!(
                (net as f64 - exact_in).abs() <= 1.1,
                "batch {batch}: net {net} quanta, exact {exact_in:.3}"
            );
        }
        solver.readback_state().unwrap();
        assert_ledger_closes(&solver, initial, net);
    }

    /// With the limiter off the same over-drain reaches the clamp, which must say so.
    #[test]
    fn gpu_clamp_firing_is_counted_and_never_silent() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let mesh = single_cell_mesh(1, 1.0);
        let config = GpuSolverConfig {
            enable_positivity_limiter: false,
            ..Default::default()
        };
        let mut solver = WgpuExplicitSolver::new(&mesh, &[10.0 * QUANTUM_FT3], config).unwrap();
        let initial = solver.initial_total_volume_u128();
        solver
            .set_boundaries(&[GpuBoundaryTerm::Flux {
                discharge: 25.0 * QUANTUM_FT3,
            }])
            .unwrap();
        let report = solver.step_batch(1.0, 1).unwrap();
        solver.readback_state().unwrap();

        assert_eq!(report.clamp_firings, 1);
        assert_eq!(report.clamp_created_volume_ft3, 15.0 * QUANTUM_FT3);
        assert_eq!(solver.clamp_firings(), 1);
        assert_eq!(solver.clamp_created_volume(), 15.0 * QUANTUM_FT3);
        assert_ledger_closes(&solver, initial, report.net_inflow_quanta + 15);
    }

    /// Thin water on rough terrain with rain, sinks, open boundaries and steps far past stability:
    /// the ledger closes to the quantum and the clamp never fires.
    #[test]
    fn gpu_limiter_holds_under_unstable_steps_with_sources_and_sinks() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let (mesh, left, right) = build_synthetic_mesh(41, 37, 50.0, 24, 100.0, true);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut unit = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let init_stage: Vec<f64> = mesh
            .cell_min_elev
            .iter()
            .map(|&z| f64::from(z) + if unit() < 0.5 { 0.0 } else { 2.0 * unit() })
            .collect();
        let mut solver =
            WgpuExplicitSolver::new(&mesh, &init_stage, GpuSolverConfig::default()).unwrap();
        let initial = solver.initial_total_volume_u128();
        let mut net = 0_i128;
        for _ in 0..12 {
            let mut bcs = vec![GpuBoundaryTerm::Closed; mesh.face_count];
            for &f in left.iter().chain(&right) {
                bcs[f] = GpuBoundaryTerm::Flux {
                    discharge: 400.0 * (unit() - 0.5),
                };
            }
            solver.set_boundaries(&bcs).unwrap();
            let sources: Vec<f64> = (0..mesh.physical_cell_count)
                .map(|_| 20.0 * (unit() - 0.5))
                .collect();
            solver.set_sources(&sources).unwrap();
            let report = solver.step_batch(5.0 + 40.0 * unit(), 8).unwrap();
            net += report.net_inflow_quanta;
            solver.readback_state().unwrap();
            assert_eq!(report.clamp_firings, 0);
            assert_ledger_closes(&solver, initial, net);
        }
        assert!(solver.discharge().iter().any(|&q| q != 0.0));
    }

    #[test]
    fn gpu_lake_at_rest_over_irregular_subgrid_terrain() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let datum = 5280.0;
        let lake_stage = datum + 4.5;
        let (mesh, _, _) = build_synthetic_mesh(24, 24, 50.0, 24, datum, true);
        let init_stage: Vec<f64> = mesh
            .cell_min_elev
            .iter()
            .map(|&z| f64::from(z).max(lake_stage))
            .collect();
        // Verify we actually have both wet lake cells and protruding dry island cells!
        let wet_count = init_stage
            .iter()
            .zip(&mesh.cell_min_elev)
            .filter(|&(&z, &zm)| z > f64::from(zm))
            .count();
        let dry_count = mesh.physical_cell_count - wet_count;
        assert!(wet_count > 100 && dry_count > 20);

        let mut solver =
            WgpuExplicitSolver::new(&mesh, &init_stage, GpuSolverConfig::default()).unwrap();
        let init_vol = solver.initial_total_volume_u128();
        let batch = solver.step_batch(0.5, 50).unwrap();
        assert_eq!(batch.steps_executed, 50);
        solver.readback_state().unwrap();

        // Exact zero discharge & exact stage preservation across 50 substeps!
        let max_q = solver
            .discharge()
            .iter()
            .fold(0.0_f64, |m, &q| m.max(q.abs()));
        assert_eq!(
            max_q, 0.0,
            "lake-at-rest produced nonzero discharge {max_q}"
        );
        for (i, &expected_z) in init_stage.iter().enumerate() {
            let z_err = (solver.stage()[i] - expected_z).abs();
            assert!(
                z_err < 1e-5,
                "cell {i} stage drifted by {z_err} ft (got {}, expected {})",
                solver.stage()[i],
                expected_z
            );
        }
        assert_eq!(
            solver.total_volume_u128(),
            init_vol,
            "Fixed64 lake-at-rest volume drifted"
        );
    }

    #[test]
    fn gpu_wetting_drying_fixed64_mass_conservation() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let datum = 5280.0;
        let nx = 40;
        let ny = 40;
        let (mesh, _, _) = build_synthetic_mesh(nx, ny, 50.0, 24, datum, true);

        // Localized dam-break mound on a 75% dry irregular floodplain -> vigorous wetting & drying!
        let mut init_stage = Vec::with_capacity(mesh.physical_cell_count);
        for j in 0..ny {
            for i in 0..nx {
                let c = j * nx + i;
                let z_min = f64::from(mesh.cell_min_elev[c]);
                let dx_c = i as f64 - 10.0;
                let dy_c = j as f64 - 20.0;
                let r2 = dx_c * dx_c + dy_c * dy_c;
                let h = if r2 < 36.0 {
                    8.0 * (1.0 - r2 / 36.0)
                } else {
                    0.0
                };
                init_stage.push(z_min + h);
            }
        }

        let mut solver =
            WgpuExplicitSolver::new(&mesh, &init_stage, GpuSolverConfig::default()).unwrap();
        let init_u128 = solver.initial_total_volume_u128();
        assert!(init_u128 > 0);

        // Run 200 substeps in 4 batches of 50 steps!
        for _ in 0..4 {
            solver.step_batch(0.25, 50).unwrap();
        }
        solver.readback_state().unwrap();

        let final_u128 = solver.total_volume_u128();
        let rel_err = final_u128.abs_diff(init_u128) as f64 / (init_u128 as f64);
        let max_q = solver
            .discharge()
            .iter()
            .fold(0.0_f64, |m, &q| m.max(q.abs()));
        assert!(
            max_q > 10.0,
            "wave should actively propagate, max_q={max_q}"
        );
        assert!(
            rel_err < 1e-12,
            "wetting/drying Fixed64 mass conservation violated: rel_err={rel_err:.3e}, diff_quanta={}",
            final_u128.abs_diff(init_u128)
        );
    }

    #[test]
    fn gpu_open_boundaries_and_rain_exact_mass_balance() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let datum = 100.0;
        let nx = 20;
        let ny = 6;
        let (mesh, left_faces, right_faces) = build_synthetic_mesh(nx, ny, 50.0, 20, datum, false);
        let init_stage: Vec<f64> = mesh
            .cell_min_elev
            .iter()
            .map(|&z| f64::from(z) + 1.5)
            .collect();

        let mut solver =
            WgpuExplicitSolver::new(&mesh, &init_stage, GpuSolverConfig::default()).unwrap();
        let mut expected_u128 = solver.initial_total_volume_u128() as i128;

        // Left: prescribed inflow 60 cfs total (negative because outward normal is -x -> cells[0]->ghost is outward, inflow is negative).
        // Right: NormalDepth outflow S_0 = 0.001.
        let mut bcs = vec![GpuBoundaryTerm::Closed; mesh.face_count];
        for &f in &left_faces {
            bcs[f] = GpuBoundaryTerm::Flux { discharge: -10.0 };
        }
        for &f in &right_faces {
            bcs[f] = GpuBoundaryTerm::NormalDepth {
                energy_slope: 0.001,
            };
        }
        solver.set_boundaries(&bcs).unwrap();
        // Uniform rain: 0.5 cfs per cell.
        let sources = vec![0.5_f64; mesh.physical_cell_count];
        solver.set_sources(&sources).unwrap();

        let report = solver.step_batch(0.25, 40).unwrap();
        expected_u128 += report.net_inflow_quanta;
        solver.readback_state().unwrap();

        let final_i128 = solver.total_volume_u128() as i128;
        let diff_quanta = (final_i128 - expected_u128).abs();
        let rel_err = diff_quanta as f64 / (expected_u128.max(1) as f64);
        assert!(report.bc_inflow_volume_ft3 > 500.0);
        assert!(report.bc_outflow_volume_ft3 > 0.0);
        assert!(report.source_volume_ft3 > 500.0);
        assert!(
            rel_err < 1e-12,
            "open-boundary + rain Fixed64 mass balance error: rel_err={rel_err:.3e}, diff_quanta={diff_quanta}"
        );
    }
}
