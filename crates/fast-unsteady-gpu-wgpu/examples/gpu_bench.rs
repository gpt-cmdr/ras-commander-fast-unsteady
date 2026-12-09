//! Live `wgpu` `AoSoA-32` `Fixed64` GPU benchmark (`100k` and `500k` cells, 30-knot HTABs).
//!
//! Run with:
//! ```bash
//! cargo run --release -p ras-commander-fast-unsteady-gpu-wgpu --features gpu-wgpu --example gpu_bench
//! ```

use fast_unsteady_gpu_wgpu::{
    GpuMeshInput, GpuSolverConfig, WgpuExplicitSolver, probe_wgpu_adapters,
};

const KNOTS: usize = 30;
const NAVD88_DATUM_FT: f64 = 5280.0;

fn build_bench_mesh(nx: usize, ny: usize, partial_wet: bool) -> (GpuMeshInput, Vec<f64>) {
    let n_cells = nx * ny;
    let dx = 50.0_f64;
    let a_surf = dx * dx;

    let mut knot_dz = [0.0_f64; KNOTS];
    for (k, slot) in knot_dz.iter_mut().enumerate() {
        let u = k as f64 / (KNOTS - 1) as f64;
        *slot = 30.0 * (0.25 * u + 0.75 * u * u);
    }

    let z_bed = |i: usize, j: usize| -> f64 {
        let x = i as f64 / nx as f64;
        let y = j as f64 / ny as f64;
        let valley = 8.0 * (y - 0.5).abs();
        let slope = 4.0 * (1.0 - x);
        NAVD88_DATUM_FT + slope + valley
    };

    let mut cell_center_x = Vec::with_capacity(n_cells);
    let mut cell_center_y = Vec::with_capacity(n_cells);
    let mut cell_min_elev = Vec::with_capacity(n_cells);
    let cell_surface_area = vec![a_surf as f32; n_cells];
    let mut initial_stage = Vec::with_capacity(n_cells);

    let mut cell_htab_offsets = Vec::with_capacity(n_cells + 1);
    let mut cell_htab_elev = Vec::with_capacity(n_cells * KNOTS);
    let mut cell_htab_volume = Vec::with_capacity(n_cells * KNOTS);
    cell_htab_offsets.push(0u32);

    for j in 0..ny {
        for i in 0..nx {
            let orig_id = j * nx + i;
            let cx = (i as f64 + 0.5) * dx;
            let cy = (j as f64 + 0.5) * dx;
            let zmin = z_bed(i, j);
            let zmin_f32 = zmin as f32;
            cell_center_x.push(cx);
            cell_center_y.push(cy);
            cell_min_elev.push(zmin_f32);

            let bank_scale = 0.18 + 0.08 * ((orig_id % 7) as f64 / 6.0);
            let mut v_cum = 0.0_f64;
            cell_htab_elev.push(zmin as f32);
            cell_htab_volume.push(0.0);
            for k in 1..KNOTS {
                let dz0 = knot_dz[k - 1];
                let dz1 = knot_dz[k];
                let dz_mid = 0.5 * (dz0 + dz1);
                let frac = if dz_mid < 5.0 {
                    bank_scale + (0.35 - bank_scale) * (dz_mid / 5.0)
                } else if dz_mid < 7.0 {
                    0.35 + 0.65 * ((dz_mid - 5.0) / 2.0)
                } else {
                    1.0
                };
                v_cum += (dz1 - dz0) * a_surf * frac;
                cell_htab_elev.push((zmin + dz1) as f32);
                cell_htab_volume.push(v_cum as f32);
            }
            cell_htab_offsets.push(cell_htab_elev.len() as u32);

            let x = i as f64 / nx as f64;
            let y = j as f64 / ny as f64;
            let r2 = (x - 0.35).powi(2) + (y - 0.5).powi(2);
            let wave = 9.0 * (-r2 / 0.045).exp();
            let h0 = if partial_wet {
                if (y - 0.5).abs() < 0.28 || r2 < 0.10 {
                    1.5 + wave
                } else {
                    0.0
                }
            } else {
                1.2 + 0.8 * (1.0 - (y - 0.5).abs()) + wave
            };
            initial_stage.push(f64::from(zmin_f32) + h0);
        }
    }

    let n_faces = (nx - 1) * ny + nx * (ny - 1);
    let mut face_cell_a = Vec::with_capacity(n_faces);
    let mut face_cell_b = Vec::with_capacity(n_faces);
    let mut face_length = Vec::with_capacity(n_faces);
    let mut face_min_elev = Vec::with_capacity(n_faces);
    let mut face_dx = Vec::with_capacity(n_faces);
    let mut face_normal_x = Vec::with_capacity(n_faces);
    let mut face_normal_y = Vec::with_capacity(n_faces);

    for j in 0..ny {
        for i in 0..nx {
            let ca = j * nx + i;
            if i + 1 < nx {
                let cb = j * nx + (i + 1);
                let zf = f64::from(cell_min_elev[ca]).max(f64::from(cell_min_elev[cb])) - 0.15;
                face_cell_a.push(ca as u32);
                face_cell_b.push(cb as u32);
                face_length.push(dx as f32);
                face_min_elev.push(zf as f32);
                face_dx.push(dx);
                face_normal_x.push(1.0);
                face_normal_y.push(0.0);
            }
            if j + 1 < ny {
                let cb = (j + 1) * nx + i;
                let zf = f64::from(cell_min_elev[ca]).max(f64::from(cell_min_elev[cb])) - 0.15;
                face_cell_a.push(ca as u32);
                face_cell_b.push(cb as u32);
                face_length.push(dx as f32);
                face_min_elev.push(zf as f32);
                face_dx.push(dx);
                face_normal_x.push(0.0);
                face_normal_y.push(1.0);
            }
        }
    }

    let mut face_htab_offsets = Vec::with_capacity(n_faces + 1);
    let mut face_htab_elev = Vec::with_capacity(n_faces * KNOTS);
    let mut face_htab_area = Vec::with_capacity(n_faces * KNOTS);
    let mut face_htab_perimeter = Vec::with_capacity(n_faces * KNOTS);
    let mut face_htab_manning_n = Vec::with_capacity(n_faces * KNOTS);
    face_htab_offsets.push(0u32);

    for (f, &z_min) in face_min_elev.iter().enumerate() {
        let zf = f64::from(z_min);
        let chan_w = 0.22 * dx + 0.05 * dx * ((f % 5) as f64 / 4.0);
        let mut a_cum = 0.0_f64;
        face_htab_elev.push(zf as f32);
        face_htab_area.push(0.0);
        face_htab_perimeter.push(0.0);
        face_htab_manning_n.push(0.032);
        for k in 1..KNOTS {
            let dz0 = knot_dz[k - 1];
            let dz1 = knot_dz[k];
            let dz_mid = 0.5 * (dz0 + dz1);
            let width = if dz_mid < 5.0 {
                chan_w + (0.40 * dx - chan_w) * (dz_mid / 5.0)
            } else if dz_mid < 7.0 {
                0.40 * dx + 0.60 * dx * ((dz_mid - 5.0) / 2.0)
            } else {
                dx
            };
            a_cum += (dz1 - dz0) * width;
            let wet_p = width + 2.0 * dz1;
            let n_si = if dz1 < 5.0 { 0.032 } else { 0.055 };
            face_htab_elev.push((zf + dz1) as f32);
            face_htab_area.push(a_cum as f32);
            face_htab_perimeter.push(wet_p as f32);
            face_htab_manning_n.push(n_si);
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
        initial_stage,
    )
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn run_case(label: &str, nx: usize, ny: usize, enable_limiter: bool, partial_wet: bool) {
    let (mesh, init_stage) = build_bench_mesh(nx, ny, partial_wet);
    let cfg = GpuSolverConfig {
        enable_hilbert: true,
        enable_positivity_limiter: enable_limiter,
        enable_timestamps: true,
        ..Default::default()
    };
    let mut solver = WgpuExplicitSolver::new(&mesh, &init_stage, cfg).expect("GPU init failed");
    let info = solver.info().clone();
    let init_u128 = solver.initial_total_volume_u128();

    let dt = 0.25_f64;
    let batch_size = 10usize;
    let n_batches = 20usize; // 200 measured steps

    // Warmup 20 steps
    solver.step_batch(dt, 20).expect("warmup failed");

    let mut gpu_ms = Vec::with_capacity(n_batches);
    let mut wall_ms = Vec::with_capacity(n_batches);
    for _ in 0..n_batches {
        let rep = solver.step_batch(dt, batch_size).expect("batch failed");
        wall_ms.push((rep.wall_seconds * 1000.0) / batch_size as f64);
        if let Some(ts_s) = rep.gpu_timestamp_seconds {
            gpu_ms.push((ts_s * 1000.0) / batch_size as f64);
        }
    }

    solver.readback_state().expect("readback failed");
    let final_u128 = solver.total_volume_u128();
    let rel_err = final_u128.abs_diff(init_u128) as f64 / (init_u128.max(1) as f64);
    let max_q = solver
        .discharge()
        .iter()
        .fold(0.0_f64, |m, &q| m.max(q.abs()));

    let wall_med = median(wall_ms);
    let gpu_med = if gpu_ms.is_empty() {
        wall_med
    } else {
        median(gpu_ms)
    };

    // Logical DRAM bytes moved per step:
    // Face pass: face_meta(32) + 2*cell_z(16) + 2*face_htab_vec4(32) + face_qu(16) + face_hint(2) + face_dv(8) + face_carry(8) = 114 B/face
    // Cell pass: cell_meta(32) + cell_faces(16) + 4*face_dv(32) + cell_vol_u64(16) + cell_z(8) + 2*cell_htab(16) + cell_hint(2) = 122 B/cell
    // Optional limiter passes add: cell_meta(32)+cell_faces(16)+4*face_dv(32)+cell_vol(8)+src(4)+budget(16)+budget read(8)=116 B/cell + face_dv(8)+face_meta(32)+budget(16)=56 B/face
    let base_bytes = (mesh.face_count as f64) * 114.0 + (mesh.physical_cell_count as f64) * 122.0;
    let lim_bytes = if enable_limiter {
        (mesh.physical_cell_count as f64) * 116.0 + (mesh.face_count as f64) * 56.0
    } else {
        0.0
    };
    let useful_bw_gbs = ((base_bytes + lim_bytes) / (gpu_med * 1e-3)) / 1e9;

    println!(
        "{label:<44} | {:>6.1} MiB | {:>6.3} ms | {:>6.3} ms | {:>6.1} GB/s | {:>8.2e} | max|Q|={:>6.1}",
        info.vram_bytes as f64 / (1024.0 * 1024.0),
        gpu_med,
        wall_med,
        useful_bw_gbs,
        rel_err,
        max_q,
    );
}

fn main() {
    let adapters = probe_wgpu_adapters().expect("adapter probe failed");
    if adapters.is_empty() {
        eprintln!("No hardware wgpu adapter found; cannot run gpu_bench.");
        return;
    }
    let a = &adapters[0];
    println!(
        "Adapter: {} ({}, {}, est VRAM={} MiB, timestamps={})",
        a.capabilities.name,
        a.backend_name,
        a.device_type_name,
        a.capabilities.vram_bytes / (1 << 20),
        a.supports_timestamps
    );
    println!(
        "{:<44} | {:>10} | {:>9} | {:>9} | {:>11} | {:>8} | Peak Flow",
        "Case (30-knot AoSoA-32 Hilbert Fixed64)",
        "VRAM",
        "GPU Med",
        "Wall Med",
        "Useful BW",
        "RelVolErr",
    );
    println!("{}", "-".repeat(120));

    run_case(
        "100k (400x250) 2-pass Bates (100% wet)",
        400,
        250,
        false,
        false,
    );
    run_case(
        "100k (400x250) Positivity-Limited (65% wet)",
        400,
        250,
        true,
        true,
    );
    run_case(
        "500k (800x625) 2-pass Bates (100% wet)",
        800,
        625,
        false,
        false,
    );
    run_case(
        "500k (800x625) Positivity-Limited (65% wet)",
        800,
        625,
        true,
        true,
    );
}
