//! Comprehensive Tier 1 + Tier 2 I/O Benchmark & Verification Harness.
//!
//! Subcommands:
//!   mesh-cache <LABEL> <PLAN_HDF> <CACHE_DIR>
//!       Benchmarks direct HDF load vs mmap HDF load vs `.fumesh` mmap cache hit, and verifies
//!       100% bit-exact equality of every cell, face, face_point, edge vector, and hydraulic curve.
//!   io-suite <LABEL> <NATIVE_HDF> <OUT_DIR> [KEEP_DIR] [SMB_DIR]
//!       Benchmarks SIMD deflate (`libdeflater`), overlapped `Stage` pre-copy vs synchronous
//!       `full`, canonical dry + `--slim-quantize` (`1e-4`, `1e-3`) with strict `max_err <= tol`,
//!       and direct SMB vs `--stage-dir` local NVMe + 16 MiB async contiguous flush.

use fast_unsteady_2d::geometry::Geometry;
use fast_unsteady_2d::mesh_cache;
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{
    attr_f32, attr_i32_array, attr_str, attr_str_array, f32_dataset, f64_dataset, string_dataset,
};
use fast_unsteady_h5::campaign::{AreaPeakRow, CampaignPack, PackGeometry, StormMeta};
use fast_unsteady_h5::flush::{AsyncFlusher, allocate_stage_path, flush_staged_file};
use fast_unsteady_h5::image::{
    read_open_external_geometry_shell, read_open_image_passthrough, read_open_minimal_geometry,
};
use fast_unsteady_h5::slim::{
    FIM_SLIM_SERIES_ROOT, FIM_SLIM_SUMMARY_ROOT, FimSlimPolicy, apply_fim_slim_with_beds,
    optimize_envelope_storage,
};
use fast_unsteady_h5::stage::{Stage, StageOptions};
use fast_unsteady_h5::{File, write_new};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

const RUN_PRODUCT_GROUPS: &[&str] = &[
    "Results",
    "Computation Block",
    "DSS Time Series",
    "Unsteady Time Series",
];

fn run_mesh_cache_bench(label: &str, hdf_path: &Path, cache_dir: &Path) {
    let _ = std::fs::remove_dir_all(cache_dir);
    std::fs::create_dir_all(cache_dir).unwrap();

    // 1. Baseline: full-file read (`H5::open_in_memory`) + `Geometry::read` (pre-Track behavior)
    let t0 = Instant::now();
    let h5_mem = H5::open_in_memory(hdf_path).expect("H5::open_in_memory");
    let open_mem_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let geom_direct = Geometry::read(&h5_mem).expect("Geometry::read");
    let geom_direct_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let baseline_total_ms = open_mem_ms + geom_direct_ms;
    drop(h5_mem);

    // 2. Cache miss (populates `.fumesh` atomically)
    let t2 = Instant::now();
    let h5_mmap = H5::open(hdf_path).expect("H5::open mmap");
    let open_mmap_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let (_geom_miss, miss_stats) =
        mesh_cache::load_or_build(cache_dir, hdf_path, || Geometry::read(&h5_mmap))
            .expect("cache miss build");
    assert!(!miss_stats.cache_hit);
    drop(_geom_miss);
    drop(h5_mmap);

    // 3. Cache hit (best of 3 warm mmap loads)
    let mut best_hit_total_ms = f64::INFINITY;
    let mut best_open_ms = 0.0;
    let mut best_digest_ms = 0.0;
    let mut best_load_ms = 0.0;
    let mut geom_hit_opt = None;
    for _ in 0..3 {
        let th0 = Instant::now();
        let h5_m = H5::open(hdf_path).expect("H5::open");
        let o_ms = th0.elapsed().as_secs_f64() * 1000.0;
        let (g_hit, hit_stats) =
            mesh_cache::load_or_build(cache_dir, hdf_path, || panic!("unexpected cache miss"))
                .expect("cache hit");
        let total = th0.elapsed().as_secs_f64() * 1000.0;
        assert!(hit_stats.cache_hit);
        if total < best_hit_total_ms {
            best_hit_total_ms = total;
            best_open_ms = o_ms;
            best_digest_ms = hit_stats.digest_ms;
            best_load_ms = hit_stats.load_ms;
        }
        geom_hit_opt = Some(g_hit);
        drop(h5_m);
    }

    let geom_hit = geom_hit_opt.unwrap();
    mesh_cache::verify_bit_exact(&geom_direct, &geom_hit).expect("fumesh bit-exact parity");

    let cells: usize = geom_direct
        .areas
        .iter()
        .map(|a| a.mesh.physical_cell_count)
        .sum();
    let faces: usize = geom_direct.areas.iter().map(|a| a.mesh.faces.len()).sum();
    let hdf_bytes = std::fs::metadata(hdf_path).unwrap().len();
    let speedup = baseline_total_ms / best_hit_total_ms.max(0.01);

    println!(
        "{{\"bench\":\"mesh_cache\",\"model\":{:?},\"cells\":{},\"faces\":{},\"hdf_bytes\":{},\"fumesh_bytes\":{},\
\"baseline_open_ms\":{:.2},\"baseline_geom_ms\":{:.2},\"baseline_total_ms\":{:.2},\
\"mmap_open_ms\":{:.2},\"cache_miss_digest_ms\":{:.2},\"cache_miss_write_ms\":{:.2},\
\"hit_open_ms\":{:.2},\"hit_digest_ms\":{:.2},\"hit_load_ms\":{:.2},\"hit_total_ms\":{:.2},\
\"speedup\":{:.2},\"bit_exact\":true}}",
        label,
        cells,
        faces,
        hdf_bytes,
        miss_stats.cache_bytes,
        open_mem_ms,
        geom_direct_ms,
        baseline_total_ms,
        open_mmap_ms,
        miss_stats.digest_ms,
        miss_stats.write_ms,
        best_open_ms,
        best_digest_ms,
        best_load_ms,
        best_hit_total_ms,
        speedup
    );
}

struct RealResults {
    mesh_name: String,
    nt: usize,
    n_cells: usize,
    n_faces: usize,
    times: Vec<f64>,
    stamps: Vec<String>,
    series: Vec<(String, Vec<u64>, Vec<f32>)>,
    summaries: Vec<(String, Vec<u64>, Vec<f32>)>,
    max_wse: Vec<f32>,
    max_days: Vec<f32>,
    min_elev: Vec<f32>,
}

fn load_real_results(h5: &H5) -> RealResults {
    let (subgroups, _) = h5.members(FIM_SLIM_SERIES_ROOT).expect("2D Flow Areas TS");
    let mesh_name = subgroups[0].clone();
    let ts_root = format!("{FIM_SLIM_SERIES_ROOT}/{mesh_name}");
    let sum_root = format!("{FIM_SLIM_SUMMARY_ROOT}/{mesh_name}");

    let times = h5
        .f64_array("Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Time")
        .map(|(_, v)| v)
        .unwrap_or_else(|_| vec![0.0]);
    let stamps = h5
        .dataset(
            "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Time Date Stamp",
        )
        .ok()
        .flatten()
        .and_then(|ds| {
            let n = ds.shape().first().copied().unwrap_or(0) as usize;
            let raw = ds.read_raw_bytes().ok()?;
            let w = raw.len().checked_div(n)?;
            Some(
                raw.chunks_exact(w)
                    .map(|c| {
                        let end = c.iter().position(|&b| b == 0).unwrap_or(c.len());
                        String::from_utf8_lossy(&c[..end]).trim_end().to_owned()
                    })
                    .collect(),
            )
        })
        .unwrap_or_else(|| {
            (0..times.len())
                .map(|i| format!("01Jan2000 {:02}:00:00", i % 24))
                .collect()
        });

    let mut series = Vec::new();
    let (_, ts_ds) = h5.members(&ts_root).unwrap();
    let mut nt = 0usize;
    let mut n_cells = 0usize;
    let mut n_faces = 0usize;
    for name in ts_ds {
        if let Ok((sh, vals)) = h5.f32_array(&format!("{ts_root}/{name}"))
            && sh.len() == 2
            && sh[0] == times.len() as u64
        {
            if name == "Water Surface" {
                nt = sh[0] as usize;
                n_cells = sh[1] as usize;
            } else if name == "Face Velocity" || name == "Face Flow" {
                n_faces = sh[1] as usize;
            }
            series.push((name, sh, vals));
        }
    }

    let mut summaries = Vec::new();
    let mut max_wse = Vec::new();
    let mut max_days = Vec::new();
    if let Ok((_, sum_ds)) = h5.members(&sum_root) {
        for name in sum_ds {
            if matches!(
                name.as_str(),
                "Maximum Water Surface"
                    | "Minimum Water Surface"
                    | "Maximum Face Velocity"
                    | "Minimum Face Velocity"
                    | "Cell Maximum Water Surface Error"
            ) && let Ok((sh, vals)) = h5.f32_array(&format!("{sum_root}/{name}"))
            {
                if name == "Maximum Water Surface" && sh.len() == 2 && sh[0] == 2 {
                    let cols = sh[1] as usize;
                    max_wse = vals[..cols].to_vec();
                    max_days = vals[cols..2 * cols].to_vec();
                }
                summaries.push((name, sh, vals));
            }
        }
    }

    let min_elev = h5
        .f32_array(&format!(
            "Geometry/2D Flow Areas/{mesh_name}/Cells Minimum Elevation"
        ))
        .map(|(_, v)| v)
        .unwrap_or_else(|_| vec![0.0; n_cells]);

    RealResults {
        mesh_name,
        nt,
        n_cells,
        n_faces,
        times,
        stamps,
        series,
        summaries,
        max_wse,
        max_days,
        min_elev,
    }
}

fn attach_results(file: &mut File, res: &RealResults, envelope_only: bool) {
    let ts_base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let ts_root = format!("{ts_base}/2D Flow Areas/{}", res.mesh_name);
    let sum_root = format!("{FIM_SLIM_SUMMARY_ROOT}/{}", res.mesh_name);

    file.group_attrs.push((
        "Results/Unsteady".into(),
        vec![attr_str("Program Name", "ras-commander-fast-unsteady")],
    ));
    file.group_attrs.push((
        "Results/Unsteady/Summary".into(),
        vec![attr_str("Solution", "Unsteady Finished Successfully")],
    ));

    if !envelope_only {
        file.datasets.push(f64_dataset(
            &format!("{ts_base}/Time"),
            &[res.times.len() as u64],
            &res.times,
            vec![
                attr_i32_array("Number of actual Time Steps", &[res.times.len() as i32]),
                attr_str("Time", "days"),
            ],
        ));
        file.datasets.push(string_dataset(
            &format!("{ts_base}/Time Date Stamp"),
            19,
            &res.stamps,
            true,
        ));
        for (name, shape, vals) in &res.series {
            let (units, location, orientation) = if name.contains("Water Surface") {
                ("ft", "Cells", "Scalar")
            } else if name.contains("Velocity") {
                ("ft/s", "Faces", "Normal")
            } else if name.contains("Flow") {
                ("cfs", "Faces", "Normal")
            } else {
                ("in", "Cells", "Scalar")
            };
            file.datasets.push(f32_dataset(
                &format!("{ts_root}/{name}"),
                shape,
                vals,
                vec![
                    attr_str("Can Interpolate", "True"),
                    attr_str("Can Plot", "True"),
                    attr_str("Columns", location),
                    attr_str("Coverage", "Wet"),
                    attr_str("Location", location),
                    attr_f32("Maximum Value of Data Set", 0.0),
                    attr_str("Name", name),
                    attr_str("Orientation", orientation),
                    attr_str("Rows", "Times"),
                    attr_str("Units", units),
                ],
            ));
        }
    }

    for (name, shape, vals) in &res.summaries {
        if envelope_only
            && !matches!(
                name.as_str(),
                "Maximum Water Surface" | "Minimum Water Surface" | "Maximum Face Velocity"
            )
        {
            continue;
        }
        let attrs = if name.contains("Water Surface") && !name.contains("Error") {
            vec![
                attr_str_array("Rows Variables", 16, &[2], &["WSEL", "Time"]),
                attr_str_array("Units", 16, &[2], &["ft", "days"]),
            ]
        } else {
            let loc = if name.contains("Face") {
                "Faces"
            } else {
                "Cells"
            };
            vec![
                attr_str("Location", loc),
                attr_str("Name", name),
                attr_str_array("Rows Variables", 16, &[2], &["Value", "Time"]),
                attr_str_array("Units per row", 16, &[2], &["ft/s", "days"]),
            ]
        };
        file.datasets.push(f32_dataset(
            &format!("{sum_root}/{name}"),
            shape,
            vals,
            attrs,
        ));
    }
}

fn file_sha256(path: &Path) -> String {
    let mut f = std::fs::File::open(path).unwrap();
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf).unwrap();
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let out = h.finalize();
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for b in out {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

fn time_write(file: &File, out: &Path) -> (f64, u64) {
    let _ = std::fs::remove_file(out);
    let t0 = Instant::now();
    write_new(file, out).expect("write_new");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let bytes = std::fs::metadata(out).unwrap().len();
    (ms, bytes)
}

fn run_io_suite(
    label: &str,
    src: &Path,
    out_dir: &Path,
    keep_dir: Option<&Path>,
    smb_dir: Option<&Path>,
) {
    std::fs::create_dir_all(out_dir).unwrap();
    if let Some(k) = keep_dir {
        std::fs::create_dir_all(k).unwrap();
    }
    let h5 = H5::open(src).expect("H5::open");
    let full_tpl =
        Arc::new(read_open_image_passthrough(&h5.file, RUN_PRODUCT_GROUPS).expect("full tpl"));
    let min_tpl =
        Arc::new(read_open_minimal_geometry(&h5.file, RUN_PRODUCT_GROUPS).expect("min tpl"));
    let shared_geom_str = src.to_string_lossy().into_owned();
    let ext_tpl = Arc::new(
        read_open_external_geometry_shell(&h5.file, RUN_PRODUCT_GROUPS, &shared_geom_str)
            .expect("ext tpl"),
    );
    let res = load_real_results(&h5);
    let mut beds = BTreeMap::new();
    beds.insert(res.mesh_name.clone(), res.min_elev.clone());

    // 1. Baseline `full` synchronous vs Overlapped `Stage` during a simulated 1.0 s GPU solve
    let mut img_full = full_tpl.as_ref().clone();
    attach_results(&mut img_full, &res, false);
    let full_sync_out = out_dir.join(format!("{label}_full_sync.hdf"));
    let (full_sync_ms, full_sync_bytes) = time_write(&img_full, &full_sync_out);
    let _ = std::fs::remove_file(&full_sync_out);

    // Give NTFS/NVMe write cache a brief breather before timing overlapped Stage on multi-GB files
    if full_sync_bytes > 500_000_000 {
        std::thread::sleep(Duration::from_secs(2));
    }
    let full_ovl_out = out_dir.join(format!("{label}_full_overlapped.hdf"));
    let _ = std::fs::remove_file(&full_ovl_out);
    let stage = Stage::start_with_options(full_tpl.clone(), &full_ovl_out, StageOptions::default())
        .expect("Stage::start");
    // Simulate a 1.0 s GPU/LTS solve while `hdf-stage` writes the multi-GB template in background.
    std::thread::sleep(Duration::from_millis(1000));
    let t_fin = Instant::now();
    let st_metrics = stage.finish(&img_full, &[]).expect("Stage::finish");
    let full_overlapped_post_solve_ms = t_fin.elapsed().as_secs_f64() * 1000.0;
    let full_overlapped_bytes = std::fs::metadata(&full_ovl_out).unwrap().len();
    let ovl_sha1 = file_sha256(&full_ovl_out);
    let _ = std::fs::remove_file(&full_ovl_out);

    // On models <= 1 GB, repeat `Stage` to prove deterministic bitwise SHA-256 identity.
    if full_overlapped_bytes <= 1_000_000_000 {
        let stage2 =
            Stage::start_with_options(full_tpl.clone(), &full_ovl_out, StageOptions::default())
                .expect("Stage::start 2");
        let _ = stage2.finish(&img_full, &[]).expect("Stage::finish 2");
        let ovl_sha2 = file_sha256(&full_ovl_out);
        assert_eq!(
            ovl_sha1, ovl_sha2,
            "Stage full output must be deterministic"
        );
        let _ = std::fs::remove_file(&full_ovl_out);
    }
    drop(img_full);

    // 2. SIMD deflate (`libdeflater`) `fim-slim` (d4, d1, ext d4, ext d1) + `envelope-only`
    let run_slim = |tpl: &Arc<File>, lvl: u32, q: Option<f32>, tag: &str| {
        let mut img = tpl.as_ref().clone();
        attach_results(&mut img, &res, false);
        let policy = FimSlimPolicy {
            deflate_level: lvl,
            quantize_ft: q,
            ..Default::default()
        };
        let stats = apply_fim_slim_with_beds(&mut img, &policy, Some(&beds));
        if let Some(tol) = q {
            assert!(
                stats.quantize_max_abs_err <= tol,
                "{label} {tag}: max_err {} > tol {tol}",
                stats.quantize_max_abs_err
            );
        }
        let path = out_dir.join(format!("{label}_{tag}.hdf"));
        let (ms, bytes) = time_write(&img, &path);
        (ms, bytes, stats, path)
    };

    let (slim4_ms, slim4_bytes, slim4_st, slim4_path) = run_slim(&min_tpl, 4, None, "fim_slim_d4");
    let (slim1_ms, slim1_bytes, _, slim1_path) = run_slim(&min_tpl, 1, None, "fim_slim_d1");
    let (ext4_ms, ext4_bytes, _, ext4_path) = run_slim(&ext_tpl, 4, None, "fim_slim_ext_d4");
    let (ext1_ms, ext1_bytes, _, ext1_path) = run_slim(&ext_tpl, 1, None, "fim_slim_ext_d1");

    // 3. Tier 2 #7: Opt-in Mantissa Quantization (`1e-4` ft and `1e-3` ft)
    let (q1e4_d4_ms, q1e4_d4_bytes, q1e4_d4_st, q1e4_d4_path) =
        run_slim(&min_tpl, 4, Some(1e-4), "fim_slim_d4_q1e4");
    let (q1e4_d1_ms, q1e4_d1_bytes, q1e4_d1_st, q1e4_d1_path) =
        run_slim(&min_tpl, 1, Some(1e-4), "fim_slim_d1_q1e4");
    let (q1e3_d1_ms, q1e3_d1_bytes, q1e3_d1_st, q1e3_d1_path) =
        run_slim(&min_tpl, 1, Some(1e-3), "fim_slim_d1_q1e3");

    // 4. `envelope-only` + 16-storm `CampaignPack` (lossless & quantized 1e-4)
    let mut img_env1 = File::default();
    attach_results(&mut img_env1, &res, true);
    optimize_envelope_storage(&mut img_env1, 1);
    let env1_path = out_dir.join(format!("{label}_envelope_d1.hdf"));
    let (env1_ms, env1_bytes) = time_write(&img_env1, &env1_path);
    drop(img_env1);

    let n_storms = 16usize;
    let phys_cells = res.min_elev.len().min(res.max_wse.len());
    let build_pack = |geom: PackGeometry, lvl: u32, q: Option<f32>| -> CampaignPack {
        let mut pack = CampaignPack::new("tier1-iobench")
            .with_deflate_level(lvl)
            .with_geometry(geom)
            .with_quantize_ft(q)
            .with_bed_elevations(res.mesh_name.clone(), res.min_elev[..phys_cells].to_vec());
        for s in 0..n_storms {
            let offset = s as f32 * 0.05;
            let max_wse: Vec<f32> = res.max_wse[..phys_cells]
                .iter()
                .zip(&res.min_elev[..phys_cells])
                .map(|(&z, &bed)| if z <= bed { bed } else { z + offset })
                .collect();
            let max_days = res.max_days[..phys_cells].to_vec();
            let max_depth: Vec<f32> = max_wse
                .iter()
                .zip(&res.min_elev[..phys_cells])
                .map(|(&z, &bed)| (z - bed).max(0.0))
                .collect();
            pack.push_storm(
                StormMeta {
                    storm_index: s as i32,
                    plan: format!("{label}-storm-{s:02}.hdf"),
                    rain_scale: 0.5 + 0.1 * s as f64,
                    exit_code: 0,
                    wall_seconds: 1.0,
                    corrections: Vec::new(),
                    unqualified_features: Vec::new(),
                },
                vec![AreaPeakRow {
                    area: res.mesh_name.clone(),
                    max_wse,
                    max_days,
                    max_depth,
                    max_speed: None,
                }],
            )
            .unwrap();
        }
        pack
    };

    let pack_emb = build_pack(PackGeometry::Embedded(min_tpl.as_ref().clone()), 1, None);
    let pack_emb_path = out_dir.join(format!("{label}_campaign16_emb_d1.h5"));
    let _ = std::fs::remove_file(&pack_emb_path);
    let t0 = Instant::now();
    let pack_emb_st = pack_emb.write_to(&pack_emb_path).unwrap();
    let pack_emb_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let pack_ext = build_pack(PackGeometry::ExternalLink(shared_geom_str), 1, None);
    let pack_ext_path = out_dir.join(format!("{label}_campaign16_ext_d1.h5"));
    let _ = std::fs::remove_file(&pack_ext_path);
    let t0 = Instant::now();
    let pack_ext_st = pack_ext.write_to(&pack_ext_path).unwrap();
    let pack_ext_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let pack_q = build_pack(
        PackGeometry::Embedded(min_tpl.as_ref().clone()),
        1,
        Some(1e-4),
    );
    let pack_q_path = out_dir.join(format!("{label}_campaign16_emb_d1_q1e4.h5"));
    let _ = std::fs::remove_file(&pack_q_path);
    let t0 = Instant::now();
    let pack_q_st = pack_q.write_to(&pack_q_path).unwrap();
    let pack_q_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 5. Tier 2 #8: Real SMB direct write vs `--stage-dir` NVMe + 16 MiB contiguous flush
    let mut smb_direct_ms = -1.0f64;
    let mut smb_stage_local_ms = -1.0f64;
    let mut smb_stage_flush_ms = -1.0f64;
    let mut smb_stage_total_ms = -1.0f64;
    let mut smb_async4_direct_ms = -1.0f64;
    let mut smb_async4_stage_submit_ms = -1.0f64;
    let mut smb_async4_stage_total_ms = -1.0f64;
    if let Some(smb) = smb_dir {
        std::fs::create_dir_all(smb).unwrap();
        let mut img_smb = min_tpl.as_ref().clone();
        attach_results(&mut img_smb, &res, false);
        let pol = FimSlimPolicy {
            deflate_level: 1,
            ..Default::default()
        };
        let _ = apply_fim_slim_with_beds(&mut img_smb, &pol, Some(&beds));

        let direct_dst = smb.join(format!("{label}_smb_direct.hdf"));
        let _ = std::fs::remove_file(&direct_dst);
        let t0 = Instant::now();
        write_new(&img_smb, &direct_dst).expect("direct SMB write");
        smb_direct_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let _ = std::fs::remove_file(&direct_dst);

        let staged_dst = smb.join(format!("{label}_smb_staged.hdf"));
        let _ = std::fs::remove_file(&staged_dst);
        let stage_dir = out_dir.join("nvme_stage");
        let t1 = Instant::now();
        let local_tmp = allocate_stage_path(&stage_dir, &staged_dst).unwrap();
        write_new(&img_smb, &local_tmp).expect("local NVMe stage write");
        smb_stage_local_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let rep = flush_staged_file(&local_tmp, &staged_dst, false).expect("16 MiB SMB flush");
        smb_stage_flush_ms = rep.flush_ms;
        smb_stage_total_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let _ = std::fs::remove_file(&staged_dst);

        // 4-storm sweep: direct serial SMB vs `--stage-dir` + `AsyncFlusher` (2 workers, 16 MiB)
        let t_d4 = Instant::now();
        for s in 0..4usize {
            let p = smb.join(format!("{label}_smb_d4_s{s}.hdf"));
            let _ = std::fs::remove_file(&p);
            write_new(&img_smb, &p).unwrap();
            let _ = std::fs::remove_file(&p);
        }
        smb_async4_direct_ms = t_d4.elapsed().as_secs_f64() * 1000.0;

        let t_s4 = Instant::now();
        let flusher = AsyncFlusher::new(2, 4);
        let mut dsts = Vec::new();
        for s in 0..4usize {
            let p = smb.join(format!("{label}_smb_s4_s{s}.hdf"));
            let _ = std::fs::remove_file(&p);
            let local_p = allocate_stage_path(&stage_dir, &p).unwrap();
            write_new(&img_smb, &local_p).unwrap();
            flusher.submit(local_p, p.clone(), false).unwrap();
            dsts.push(p);
        }
        smb_async4_stage_submit_ms = t_s4.elapsed().as_secs_f64() * 1000.0;
        let _ = flusher.finish().unwrap();
        smb_async4_stage_total_ms = t_s4.elapsed().as_secs_f64() * 1000.0;
        for p in dsts {
            let _ = std::fs::remove_file(&p);
        }
    }

    if let Some(k) = keep_dir {
        for p in [
            &slim4_path,
            &slim1_path,
            &ext4_path,
            &q1e4_d4_path,
            &env1_path,
            &pack_emb_path,
            &pack_ext_path,
        ] {
            let dst = k.join(p.file_name().unwrap());
            let _ = std::fs::copy(p, dst);
        }
    }
    for p in [
        &slim4_path,
        &slim1_path,
        &ext4_path,
        &ext1_path,
        &q1e4_d4_path,
        &q1e4_d1_path,
        &q1e3_d1_path,
        &env1_path,
        &pack_emb_path,
        &pack_ext_path,
        &pack_q_path,
    ] {
        let _ = std::fs::remove_file(p);
    }

    println!(
        "{{\"bench\":\"io_suite\",\"model\":{:?},\"mesh\":{:?},\"nt\":{},\"cells\":{},\"faces\":{},\
\"full_sync_ms\":{:.2},\"full_sync_bytes\":{},\
\"full_overlapped_post_solve_ms\":{:.2},\"full_overlapped_template_ms\":{:.2},\"full_overlapped_bytes\":{},\"full_clone_method\":{:?},\
\"fim_slim_d4_ms\":{:.2},\"fim_slim_d4_bytes\":{},\"canonical_dry_count\":{},\
\"fim_slim_d1_ms\":{:.2},\"fim_slim_d1_bytes\":{},\
\"fim_slim_ext_d4_ms\":{:.2},\"fim_slim_ext_d4_bytes\":{},\
\"fim_slim_ext_d1_ms\":{:.2},\"fim_slim_ext_d1_bytes\":{},\
\"q1e4_d4_ms\":{:.2},\"q1e4_d4_bytes\":{},\"q1e4_d4_max_err\":{:.6e},\
\"q1e4_d1_ms\":{:.2},\"q1e4_d1_bytes\":{},\"q1e4_d1_max_err\":{:.6e},\
\"q1e3_d1_ms\":{:.2},\"q1e3_d1_bytes\":{},\"q1e3_d1_max_err\":{:.6e},\
\"envelope_d1_ms\":{:.2},\"envelope_d1_bytes\":{},\
\"pack16_emb_d1_ms\":{:.2},\"pack16_emb_d1_bytes\":{},\
\"pack16_ext_d1_ms\":{:.2},\"pack16_ext_d1_bytes\":{},\
\"pack16_q1e4_d1_ms\":{:.2},\"pack16_q1e4_d1_bytes\":{},\
\"smb_direct_ms\":{:.2},\"smb_stage_local_ms\":{:.2},\"smb_stage_flush_ms\":{:.2},\"smb_stage_total_ms\":{:.2},\
\"smb_async4_direct_ms\":{:.2},\"smb_async4_stage_submit_ms\":{:.2},\"smb_async4_stage_total_ms\":{:.2}}}",
        label,
        res.mesh_name,
        res.nt,
        res.n_cells,
        res.n_faces,
        full_sync_ms,
        full_sync_bytes,
        full_overlapped_post_solve_ms,
        st_metrics.template_time.as_secs_f64() * 1000.0,
        full_overlapped_bytes,
        st_metrics.clone_method,
        slim4_ms,
        slim4_bytes,
        slim4_st.canonicalized_dry_values,
        slim1_ms,
        slim1_bytes,
        ext4_ms,
        ext4_bytes,
        ext1_ms,
        ext1_bytes,
        q1e4_d4_ms,
        q1e4_d4_bytes,
        q1e4_d4_st.quantize_max_abs_err,
        q1e4_d1_ms,
        q1e4_d1_bytes,
        q1e4_d1_st.quantize_max_abs_err,
        q1e3_d1_ms,
        q1e3_d1_bytes,
        q1e3_d1_st.quantize_max_abs_err,
        env1_ms,
        env1_bytes,
        pack_emb_ms,
        pack_emb_st.output_bytes,
        pack_ext_ms,
        pack_ext_st.output_bytes,
        pack_q_ms,
        pack_q_st.output_bytes,
        smb_direct_ms,
        smb_stage_local_ms,
        smb_stage_flush_ms,
        smb_stage_total_ms,
        smb_async4_direct_ms,
        smb_async4_stage_submit_ms,
        smb_async4_stage_total_ms
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: tier1_iobench <mesh-cache|io-suite> ...");
        std::process::exit(2);
    }
    match args[0].as_str() {
        "mesh-cache" => {
            if args.len() < 4 {
                eprintln!("usage: tier1_iobench mesh-cache <LABEL> <HDF> <CACHE_DIR>");
                std::process::exit(2);
            }
            run_mesh_cache_bench(&args[1], Path::new(&args[2]), Path::new(&args[3]));
        }
        "io-suite" => {
            if args.len() < 4 {
                eprintln!(
                    "usage: tier1_iobench io-suite <LABEL> <HDF> <OUT_DIR> [KEEP_DIR] [SMB_DIR]"
                );
                std::process::exit(2);
            }
            let keep = args
                .get(4)
                .filter(|s| !s.is_empty() && *s != "-")
                .map(Path::new);
            let smb = args
                .get(5)
                .filter(|s| !s.is_empty() && *s != "-")
                .map(Path::new);
            run_io_suite(
                &args[1],
                Path::new(&args[2]),
                Path::new(&args[3]),
                keep,
                smb,
            );
        }
        other => {
            eprintln!("unknown subcommand {other}");
            std::process::exit(2);
        }
    }
}
