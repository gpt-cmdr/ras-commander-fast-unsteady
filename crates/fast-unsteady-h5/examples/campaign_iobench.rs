//! Comprehensive HDF5 I/O campaign benchmark across real HEC-RAS 2D meshes.
//!
//! Reads a completed native 2D HDF (`<MODEL>.hdf`), extracts the exact real 2D result arrays
//! (Water Surface, Face Velocity, Cumulative Precipitation/Excess/Infiltration, Summary
//! Maximum Water Surface / Maximum Face Velocity, etc.), and benchmarks:
//! - `full` (baseline HEC-RAS / default `fast-unsteady`: full plan passthrough + (1, N) deflate-1 no shuffle)
//! - `fim-slim-full-geom` (full plan passthrough + exact FIM Commander `hdf_slim` filtering & (16, 16384) shuffle+deflate(4))
//! - `fim-slim` (minimal mapping geometry cached once + exact FIM Commander `hdf_slim` packing, deflate(4) & deflate(1))
//! - `fim-slim-extlink` (HDF5 external link to shared geometry + exact FIM Commander packing)
//! - `envelope-only` (summary extrema only, shuffled+deflate(1) & uncompressed)
//! - `campaign-pack` (16-storm `[16, N_cells]` float32 matrix in ONE HDF5 file with minimal geometry once, or external link)
//! - 16-storm sweep with resident geometry & double-buffered async writer pool!

use fast_unsteady_h5::build::{
    attr_f32, attr_i32_array, attr_str, attr_str_array, f32_dataset, f64_dataset, string_dataset,
};
use fast_unsteady_h5::campaign::{AreaPeakRow, CampaignPack, PackGeometry, StormMeta};
use fast_unsteady_h5::image::{
    read_open_external_geometry_shell, read_open_image_passthrough, read_open_minimal_geometry,
};
use fast_unsteady_h5::slim::{
    FIM_SLIM_SERIES_ROOT, FIM_SLIM_SUMMARY_ROOT, FimSlimPolicy, apply_fim_slim,
    optimize_envelope_storage,
};
use fast_unsteady_h5::{File, write_new};
use hdf5_reader::Hdf5File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const RUN_PRODUCT_GROUPS: &[&str] = &[
    "Results",
    "Computation Block",
    "DSS Time Series",
    "Unsteady Time Series",
];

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

fn read_f32_ds(h5: &Hdf5File, path: &str) -> Option<(Vec<u64>, Vec<f32>)> {
    let ds = h5.dataset(path).ok()?;
    let shape = ds.shape().to_vec();
    let raw = ds.read_raw_bytes().ok()?;
    let vals: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    Some((shape, vals))
}

fn read_f64_ds(h5: &Hdf5File, path: &str) -> Option<Vec<f64>> {
    let ds = h5.dataset(path).ok()?;
    let raw = ds.read_raw_bytes().ok()?;
    Some(
        raw.as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect(),
    )
}

fn load_real_results(h5: &Hdf5File) -> RealResults {
    let areas_grp = h5.group(FIM_SLIM_SERIES_ROOT).expect("2D Flow Areas TS");
    let (subgroups, _) = areas_grp.members().expect("members");
    let mesh_name = subgroups[0].name().to_owned();
    let ts_root = format!("{FIM_SLIM_SERIES_ROOT}/{mesh_name}");
    let sum_root = format!("{FIM_SLIM_SUMMARY_ROOT}/{mesh_name}");

    let times = read_f64_ds(
        h5,
        "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Time",
    )
    .unwrap_or_else(|| vec![0.0]);
    let stamps = h5
        .dataset(
            "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Time Date Stamp",
        )
        .ok()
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
    let (_, ts_ds) = h5.group(&ts_root).unwrap().members().unwrap();
    let mut nt = 0usize;
    let mut n_cells = 0usize;
    let mut n_faces = 0usize;
    for d in ts_ds {
        let name = d.name().to_owned();
        let shape = d.shape().to_vec();
        if shape.len() == 2
            && shape[0] == times.len() as u64
            && let Some((sh, vals)) = read_f32_ds(h5, &format!("{ts_root}/{name}"))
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
    if let Ok(sg) = h5.group(&sum_root) {
        let (_, sum_ds) = sg.members().unwrap();
        for d in sum_ds {
            let name = d.name().to_owned();
            if matches!(
                name.as_str(),
                "Maximum Water Surface"
                    | "Minimum Water Surface"
                    | "Maximum Face Velocity"
                    | "Minimum Face Velocity"
                    | "Cell Maximum Water Surface Error"
            ) && let Some((sh, vals)) = read_f32_ds(h5, &format!("{sum_root}/{name}"))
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

    let min_elev = read_f32_ds(
        h5,
        &format!("Geometry/2D Flow Areas/{mesh_name}/Cells Minimum Elevation"),
    )
    .map(|(_, v)| v)
    .unwrap_or_else(|| vec![0.0; n_cells]);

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

fn time_write(file: &File, out: &Path) -> (f64, u64) {
    let _ = std::fs::remove_file(out);
    let t0 = Instant::now();
    write_new(file, out).expect("write_new");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let bytes = std::fs::metadata(out).unwrap().len();
    (ms, bytes)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: campaign_iobench <LABEL> <NATIVE_HDF> <OUT_DIR> [KEEP_DIR]");
        std::process::exit(2);
    }
    let label = &args[0];
    let src = PathBuf::from(&args[1]);
    let out_dir = PathBuf::from(&args[2]);
    let keep = args.get(3).map(PathBuf::from);
    std::fs::create_dir_all(&out_dir).unwrap();
    if let Some(k) = &keep {
        std::fs::create_dir_all(k).unwrap();
    }

    // 1. Measure load + template extraction
    let t_read = Instant::now();
    let bytes = std::fs::read(&src).expect("read src");
    let h5 = Hdf5File::from_vec(bytes).expect("parse h5");
    let open_ms = t_read.elapsed().as_secs_f64() * 1000.0;

    let t_full_tpl = Instant::now();
    let full_tpl =
        Arc::new(read_open_image_passthrough(&h5, RUN_PRODUCT_GROUPS).expect("full passthrough"));
    let full_tpl_ms = t_full_tpl.elapsed().as_secs_f64() * 1000.0;

    let t_min_tpl = Instant::now();
    let min_tpl =
        Arc::new(read_open_minimal_geometry(&h5, RUN_PRODUCT_GROUPS).expect("minimal geom"));
    let min_tpl_ms = t_min_tpl.elapsed().as_secs_f64() * 1000.0;

    let shared_geom_str = src.to_string_lossy().into_owned();
    let t_ext_tpl = Instant::now();
    let ext_tpl = Arc::new(
        read_open_external_geometry_shell(&h5, RUN_PRODUCT_GROUPS, &shared_geom_str)
            .expect("ext geom"),
    );
    let ext_tpl_ms = t_ext_tpl.elapsed().as_secs_f64() * 1000.0;

    let res = load_real_results(&h5);
    let base_series_names: Vec<&str> = res.series.iter().map(|(n, _, _)| n.as_str()).collect();

    // 2. Single-storm modes
    // (a) full (baseline)
    let mut img_full = full_tpl.as_ref().clone();
    attach_results(&mut img_full, &res, false);
    let full_out = out_dir.join(format!("{label}_full.hdf"));
    let (full_ms, full_bytes) = time_write(&img_full, &full_out);
    drop(img_full);

    // (b) fim-slim-full-geom (deflate 4)
    let mut img_slim_fg = full_tpl.as_ref().clone();
    attach_results(&mut img_slim_fg, &res, false);
    let stats_fg = apply_fim_slim(&mut img_slim_fg, &FimSlimPolicy::default());
    let fg_out = out_dir.join(format!("{label}_fim_slim_full_geom.hdf"));
    let (fg_ms, fg_bytes) = time_write(&img_slim_fg, &fg_out);
    drop(img_slim_fg);

    // (c) fim-slim (minimal embedded geometry, deflate 4)
    let mut img_slim4 = min_tpl.as_ref().clone();
    attach_results(&mut img_slim4, &res, false);
    let stats_slim4 = apply_fim_slim(&mut img_slim4, &FimSlimPolicy::default());
    let slim4_out = out_dir.join(format!("{label}_fim_slim_d4.hdf"));
    let (slim4_ms, slim4_bytes) = time_write(&img_slim4, &slim4_out);
    drop(img_slim4);

    // (d) fim-slim (minimal embedded geometry, deflate 1)
    let mut img_slim1 = min_tpl.as_ref().clone();
    attach_results(&mut img_slim1, &res, false);
    let policy_d1 = FimSlimPolicy {
        deflate_level: 1,
        ..Default::default()
    };
    let _ = apply_fim_slim(&mut img_slim1, &policy_d1);
    let slim1_out = out_dir.join(format!("{label}_fim_slim_d1.hdf"));
    let (slim1_ms, slim1_bytes) = time_write(&img_slim1, &slim1_out);
    drop(img_slim1);

    // (e) fim-slim + external-link (deflate 4 & deflate 1)
    let mut img_ext4 = ext_tpl.as_ref().clone();
    attach_results(&mut img_ext4, &res, false);
    let _ = apply_fim_slim(&mut img_ext4, &FimSlimPolicy::default());
    let ext4_out = out_dir.join(format!("{label}_fim_slim_ext_d4.hdf"));
    let (ext4_ms, ext4_bytes) = time_write(&img_ext4, &ext4_out);
    drop(img_ext4);

    let mut img_ext1 = ext_tpl.as_ref().clone();
    attach_results(&mut img_ext1, &res, false);
    let _ = apply_fim_slim(&mut img_ext1, &policy_d1);
    let ext1_out = out_dir.join(format!("{label}_fim_slim_ext_d1.hdf"));
    let (ext1_ms, ext1_bytes) = time_write(&img_ext1, &ext1_out);
    drop(img_ext1);

    // (f) envelope-only (deflate 1 + shuffle, and uncompressed)
    let mut img_env1 = File::default();
    attach_results(&mut img_env1, &res, true);
    optimize_envelope_storage(&mut img_env1, 1);
    let env1_out = out_dir.join(format!("{label}_envelope_d1.hdf"));
    let (env1_ms, env1_bytes) = time_write(&img_env1, &env1_out);
    drop(img_env1);

    let mut img_env0 = File::default();
    attach_results(&mut img_env0, &res, true);
    optimize_envelope_storage(&mut img_env0, 0);
    let env0_out = out_dir.join(format!("{label}_envelope_raw.hdf"));
    let (env0_ms, env0_bytes) = time_write(&img_env0, &env0_out);
    drop(img_env0);

    // 3. 16-storm CampaignPack (embedded minimal geometry once, AND external-link!)
    let n_storms = 16usize;
    let phys_cells = res.min_elev.len().min(res.max_wse.len());
    let build_pack = |geom: PackGeometry, lvl: u32| -> CampaignPack {
        let mut pack = CampaignPack::new("campaign-iobench")
            .with_deflate_level(lvl)
            .with_geometry(geom);
        for s in 0..n_storms {
            let offset = s as f32 * 0.05;
            let max_wse: Vec<f32> = res.max_wse[..phys_cells]
                .iter()
                .map(|&z| z + offset)
                .collect();
            let max_days: Vec<f32> = res.max_days[..phys_cells].to_vec();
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

    let pack_emb = build_pack(PackGeometry::Embedded(min_tpl.as_ref().clone()), 1);
    let pack_emb_out = out_dir.join(format!("{label}_campaign16_emb_d1.h5"));
    let _ = std::fs::remove_file(&pack_emb_out);
    let t0 = Instant::now();
    let pack_emb_stats = pack_emb.write_to(&pack_emb_out).unwrap();
    let pack_emb_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let pack_ext = build_pack(PackGeometry::ExternalLink(shared_geom_str.clone()), 1);
    let pack_ext_out = out_dir.join(format!("{label}_campaign16_ext_d1.h5"));
    let _ = std::fs::remove_file(&pack_ext_out);
    let t0 = Instant::now();
    let pack_ext_stats = pack_ext.write_to(&pack_ext_out).unwrap();
    let pack_ext_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 4. 16-storm concurrent double-buffered async writer sweep (fim-slim-ext d1 & fim-slim d1)
    let sweep_async = |tpl: &Arc<File>, tag: &str, lvl: u32| -> (f64, u64) {
        let policy = FimSlimPolicy {
            deflate_level: lvl,
            ..Default::default()
        };
        let t0 = Instant::now();
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, File)>(4);
        let rx = Arc::new(std::sync::Mutex::new(rx));
        let out_base = out_dir.clone();
        let tag_s = tag.to_owned();
        let label_s = label.to_owned();
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let rx = rx.clone();
                let out_base = out_base.clone();
                let tag_s = tag_s.clone();
                let label_s = label_s.clone();
                std::thread::spawn(move || {
                    let mut total_bytes = 0u64;
                    while let Ok((k, img)) = rx.lock().unwrap().recv() {
                        let p = out_base.join(format!("{label_s}_{tag_s}_s{k:02}.hdf"));
                        let _ = std::fs::remove_file(&p);
                        write_new(&img, &p).unwrap();
                        total_bytes += std::fs::metadata(&p).unwrap().len();
                        let _ = std::fs::remove_file(&p);
                    }
                    total_bytes
                })
            })
            .collect();
        drop(rx);
        for k in 0..n_storms {
            let mut img = tpl.as_ref().clone();
            attach_results(&mut img, &res, false);
            let _ = apply_fim_slim(&mut img, &policy);
            tx.send((k, img)).unwrap();
        }
        drop(tx);
        let bytes: u64 = workers.into_iter().map(|h| h.join().unwrap()).sum();
        (t0.elapsed().as_secs_f64() * 1000.0, bytes)
    };
    let (async_ext1_ms, async_ext1_bytes) = sweep_async(&ext_tpl, "async_ext1", 1);
    let (async_slim1_ms, async_slim1_bytes) = sweep_async(&min_tpl, "async_slim1", 1);

    // Keep key files for compatibility verification if requested
    if let Some(k) = &keep {
        for p in [
            &slim4_out,
            &ext4_out,
            &fg_out,
            &env1_out,
            &pack_emb_out,
            &pack_ext_out,
        ] {
            let dst = k.join(p.file_name().unwrap());
            let _ = std::fs::copy(p, dst);
        }
    }
    for p in [
        &full_out,
        &fg_out,
        &slim4_out,
        &slim1_out,
        &ext4_out,
        &ext1_out,
        &env1_out,
        &env0_out,
        &pack_emb_out,
        &pack_ext_out,
    ] {
        let _ = std::fs::remove_file(p);
    }

    println!(
        "{{\"model\":{:?},\"mesh\":{:?},\"nt\":{},\"cells\":{},\"faces\":{},\"input_series\":{:?},\
\"load_open_ms\":{:.2},\"full_tpl_ms\":{:.2},\"min_tpl_ms\":{:.2},\"ext_tpl_ms\":{:.2},\
\"full_ms\":{:.2},\"full_bytes\":{},\
\"fim_slim_full_geom_ms\":{:.2},\"fim_slim_full_geom_bytes\":{},\
\"fim_slim_d4_ms\":{:.2},\"fim_slim_d4_bytes\":{},\
\"fim_slim_d1_ms\":{:.2},\"fim_slim_d1_bytes\":{},\
\"fim_slim_ext_d4_ms\":{:.2},\"fim_slim_ext_d4_bytes\":{},\
\"fim_slim_ext_d1_ms\":{:.2},\"fim_slim_ext_d1_bytes\":{},\
\"envelope_d1_ms\":{:.2},\"envelope_d1_bytes\":{},\
\"envelope_raw_ms\":{:.2},\"envelope_raw_bytes\":{},\
\"pack16_emb_d1_ms\":{:.2},\"pack16_emb_d1_bytes\":{},\
\"pack16_ext_d1_ms\":{:.2},\"pack16_ext_d1_bytes\":{},\
\"async16_slim1_ms\":{:.2},\"async16_slim1_bytes\":{},\
\"async16_ext1_ms\":{:.2},\"async16_ext1_bytes\":{},\
\"kept_series\":{:?},\"dropped_series\":{:?},\"fallback_meshes\":{:?}}}",
        label,
        res.mesh_name,
        res.nt,
        res.n_cells,
        res.n_faces,
        base_series_names,
        open_ms,
        full_tpl_ms,
        min_tpl_ms,
        ext_tpl_ms,
        full_ms,
        full_bytes,
        fg_ms,
        fg_bytes,
        slim4_ms,
        slim4_bytes,
        slim1_ms,
        slim1_bytes,
        ext4_ms,
        ext4_bytes,
        ext1_ms,
        ext1_bytes,
        env1_ms,
        env1_bytes,
        env0_ms,
        env0_bytes,
        pack_emb_ms,
        pack_emb_stats.output_bytes,
        pack_ext_ms,
        pack_ext_stats.output_bytes,
        async_slim1_ms,
        async_slim1_bytes,
        async_ext1_ms,
        async_ext1_bytes,
        stats_slim4.kept_series,
        stats_slim4.dropped_series,
        stats_fg.face_velocity_fallback_meshes,
    );
}
