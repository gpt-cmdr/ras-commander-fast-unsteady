//! Run the production CLI against a synthetic US Customary channel. Slim stages have no
//! mesh-size threshold, so the same recorder and writer run here as on a large mesh.
#![cfg(feature = "faer")]
#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{INFORMATION, PARAMETERS, Scratch, plan, set, text, wave, write_plan};
use fast_unsteady_h5::build::{F32, I32, attr_str, attr_str_array};
use fast_unsteady_h5::image::{read_image, read_image_passthrough};
use fast_unsteady_h5::slim::{
    FIM_SLIM_SERIES_ROOT, FIM_SLIM_SUMMARY_ROOT, FimSlimPolicy, apply_fim_slim_with_beds,
};
use fast_unsteady_h5::{Dataset, File, H5Type};
use serde_json::Value;
use std::{collections::BTreeMap, path::Path};

fn solve(input: &Path, out: &Path, profile: &str, options: &[&str]) -> Value {
    let result = common::cli()
        .args([
            "solve",
            text(input),
            "--solver",
            "faer",
            "--threads",
            "1",
            "--out",
            text(out),
            "--output-profile",
            profile,
            "--progress",
        ])
        .args(options)
        .env_remove("FAST_UNSTEADY_STAGE_DIR")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        matches!(result.status.code(), Some(0 | 4)),
        "{}\n{stderr}",
        String::from_utf8_lossy(&result.stdout)
    );
    assert!(stderr.contains("fast-unsteady-progress/v1"), "{stderr}");
    serde_json::from_slice(&result.stdout).unwrap()
}

fn dataset<'a>(file: &'a File, name: &str) -> &'a Dataset {
    file.datasets
        .iter()
        .find(|d| d.name == name)
        .unwrap_or_else(|| panic!("missing {name}"))
}

fn values(d: &Dataset) -> impl Iterator<Item = f32> + '_ {
    d.data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
}

fn plan_objects(path: &Path) -> File {
    let mut image = read_image_passthrough(path, &["Results"]).unwrap();
    let plan = |name: &str| {
        ["Geometry", "Event Conditions"]
            .iter()
            .any(|root| name == *root || name.starts_with(&format!("{root}/")))
    };
    image.datasets.retain(|d| plan(&d.name));
    image.group_attrs.retain(|(p, _)| plan(p));
    image
}

fn check_plan(input: &File, dest: &Path) {
    let result = plan_objects(dest);
    assert!(result.external_links.is_empty());
    assert_eq!(format!("{:?}", input.attrs), format!("{:?}", result.attrs));
    assert_eq!(
        format!("{:?}", input.group_attrs),
        format!("{:?}", result.group_attrs)
    );
    assert_eq!(input.datasets.len(), result.datasets.len());
    for d in &input.datasets {
        let out = dataset(&result, &d.name);
        assert_eq!(out.storage, d.storage);
        assert_eq!(out.data, d.data);
        assert_eq!(out.raw_chunks, d.raw_chunks);
        assert_eq!(format!("{:?}", out.attrs), format!("{:?}", d.attrs));
    }
}

fn channel_plan() -> File {
    let mut file = plan(&wave(500.0));
    file.attrs.push(attr_str(
        "Projection",
        r#"PROJCS["Synthetic",UNIT["US survey foot",0.304800609601219]]"#,
    ));
    set(
        &mut file,
        INFORMATION,
        attr_str("Base Output Interval", "5MIN"),
    );
    file
}

#[test]
fn full_geometry_matches_in_memory_slim_and_canonical_full() {
    let scratch = Scratch::new("slim-stream");
    let mut file = channel_plan();
    let names = [
        "Face Flow",
        "Face Water Surface",
        "Cell Velocity",
        "Face Eddy Viscosity",
    ];
    set(
        &mut file,
        PARAMETERS,
        attr_str_array(
            "HDF Additional Output Variables",
            32,
            &[names.len() as u64],
            &names,
        ),
    );
    let input = write_plan(&scratch.path("input"), &file);
    let original = plan_objects(&input);
    let full = scratch.path("full.hdf");
    solve(&input, &full, "full", &[]);
    let native = read_image(&full).unwrap();
    let bed: Vec<_> = values(dataset(
        &native,
        "Geometry/2D Flow Areas/Mesh/Cells Minimum Elevation",
    ))
    .collect();
    let beds = BTreeMap::from([("Mesh".into(), bed.clone())]);
    let series = format!("{FIM_SLIM_SERIES_ROOT}/Mesh/");
    let summary = format!("{FIM_SLIM_SUMMARY_ROOT}/Mesh/");
    let wse = format!("{series}Water Surface");
    assert!(dataset(&native, &wse).shape.as_ref().unwrap()[0] > 16);
    let stage = scratch.path("stage");
    for quantized in [false, true] {
        let dest = scratch.path(if quantized {
            "quantized.hdf"
        } else {
            "stream.hdf"
        });
        let mut options = vec!["--stage-dir", text(&stage)];
        let mut policy = FimSlimPolicy::default();
        if quantized {
            policy.quantize_ft = Some(0.0001);
            options.extend(["--slim-quantize", "0.0001"]);
            for leaf in [
                "Cell Velocity - Velocity X",
                "Face Water Surface",
                "Face Eddy Viscosity",
            ] {
                options.extend(["--extra-series", leaf]);
                policy.extra_series.push(leaf.into());
            }
        }
        let receipt = solve(&input, &dest, "fim-slim-full-geom", &options);
        let report = &receipt["fim_slim"];
        assert_eq!(report["geometry_mode"], "full-passthrough");
        assert_eq!(report["streaming"], true);
        assert_eq!(report["time_chunk_steps"], 16);
        assert_eq!(report["space_chunk_size"], 16384);
        assert_eq!(report["deflate_level"], 4);
        assert_eq!(stage.read_dir().unwrap().count(), 0);
        check_plan(&original, &dest);
        let got = read_image(&dest).unwrap();
        assert!(
            !got.datasets
                .iter()
                .any(|d| d.name == format!("{series}Face Velocity"))
        );
        assert!(
            report["dropped_series"]
                .as_array()
                .unwrap()
                .iter()
                .any(|n| n == &format!("{series}Face Velocity"))
        );
        assert_eq!(
            report["face_velocity_fallback_meshes"],
            serde_json::json!([])
        );
        // The reader preserves encoded type messages. Restore the original builder's numeric
        // types for the independent in-memory policy pass on the full run.
        let mut expected = native.clone();
        expected
            .datasets
            .retain(|d| d.name.starts_with(&series) || d.name.starts_with(&summary));
        for d in &mut expected.datasets {
            if let H5Type::Encoded { message, width: 4 } = &d.dtype {
                d.dtype = match message[0] & 15 {
                    1 => F32,
                    0 => I32,
                    _ => continue,
                };
            }
        }
        let stats = apply_fim_slim_with_beds(&mut expected, &policy, Some(&beds));
        assert_eq!(
            report["canonicalized_dry_values"],
            stats.canonicalized_dry_values
        );
        assert_eq!(report["quantized_values"], stats.quantized_values);
        assert_eq!(
            report["quantize_max_abs_err"],
            serde_json::json!(stats.quantize_max_abs_err)
        );
        assert_eq!(report["rechunked_datasets"], stats.rechunked_datasets);
        assert_eq!(report["rechunked_summaries"], stats.rechunked_summaries);
        assert_eq!(
            receipt["hdf_staging"]["streamed_series"],
            stats.kept_series.len()
        );
        assert_eq!(
            report["kept_series"].as_array().unwrap().len(),
            stats.kept_series.len()
        );
        assert_eq!(
            report["dropped_series"].as_array().unwrap().len(),
            stats.dropped_series.len()
        );
        for d in &expected.datasets {
            let actual = dataset(&got, &d.name);
            assert_eq!(actual.shape, d.shape);
            assert_eq!(actual.storage, d.storage);
            assert!(actual.data == d.data, "decoded bits differ in {}", d.name);
            assert_eq!(format!("{:?}", actual.attrs), format!("{:?}", d.attrs));
        }
        if !quantized {
            let mut wet = 0;
            let mut dry = 0;
            for (i, (v, s)) in values(dataset(&native, &wse))
                .zip(values(dataset(&got, &wse)))
                .enumerate()
            {
                let z = bed[i % bed.len()];
                let expected = if v <= z {
                    dry += 1;
                    z
                } else {
                    wet += 1;
                    v
                };
                assert_eq!(s.to_bits(), expected.to_bits());
            }
            assert!(wet > 0 && dry > 0);
            let flow = format!("{series}Face Flow");
            assert_eq!(dataset(&got, &flow).data, dataset(&native, &flow).data);
        }
    }
}

#[test]
fn truncation_in_place_and_velocity_fallback() {
    let scratch = Scratch::new("slim-truncated");
    let input = write_plan(&scratch.path("input"), &channel_plan());
    let original = plan_objects(&input);
    let report = solve(
        &input,
        &input,
        "fim-slim-full-geom",
        &[
            "--in-place",
            "--stop-after-hours",
            "1",
            "--slim-deflate-level",
            "0",
        ],
    );
    assert_eq!(report["fim_slim"]["streaming"], true);
    assert_eq!(
        report["fim_slim"]["face_velocity_fallback_meshes"],
        serde_json::json!(["Mesh"])
    );
    check_plan(&original, &input);
    let image = read_image(&input).unwrap();
    let velocity = dataset(
        &image,
        &format!("{FIM_SLIM_SERIES_ROOT}/Mesh/Face Velocity"),
    );
    assert_eq!(velocity.shape.as_ref().unwrap()[0], 13);
    assert!(!velocity.storage.shuffle);
    assert_eq!(velocity.storage.deflate, None);
}

#[test]
fn warmup_and_main_rows_share_a_tile_in_minimal_output() {
    let scratch = Scratch::new("slim-warmup");
    let mut file = channel_plan();
    set(
        &mut file,
        PARAMETERS,
        fast_unsteady_h5::build::attr_i32("1D-2D Number of Warmup Steps", 3),
    );
    set(&mut file, PARAMETERS, attr_str("HDF Write Warmup", "True"));
    set(
        &mut file,
        PARAMETERS,
        channel::text_attr("HDF Additional Output Variables", "Face Flow"),
    );
    let input = write_plan(&scratch.path("input"), &file);
    let native = scratch.path("full.hdf");
    let slim = scratch.path("slim.hdf");
    solve(&input, &native, "full", &[]);
    let report = solve(&input, &slim, "fim-slim", &[]);
    assert_eq!(report["fim_slim"]["streaming"], true);
    let full = read_image(&native).unwrap();
    let got = read_image(&slim).unwrap();
    let name = format!("{FIM_SLIM_SERIES_ROOT}/Mesh/Face Flow");
    assert_eq!(dataset(&got, &name).shape.as_ref().unwrap()[0], 28);
    assert_eq!(dataset(&got, &name).data, dataset(&full, &name).data);
}
