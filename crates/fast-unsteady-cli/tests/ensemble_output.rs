//! End-to-end checks of the ensemble stdout and HDF publication contracts.
#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{Scratch, courant, plan, text, wave, write_plan};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{attr_i32, compound_strings_dataset};
use fast_unsteady_h5::campaign::read_storm_marks;
use serde_json::{Value, json};

fn run(args: &[&str], expected: i32) -> Vec<Value> {
    let done = common::cli()
        .arg("solve-ensemble")
        .args(args)
        .args(["--solver", "faer"])
        .env_remove("FAST_UNSTEADY_STAGE_DIR")
        .output()
        .unwrap();
    assert_eq!(
        done.status.code(),
        Some(expected),
        "{args:?}: {}",
        String::from_utf8_lossy(&done.stderr)
    );
    serde_json::Deserializer::from_slice(&done.stdout)
        .into_iter()
        .map(Result::unwrap)
        .collect()
}

#[test]
fn bundle_clients_receive_computed_receipts_by_output_path() {
    let scratch = Scratch::new("bundle-contract");
    let a = write_plan(&scratch.path("a"), &plan(&wave(500.0)));
    let b = write_plan(&scratch.path("b"), &plan(&wave(400.0)));
    let bundles = format!("{},{}", text(&a), text(&b));
    for profile in ["full", "envelope-only"] {
        let out = scratch.path(profile);
        let docs = run(
            &[
                "--bundles",
                &bundles,
                "--out-dir",
                text(&out),
                "--output-profile",
                profile,
            ],
            0,
        );
        assert_eq!(docs.len(), 3);
        for (k, doc) in docs[..2].iter().enumerate() {
            assert_eq!(doc["schema"], "fast-unsteady-solve/v1");
            assert_eq!(doc["solution"], "computed");
            assert_eq!(doc["verdict"], "written");
            let hdf = out.join(format!("storm-{k}.hdf"));
            assert_eq!(doc["output"], text(&hdf));
            assert_eq!(doc["output_bytes"], hdf.metadata().unwrap().len());
        }
        let summary = &docs.last().unwrap()["solve_ensemble"];
        assert_eq!(summary["all_ok"], true);
        assert_eq!(summary["cluster_storms"], false);
        assert_eq!(summary["storm_clusters"], json!([[0, 1]]));
    }
}

#[test]
fn staging_reports_actual_bytes_then_confirms_publication() {
    let scratch = Scratch::new("staging-contract");
    let p = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let dir = scratch.path("out");
    let stage = scratch.path("stage");
    let docs = run(
        &[
            text(&p),
            "--rain-scales",
            "1,2",
            "--out-dir",
            text(&dir),
            "--stage-dir",
            text(&stage),
            "--events",
            "ndjson",
        ],
        0,
    );
    assert_eq!(docs.len(), 5);
    let summary = &docs.last().unwrap()["solve_ensemble"];
    assert_eq!(summary["stage_flush"]["files_flushed"], 2);
    for k in 0..2 {
        let byte_count = dir.join(format!("storm-{k}.hdf")).metadata().unwrap().len();
        let events: Vec<_> = docs.iter().filter(|v| v["storm"] == k).collect();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["verdict"], "staged");
        assert_eq!(events[1]["verdict"], "written");
        for event in events {
            assert_eq!(event["output_bytes"], byte_count);
        }
        assert_eq!(summary["per_storm"][k]["verdict"], "written");
        assert_eq!(summary["per_storm"][k]["output_bytes"], byte_count);
    }
    assert_eq!(stage.read_dir().unwrap().count(), 0);
}

#[test]
fn packs_use_identical_peak_rows_across_profiles_and_keep_successes() {
    let scratch = Scratch::new("pack-contract");
    let a = write_plan(&scratch.path("a"), &plan(&wave(500.0)));
    let b = write_plan(&scratch.path("b"), &plan(&wave(400.0)));
    let bundles = format!(
        "{},{},{}",
        text(&a),
        text(&scratch.path("missing")),
        text(&b)
    );
    let mut baseline = None;
    for profile in ["envelope-only", "full", "fim-slim"] {
        let dir = scratch.path(profile);
        let pack = dir.join("campaign.h5");
        let docs = run(
            &[
                "--bundles",
                &bundles,
                "--out-dir",
                text(&dir),
                "--cpu-workers",
                "2",
                "--cpu-pin",
                "none",
                "--output-profile",
                profile,
                "--campaign-pack",
                text(&pack),
            ],
            1,
        );
        let summary = &docs.last().unwrap()["solve_ensemble"];
        assert_eq!(summary["all_ok"], false);
        assert_eq!(summary["campaign_pack"]["failed_storms"], json!([1]));
        assert_eq!(summary["campaign_pack"]["storm_indices"], json!([0, 2]));
        assert_eq!(summary["campaign_pack"]["storms"], 2);
        for k in [0, 2] {
            assert_eq!(summary["per_storm"][k]["ok"], true);
            assert_eq!(
                dir.join(format!("storm-{k}.hdf")).exists(),
                profile != "envelope-only"
            );
        }
        let file = H5::open(&pack).unwrap();
        assert_eq!(
            file.i32_array("Campaign/Storms/Storm Index").unwrap().1,
            [0, 2]
        );
        let values = [
            "Maximum Water Surface",
            "Maximum Water Surface Time",
            "Maximum Depth",
            "Maximum Incident Face Speed",
        ]
        .map(|name| {
            file.f32_array(&format!("Campaign/2D Flow Areas/Mesh/{name}"))
                .unwrap()
        });
        assert_eq!(baseline.get_or_insert_with(|| values.clone()), &values);
    }
}

/// A pack is told from a default one by its own contents: each row has the marks of the storm's
/// result file, and a default run says that it has no correction.
#[test]
fn a_pack_names_the_corrections_and_unqualified_features_of_its_storms() {
    let scratch = Scratch::new("pack-marks");
    let mut file = plan(&wave(500.0));
    courant(&mut file);
    let a = write_plan(&scratch.path("a"), &file);
    let bundles = format!("{0},{0}", text(&a));
    let flag = "--correct-face-courant-record";
    let nd1 = "ND-1 face Courant record keeps the maximum";
    for (name, profile, flags, expected) in [
        ("default", "envelope-only", &[][..], vec![]),
        ("corrected", "envelope-only", &[flag][..], vec![nd1]),
        ("corrected-files", "full", &[flag][..], vec![nd1]),
    ] {
        let dir = scratch.path(name);
        let pack = dir.join("campaign.h5");
        let common = [
            "--bundles",
            &bundles,
            "--out-dir",
            text(&dir),
            "--output-profile",
            profile,
            "--campaign-pack",
            text(&pack),
        ];
        let docs = run(&[&common[..], flags].concat(), 0);
        let summary = &docs.last().unwrap()["solve_ensemble"];
        let marks = read_storm_marks(&pack).unwrap();
        assert_eq!(marks.len(), 2, "{name}");
        for (k, storm) in marks.iter().enumerate() {
            assert_eq!(storm.storm_index, k as i32);
            let corrections = storm.corrections.as_ref().unwrap();
            assert_eq!(corrections, &expected, "{name}");
            let features = storm.unqualified_features.as_ref().unwrap();
            let reported = &summary["per_storm"][k]["unqualified_features_used"];
            assert_eq!(&json!(features), reported, "{name}");
            if profile == "full" {
                let result = H5::open(&dir.join(format!("storm-{k}.hdf"))).unwrap();
                let mark = &result.attrs("Results/Unsteady").unwrap()["Fast Unsteady Corrections"];
                assert_eq!(mark.as_text(), Some(corrections.join("; ").as_str()));
            }
        }
    }
}

/// ND-5 (`--correct-bc-node-index`) is added after the 2D solve and must be captured in the
/// campaign pack's `Corrections` dataset alongside `per_storm` provenance and result attributes.
#[test]
fn a_pack_captures_nd5_correction_after_solve() {
    let scratch = Scratch::new("pack-marks-nd5");
    let mut file = plan(&wave(500.0));
    file.datasets.push(compound_strings_dataset(
        "Geometry/GeomPreprocess/Node Info/Node Attributes",
        &[("Type", 16), ("Name", 16)],
        &[vec!["2D Area".to_owned(), "Mesh".to_owned()]],
    ));
    for (line, number) in [("In", 1), ("Out", 7)] {
        let path = format!("BCLine: {line}");
        let found = file.datasets.iter_mut().find(|d| d.name.ends_with(&path));
        found.unwrap().attrs.push(attr_i32("Node Index", number));
    }
    let a = write_plan(&scratch.path("misnumbered-a"), &file);
    let b = write_plan(&scratch.path("misnumbered-b"), &file);
    let bundles = format!("{},{}", text(&a), text(&b));
    let flag = "--correct-bc-node-index";
    let nd5 = "ND-5 boundary-condition lines applied whatever their Node Index";
    for (name, profile, flags, expected) in [
        ("default", "envelope-only", &[][..], vec![]),
        ("nd5-pack-only", "envelope-only", &[flag][..], vec![nd5]),
        ("nd5-full", "full", &[flag][..], vec![nd5]),
    ] {
        let dir = scratch.path(name);
        let pack = dir.join("campaign.h5");
        let common = [
            "--bundles",
            &bundles,
            "--out-dir",
            text(&dir),
            "--output-profile",
            profile,
            "--campaign-pack",
            text(&pack),
        ];
        let docs = run(&[&common[..], flags].concat(), 0);
        let summary = &docs.last().unwrap()["solve_ensemble"];
        let marks = read_storm_marks(&pack).unwrap();
        assert_eq!(marks.len(), 2, "{name}");
        for (k, storm) in marks.iter().enumerate() {
            assert_eq!(storm.storm_index, k as i32);
            let corrections = storm.corrections.as_ref().unwrap();
            assert_eq!(corrections, &expected, "{name}");
            let reported_corrections = &summary["per_storm"][k]["corrections"];
            assert_eq!(&json!(corrections), reported_corrections, "{name}");
            let features = storm.unqualified_features.as_ref().unwrap();
            let reported_features = &summary["per_storm"][k]["unqualified_features_used"];
            assert_eq!(&json!(features), reported_features, "{name}");
            if profile == "full" {
                let result = H5::open(&dir.join(format!("storm-{k}.hdf"))).unwrap();
                let mark = &result.attrs("Results/Unsteady").unwrap()["Fast Unsteady Corrections"];
                assert_eq!(mark.as_text(), Some(corrections.join("; ").as_str()));
            }
        }
    }
}
