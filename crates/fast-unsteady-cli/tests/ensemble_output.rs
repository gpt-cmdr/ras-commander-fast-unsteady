//! End-to-end checks of the ensemble stdout and HDF publication contracts.
#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{Scratch, plan, text, wave, write_plan};
use fast_unsteady_bundle::hdf::H5;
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
