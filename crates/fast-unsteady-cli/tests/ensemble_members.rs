//! Compare effective hydrographs with independent synthetic plan files.
#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{
    PARAMETERS, ROWS, Scratch, internal_line, plan, set, text, text_attr, wave, write_plan,
};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::File;
use fast_unsteady_h5::build::{attr_str, f32_dataset};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn channel(flow: &[f32], stage: Option<(f32, bool)>) -> File {
    let mut file = plan(flow);
    set(
        &mut file,
        PARAMETERS,
        text_attr("HDF Additional Output Variables", "Face Flow"),
    );
    if let Some((level, initial)) = stage {
        let line = file
            .datasets
            .iter_mut()
            .find(|d| d.name.ends_with("BCLine: Out"))
            .unwrap();
        let mut attrs = std::mem::take(&mut line.attrs);
        attrs.extend([
            attr_str("Data Type", "INST-VAL"),
            attr_str("Interval", "Days"),
            attr_str("Start Date", "31Dec2019 2400"),
            attr_str("End Date", "01Jan2020 0200"),
            attr_str("Use Initial Stage", if initial { "True" } else { "False" }),
        ]);
        *line = f32_dataset(
            &line.name.replace("Normal Depths", "Stage Hydrographs"),
            &[2, 2],
            &[0.0, level, 2.0 / 24.0, level],
            attrs,
        );
    }
    file
}

fn run(args: &[&str]) -> Vec<Value> {
    let result = common::cli()
        .args(args)
        .args(["--solver", "faer", "--threads", "1"])
        .env_remove("FAST_UNSTEADY_STAGE_DIR")
        .output()
        .unwrap();
    assert!(
        matches!(result.status.code(), Some(0 | 4)),
        "{args:?}\n{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::Deserializer::from_slice(&result.stdout)
        .into_iter()
        .map(Result::unwrap)
        .collect()
}

fn compare(dir: &Path, k: usize, expected: &File, member: &Value) {
    let plan = write_plan(&dir.join(format!("plan-{k}")), expected);
    let out = dir.join(format!("direct-{k}.hdf"));
    run(&["solve", text(&plan), "--out", text(&out)]);
    let a = H5::open(&out).unwrap();
    let b = H5::open(&dir.join(format!("storm-{k}.hdf"))).unwrap();
    let attrs = b.attrs("Results/Unsteady").unwrap();
    let record: Value =
        serde_json::from_str(attrs["Fast Unsteady Provenance"].as_text().unwrap()).unwrap();
    assert_eq!(&record["member"], member);
    for field in [
        "Water Surface",
        "Face Flow",
        "Face Velocity",
        "Boundary Conditions/In - Flow per Face",
        "Boundary Conditions/Out - Flow per Face",
        "Boundary Conditions/Out - Stage per Face",
    ] {
        let path = format!(
            "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Mesh/{field}"
        );
        let bits = |h: &H5| {
            let (shape, v) = h.f32_array(&path).unwrap();
            assert!(!v.is_empty());
            (shape, v.into_iter().map(f32::to_bits).collect::<Vec<_>>())
        };
        assert_eq!(bits(&a), bits(&b), "storm {k}, {field}");
    }
}

fn ensemble(scratch: &Scratch, base: &File, members: Value, mode: &str) -> (PathBuf, Vec<Value>) {
    let p = write_plan(&scratch.path("plan"), base);
    let m = scratch.path("members.json");
    std::fs::write(&m, json!({"members": members}).to_string()).unwrap();
    let dir = scratch.path("results");
    let docs = run(&[
        "solve-ensemble",
        text(&p),
        "--manifest",
        text(&m),
        "--out-dir",
        text(&dir),
        "--ensemble-mode",
        mode,
    ]);
    let summary = &docs.last().unwrap()["solve_ensemble"];
    assert_eq!(summary["host_shared"]["plans_opened"], 1);
    assert_eq!(summary["all_ok"], true);
    for (k, m) in members.as_array().unwrap().iter().enumerate() {
        let recorded = &docs[k]["provenance"]["member"];
        assert_eq!(recorded["id"], m["id"]);
        assert_eq!(summary["per_storm"][k]["member"], *recorded);
    }
    (dir, docs)
}

#[test]
fn mixed_normal_depth_and_stage_members_match_individual_plans() {
    let scratch = Scratch::new("boundary-members");
    let base = channel(&wave(400.0), None);
    let (dir, docs) = ensemble(
        &scratch,
        &base,
        json!([
            {"id":"normal","flows":{"In":130.7}},
            {"id":"backwater","flows":{"In":217.9},"stages":{"Out":100.3}},
            {"id":"stage_only","stages":{"Out":99.5}}
        ]),
        "concurrent",
    );
    for (k, expected) in [
        channel(&[130.7; ROWS], None),
        channel(&[217.9; ROWS], Some((100.3, true))),
        channel(&wave(400.0), Some((99.5, true))),
    ]
    .iter()
    .enumerate()
    {
        compare(&dir, k, expected, &docs[k]["provenance"]["member"]);
    }
}

#[test]
fn two_inlets_can_change_their_split_at_the_same_total_flow() {
    use fast_unsteady_h5::build::compound_strings_dataset;

    // Faces 0 and 1 span the upstream end of this two-cell-wide mesh.
    let split = |first: f32, second: f32| {
        let mut file = channel(&[first; ROWS], None);
        set(
            &mut file,
            PARAMETERS,
            channel::f32_attr("2D Initial Conditions Ramp Up Time (hrs)", &[0.05]),
        );
        let lines = "Geometry/Boundary Condition Lines/Attributes";
        file.datasets.retain(|d| d.name != lines);
        file.datasets.push(compound_strings_dataset(
            lines,
            &[("Name", 32), ("SA-2D", 16), ("Type", 8)],
            &["In", "Other", "Out"].map(|name| vec![name.into(), "Mesh".into(), "External".into()]),
        ));
        let inlet = file
            .datasets
            .iter_mut()
            .find(|d| d.name.ends_with("BCLine: In"))
            .unwrap();
        inlet
            .attrs
            .retain(|a| !matches!(a.name.as_str(), "Face Indexes" | "Face Fraction"));
        inlet.attrs.push(channel::f32_attr("Face Fraction", &[1.0]));
        let mut other = inlet.attrs.clone();
        inlet.attrs.push(channel::i32_attr("Face Indexes", &[0]));
        other.retain(|a| a.name != "BC Line");
        other.extend([
            attr_str("BC Line", "Other"),
            channel::i32_attr("Face Indexes", &[1]),
        ]);
        let path = inlet.name.replace("BCLine: In", "BCLine: Other");
        file.datasets.push(f32_dataset(
            &path,
            &[2, 2],
            &[0.0, second, 2.0 / 24.0, second],
            other,
        ));
        file
    };
    let scratch = Scratch::new("split-inlets");
    let (dir, docs) = ensemble(
        &scratch,
        &split(150.0, 150.0),
        json!([
            {"id":"north","flows":{"In":250,"Other":50}},
            {"id":"south","flows":{"In":50,"Other":250}}
        ]),
        "concurrent",
    );
    for (k, expected) in [split(250.0, 50.0), split(50.0, 250.0)].iter().enumerate() {
        compare(&dir, k, expected, &docs[k]["provenance"]["member"]);
    }
}

#[test]
fn replacing_existing_stage_preserves_initial_stage_policy() {
    let scratch = Scratch::new("replace-stage");
    let base = channel(&wave(200.0), Some((98.0, false)));
    let (dir, docs) = ensemble(
        &scratch,
        &base,
        json!([
            {"id":"raised","stages":{"Out":100.5}}, {"id":"base"}
        ]),
        "sequential",
    );
    compare(
        &dir,
        0,
        &channel(&wave(200.0), Some((100.5, false))),
        &docs[0]["provenance"]["member"],
    );
    compare(&dir, 1, &base, &docs[1]["provenance"]["member"]);
}

#[test]
fn invalid_member_stops_the_whole_batch_before_writing() {
    let scratch = Scratch::new("invalid-boundary-members");
    let mut file = channel(&wave(200.0), None);
    internal_line(&mut file);
    let p = write_plan(&scratch.path("plan"), &file);
    let m = scratch.path("members.json");
    let dir = scratch.path("results");
    for (bad, reason) in [
        (json!({"id":"bad","flows":{"Missing":3}}), "valid names"),
        (json!({"id":"bad","flows":{"Out":3}}), "Flow Hydrograph"),
        (
            json!({"id":"bad","stages":{"In":3}}),
            "external Normal Depth",
        ),
        (
            json!({"id":"bad","stages":{"Mid":3}}),
            "external Normal Depth",
        ),
        (
            json!({"id":"bad","flows":{"In":1e60}}),
            "invalid hydrograph ordinate",
        ),
    ] {
        let input = json!({"members":[{"id":"ok","flows":{"In":2}}, bad]});
        std::fs::write(&m, input.to_string()).unwrap();
        let result = common::cli()
            .args([
                "solve-ensemble",
                text(&p),
                "--manifest",
                text(&m),
                "--out-dir",
                text(&dir),
                "--solver",
                "faer",
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{stderr}");
        assert!(
            stderr.contains(reason) && stderr.contains("bad"),
            "{stderr}"
        );
        assert!(!dir.exists());
    }
}
