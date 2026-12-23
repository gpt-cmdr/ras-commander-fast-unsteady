//! `capabilities` and `solve` give one verdict on the 1D theta range.
//!
//! The bundles are derived copies of retained compiled bundles whose `1D Theta` or
//! `1D Theta Warmup` (float32 attributes of `Plan Data/Plan Parameters`) is set inside or outside
//! 0.6 to 1, or whose `1D-2D Number of Warmup Steps` is set to 1 or 2 with the warm-up theta equal
//! to `1D Theta` or not (the multi-step warm-up refusal). For each bundle the test checks that
//!
//! - `capabilities` reports exactly the `plan.theta` and `plan.theta_warmup` features that
//!   `capability::theta_features` gives for the bundle's stored values (key, support, detail);
//! - `solve` agrees with `capabilities`: a supported plan solves and writes its output, a refused
//!   plan is refused with the same refusal keys and writes nothing.
//!
//! The bundles need retained data, so the test is ignored by default. List each derived
//! `.tmp.hdf` (with its `.b##` and `.x##` beside it) in `FAST_UNSTEADY_THETA_BUNDLES`, separated by
//! the platform path-list separator, and run with `--ignored`.

mod common;

use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::capability::{Support, theta_features};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Output;

fn fast_unsteady(args: &[&Path]) -> Output {
    common::cli()
        .args(args)
        .output()
        .expect("start fast-unsteady")
}

fn json(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "JSON on stdout ({e}): {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn keys(items: &[Value]) -> BTreeSet<String> {
    items
        .iter()
        .map(|r| r["key"].as_str().expect("a key").to_owned())
        .collect()
}

/// (key, refused, detail) of a feature list, restricted to the theta keys.
type ThetaRow = (String, bool, String);

/// Checks one bundle; returns whether it is supported and its theta rows.
fn check(bundle: &Path, index: usize) -> (bool, Vec<ThetaRow>) {
    let opened = Bundle::open(bundle, None).expect("open the bundle");
    let pp = &opened.summary.plan_parameters;
    let finite_volume = pp.get("1D Methodology").and_then(|v| v.as_text()) == Some("Finite Volume");
    let one_d_only = !opened
        .h5
        .members("Geometry")
        .expect("geometry members")
        .0
        .iter()
        .any(|g| g == "2D Flow Areas");
    let expected: Vec<ThetaRow> = theta_features(pp, finite_volume, one_d_only)
        .into_iter()
        .map(|f| {
            let refused = matches!(f.support, Support::Refused { .. });
            (f.key, refused, f.detail)
        })
        .collect();

    let capabilities = fast_unsteady(&[Path::new("capabilities"), bundle]);
    let report = json(&capabilities);
    let features = report["features"].as_array().expect("capability features");
    let reported: Vec<ThetaRow> = features
        .iter()
        .filter(|f| matches!(f["key"].as_str(), Some("plan.theta" | "plan.theta_warmup")))
        .map(|f| {
            (
                f["key"].as_str().expect("key").to_owned(),
                f["support"] == "refused",
                f["detail"].as_str().expect("detail").to_owned(),
            )
        })
        .collect();
    assert_eq!(reported, expected, "{bundle:?}: theta features");
    let capability_refusals: Vec<Value> = features
        .iter()
        .filter(|f| f["support"] == "refused")
        .cloned()
        .collect();
    // Exit 4 is a supported plan with omitted outputs.
    let supported = matches!(capabilities.status.code(), Some(0 | 4));
    assert_eq!(report["verdict"] == "supported", supported, "{bundle:?}");
    assert_eq!(supported, capability_refusals.is_empty(), "{bundle:?}");

    let out = std::env::temp_dir().join(format!(
        "fast-unsteady-theta-{}-{index}.hdf",
        std::process::id()
    ));
    assert!(!out.exists());
    let solve = fast_unsteady(&[Path::new("solve"), bundle, Path::new("--out"), &out]);
    let written = out.exists();
    if written {
        std::fs::remove_file(&out).expect("remove the solve output this test created");
    }
    let mut record_name = out.file_name().expect("an output file name").to_owned();
    record_name.push(".omitted_outputs.json");
    let record = out.with_file_name(record_name);
    if record.exists() {
        std::fs::remove_file(&record).expect("remove the omitted-outputs record this test created");
    }
    match solve.status.code() {
        Some(code @ (0 | 4)) => {
            assert!(supported, "{bundle:?}: solved, but capabilities refused it");
            assert!(written, "{bundle:?}: solve exit {code} wrote no output");
        }
        Some(3) => {
            let solved = json(&solve);
            assert_eq!(solved["output_written"], false, "{bundle:?}");
            assert!(!written, "{bundle:?}: a refused solve wrote output");
            assert!(
                !supported,
                "{bundle:?}: capabilities supported it, solve refused it: {}",
                String::from_utf8_lossy(&solve.stdout)
            );
            let refusals = solved["refusals"].as_array().expect("solve refusals");
            assert_eq!(
                keys(refusals),
                keys(&capability_refusals),
                "{bundle:?}: refusal keys differ between capabilities and solve"
            );
        }
        other => panic!(
            "{bundle:?}: solve exit {other:?}: {}{}",
            String::from_utf8_lossy(&solve.stdout),
            String::from_utf8_lossy(&solve.stderr)
        ),
    }
    (supported, expected)
}

#[test]
#[ignore = "requires derived theta bundles (FAST_UNSTEADY_THETA_BUNDLES)"]
fn capabilities_and_solve_agree_on_the_theta_range() {
    let Some(list) =
        common::data_variable("FAST_UNSTEADY_THETA_BUNDLES", "the derived theta bundles")
    else {
        return;
    };
    let bundles: Vec<PathBuf> = std::env::split_paths(&list).collect();
    assert!(
        !bundles.is_empty(),
        "FAST_UNSTEADY_THETA_BUNDLES lists no bundle"
    );
    let mut failed = Vec::new();
    for (index, bundle) in bundles.iter().enumerate() {
        match std::panic::catch_unwind(|| check(bundle, index)) {
            Ok((supported, rows)) => {
                println!("theta: {} supported={supported} {rows:?}", bundle.display())
            }
            Err(_) => failed.push(bundle.clone()),
        }
    }
    assert!(
        failed.is_empty(),
        "capabilities and solve disagree, or the theta features differ, on {} of {} bundles: \
         {failed:#?}",
        failed.len(),
        bundles.len()
    );
}
