//! A breach inside one 2D area is admitted without `plan.breach` on the CPU solvers only.

mod common;

use serde_json::Value;
use std::path::PathBuf;

/// The bundle is a gated same-mesh dam breach (derived BaldEagle p03), whose connection needs no
/// opt-in of its own.
#[test]
#[ignore = "requires the p03 breach bundle: set FAST_UNSTEADY_BE_P03_BREACH_BUNDLE"]
fn a_gated_dam_breach_needs_no_opt_in_on_a_cpu_solver() {
    const KEY: &str = "plan.breach";
    let Some(bundle) = common::data_variable(
        "FAST_UNSTEADY_BE_P03_BREACH_BUNDLE",
        "the default breach admission case",
    )
    .map(PathBuf::from) else {
        return;
    };
    let report = |flags: &[&str]| -> (Option<i32>, Value) {
        let out = common::cli()
            .arg("capabilities")
            .arg(&bundle)
            .args(flags)
            .output()
            .expect("start fast-unsteady");
        let report = serde_json::from_slice(&out.stdout).expect("JSON report");
        (out.status.code(), report)
    };
    let supported = |report: &Value| {
        report["features"]
            .as_array()
            .expect("features")
            .iter()
            .any(|f| f["key"] == KEY && f["support"] == "supported")
    };
    // The key admits nothing here, so it marks nothing either.
    let key = ["--allow-unqualified-feature", KEY];
    for flags in [&[][..], &key[..]] {
        let (code, caps) = report(flags);
        assert!(matches!(code, Some(0 | 4)), "{code:?} {caps}");
        assert!(supported(&caps), "{caps}");
        assert!(caps.get("unqualified_features_used").is_none(), "{caps}");
    }
    let (code, caps) = report(&["--solver", "gpu-amg"]);
    assert_eq!(code, Some(3), "{caps}");
    assert!(!supported(&caps), "{caps}");
}

/// A storage-to-2D dam breach with unequal left and right side slopes (BaldEagleCrkMulti2D p19
/// variant) runs without `plan.breach` on a CPU solver and stays refused on a GPU solver.
#[test]
#[ignore = "requires an unequal-slope p19 bundle: set FAST_UNSTEADY_BE_P19_UNEQUAL_BREACH_BUNDLE"]
fn an_unequal_side_slope_breach_needs_no_opt_in_on_a_cpu_solver() {
    const KEY: &str = "plan.breach";
    let Some(bundle) = common::data_variable(
        "FAST_UNSTEADY_BE_P19_UNEQUAL_BREACH_BUNDLE",
        "the default unequal-slope breach admission case",
    )
    .map(PathBuf::from) else {
        return;
    };
    let report = |flags: &[&str]| -> (Option<i32>, Value) {
        let out = common::cli()
            .arg("capabilities")
            .arg(&bundle)
            .args(flags)
            .output()
            .expect("start fast-unsteady");
        let report = serde_json::from_slice(&out.stdout).expect("JSON report");
        (out.status.code(), report)
    };
    let supported = |report: &Value| {
        report["features"]
            .as_array()
            .expect("features")
            .iter()
            .any(|f| f["key"] == KEY && f["support"] == "supported")
    };
    let key = ["--allow-unqualified-feature", KEY];
    for flags in [&[][..], &key[..]] {
        let (code, caps) = report(flags);
        assert!(matches!(code, Some(0 | 4)), "{code:?} {caps}");
        assert!(supported(&caps), "{caps}");
        assert!(caps.get("unqualified_features_used").is_none(), "{caps}");
    }
    let (code, caps) = report(&["--solver", "gpu-amg"]);
    assert_eq!(code, Some(3), "{caps}");
    assert!(!supported(&caps), "{caps}");
}
