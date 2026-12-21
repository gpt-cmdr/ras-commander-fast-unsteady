//! An encroached 1D river plan is admitted by default, under its own typed keys.
//!
//! `FAST_UNSTEADY_UE_P03_BUNDLE` names the pre-solve `UnsteadyEncroachment.p03.tmp.hdf` (beside its
//! `.b03` and `.x01` sidecars). The plan carries `Plan Data/Encroachments` and the preprocessed
//! `Encroachment_L_R` property-table dataset.

mod common;

use std::path::PathBuf;

/// The p03 bundle, or `None` after the `skipping` line when its variable is unset.
fn bundle() -> Option<PathBuf> {
    common::data_variable(
        "FAST_UNSTEADY_UE_P03_BUNDLE",
        "the UnsteadyEncroachment p03 bundle",
    )
    .map(PathBuf::from)
}

#[test]
#[ignore = "requires the retained UnsteadyEncroachment p03 pre-solve bundle"]
fn capabilities_admit_the_plan_under_its_typed_keys() {
    let Some(bundle) = bundle() else {
        return;
    };
    let result = common::cli()
        .arg("capabilities")
        .arg(bundle)
        .output()
        .expect("start fast-unsteady");
    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("capabilities JSON");
    assert_eq!(report["verdict"], "supported", "{stdout}{stderr}");
    let features = report["features"].as_array().expect("features");
    for key in ["plan.encroachments", "geometry.encroachment_tables"] {
        assert!(
            features
                .iter()
                .any(|f| f["key"] == key && f["support"] == "supported"),
            "{key} missing from {stdout}"
        );
    }
    assert!(
        !features.iter().any(|f| f["key"] == "plan.unknown_group"),
        "{stdout}"
    );
}

/// The former opt-in key is gone: the plan needs none.
#[test]
fn the_former_opt_in_key_is_rejected() {
    let result = common::cli()
        .args(["capabilities", "no-such.hdf"])
        .args(["--allow-unqualified-feature", "plan.encroachments"])
        .output()
        .expect("start fast-unsteady");
    assert_eq!(result.status.code(), Some(2));
}
