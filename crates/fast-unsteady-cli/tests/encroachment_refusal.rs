//! Unsteady encroachments are refused before anything is written, under their own typed keys.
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

fn keys(features: &serde_json::Value, field: &str) -> Vec<(String, String)> {
    features[field]
        .as_array()
        .unwrap_or_else(|| panic!("{field} array in {features}"))
        .iter()
        .map(|feature| {
            (
                feature["key"].as_str().expect("key").to_owned(),
                feature["detail"].as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect()
}

#[test]
#[ignore = "requires the retained UnsteadyEncroachment p03 pre-solve bundle"]
fn capabilities_report_typed_encroachment_refusals() {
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
    assert_eq!(result.status.code(), Some(3), "{stdout}{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("capabilities JSON");
    assert_eq!(report["verdict"], "refused");
    let features = keys(&report, "features");
    for key in ["plan.encroachments", "geometry.encroachment_tables"] {
        assert!(
            report["features"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f["key"] == key && f["support"] == "refused"),
            "{key} missing from {stdout}"
        );
    }
    assert!(
        !features
            .iter()
            .any(|(key, detail)| key == "plan.unknown_group" && detail.contains("Encroachments")),
        "Encroachments must not fall through to plan.unknown_group: {stdout}"
    );
}

#[test]
#[ignore = "requires the retained UnsteadyEncroachment p03 pre-solve bundle"]
fn solve_refuses_before_writing_anything() {
    let Some(bundle) = bundle() else {
        return;
    };
    let output = std::env::temp_dir().join(format!(
        "fast-unsteady-refused-encroachment-{}.hdf",
        std::process::id()
    ));
    assert!(!output.exists());
    let result = common::cli()
        .arg("solve")
        .arg(bundle)
        .arg("--placeholder")
        .arg("--out")
        .arg(&output)
        .output()
        .expect("start fast-unsteady");
    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(3), "{stdout}{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("solve refusal JSON");
    assert_eq!(report["verdict"], "refused");
    assert_eq!(report["output_written"], false);
    let refusals = keys(&report, "refusals");
    assert!(
        refusals.iter().any(|(key, _)| key == "plan.encroachments"),
        "{stdout}"
    );
    assert!(!output.exists());
}
