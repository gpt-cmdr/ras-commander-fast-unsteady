mod common;

use std::path::PathBuf;

#[test]
#[ignore = "requires the retained stock BaldEagle p15 compiled bundle and sidecars"]
fn cli_refuses_bald_eagle_p15_centerline_sluice() {
    let Some(bundle) = common::data_variable(
        "FAST_UNSTEADY_BE_P15_BUNDLE",
        "the stock BaldEagle p15 bundle",
    )
    .map(PathBuf::from) else {
        return;
    };
    let output = std::env::temp_dir().join(format!(
        "fast-unsteady-refused-p15-{}.hdf",
        std::process::id()
    ));
    assert!(!output.exists());
    let result = common::cli()
        .arg("solve")
        .arg(bundle)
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
    assert!(
        report["refusals"]
            .as_array()
            .expect("typed refusals")
            .iter()
            .any(|refusal| refusal["key"] == "geometry.inline_structure"),
        "{stdout}"
    );
    assert!(!output.exists());
}
