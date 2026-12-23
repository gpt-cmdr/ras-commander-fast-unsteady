mod common;

#[test]
fn old_same_mesh_opt_in_key_is_rejected() {
    let result = common::cli()
        .args([
            "capabilities",
            "missing-input.p03.tmp.hdf",
            "--allow-unqualified-feature",
            "geometry.same_mesh_qualified",
        ])
        .output()
        .expect("start fast-unsteady");
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(2), "{stderr}");
    assert!(
        stderr.contains("geometry.same_mesh_experimental"),
        "{stderr}"
    );
}

/// The Windows release gate provides the retained no-infiltration, no-impervious p03 bundle
/// and an unused output path. The resulting HDF also serves the numerical comparison.
#[cfg(feature = "mkl-link")]
#[test]
#[ignore = "requires the retained p03 bundle: set FAST_UNSTEADY_BE_P03_EXPERIMENTAL_BUNDLE and FAST_UNSTEADY_BE_P03_EXPERIMENTAL_OUT"]
fn a_gated_same_mesh_plan_solves_by_default_and_marks_no_opt_in() {
    use fast_unsteady_bundle::hdf::H5;
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use std::process::Command;

    const KEY: &str = "geometry.same_mesh_experimental";
    const SUPPORTED: &str = "geometry.same_mesh_connection";
    let Some(bundle) = common::data_variable(
        "FAST_UNSTEADY_BE_P03_EXPERIMENTAL_BUNDLE",
        "the experimental p03 CLI case",
    ) else {
        return;
    };
    let output = PathBuf::from(
        std::env::var_os("FAST_UNSTEADY_BE_P03_EXPERIMENTAL_OUT")
            .expect("set an unused path with FAST_UNSTEADY_BE_P03_EXPERIMENTAL_OUT"),
    );
    assert!(!output.exists());

    fn report(command: &mut Command, exits: &[i32]) -> Value {
        let result = command.output().expect("start fast-unsteady");
        let stderr = String::from_utf8_lossy(&result.stderr);
        // A plan that requests outputs the engine omits (the DSS output file, in this bundle)
        // exits with the warning code 4 instead of 0.
        assert!(
            result
                .status
                .code()
                .is_some_and(|code| exits.contains(&code)),
            "{:?} not in {exits:?}\n{}\n{}",
            result.status.code(),
            String::from_utf8_lossy(&result.stdout),
            stderr,
        );
        assert!(!stderr.contains("unqualified feature used"), "{stderr}");
        serde_json::from_slice(&result.stdout).expect("JSON report")
    }

    let cli = common::cli;
    // The opt-in admits nothing here, so it marks nothing either.
    let flag = ["--allow-unqualified-feature", KEY];
    for flags in [&[][..], &flag[..]] {
        let caps = report(cli().arg("capabilities").arg(&bundle).args(flags), &[0, 4]);
        assert!(caps.get("unqualified_features_used").is_none(), "{caps}");
        let features = caps["features"].as_array().unwrap();
        assert!(
            features
                .iter()
                .any(|f| f["key"] == SUPPORTED && f["support"] == "supported"),
            "{caps}"
        );
    }
    let solved = report(
        cli()
            .arg("solve")
            .arg(&bundle)
            .arg("--out")
            .arg(&output)
            .args(["--solver", "mkl", "--threads", "1", "--require-intel-libm"]),
        &[0, 4],
    );
    assert_eq!(solved["verdict"], "written");
    assert!(solved.get("unqualified_features_used").is_none());
    assert_eq!(solved["corrections"], json!([]));
    let hdf = H5::open(&output).unwrap();
    let summary = hdf.attrs("Results/Unsteady/Summary").unwrap();
    assert!(!summary.contains_key("Fast Unsteady Unqualified Features Used"));
}
