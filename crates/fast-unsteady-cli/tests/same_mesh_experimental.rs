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

/// The validation host release gate provides the retained no-infiltration, no-impervious p03 bundle
/// and an unused output path. The resulting HDF also serves the numerical comparison.
#[cfg(feature = "mkl-link")]
#[test]
#[ignore = "requires the retained p03 bundle: set FAST_UNSTEADY_BE_P03_EXPERIMENTAL_BUNDLE and FAST_UNSTEADY_BE_P03_EXPERIMENTAL_OUT"]
fn same_mesh_experimental_cli_marks_the_opt_in_and_refuses_by_default() {
    use fast_unsteady_bundle::hdf::H5;
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use std::process::Command;

    const KEY: &str = "geometry.same_mesh_experimental";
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
    let refused_output = output.with_extension("refused.hdf");
    assert!(!output.exists() && !refused_output.exists());

    fn report(command: &mut Command, exits: &[i32], warned: bool) -> Value {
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
        let warning = format!(
            "Warning: unqualified feature used: {KEY}. Experimental results are for qualification only."
        );
        assert_eq!(
            stderr.lines().any(|line| line == warning),
            warned,
            "{stderr}"
        );
        serde_json::from_slice(&result.stdout).expect("JSON report")
    }

    let cli = common::cli;
    let caps = report(cli().arg("capabilities").arg(&bundle), &[3], false);
    assert!(caps.get("unqualified_features_used").is_none());
    let refused = report(
        cli()
            .arg("solve")
            .arg(&bundle)
            .arg("--out")
            .arg(&refused_output),
        &[3],
        false,
    );
    assert_eq!(refused["output_written"], false);
    assert!(refused.get("unqualified_features_used").is_none());
    assert!(
        refused["refusals"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["key"] == KEY)
    );
    assert!(!refused_output.exists());

    let flag = ["--allow-unqualified-feature", KEY];
    let caps = report(
        cli().arg("capabilities").arg(&bundle).args(flag),
        &[0, 4],
        false,
    );
    assert_eq!(caps["unqualified_features_used"], json!([KEY]));
    let solved = report(
        cli()
            .arg("solve")
            .arg(&bundle)
            .arg("--out")
            .arg(&output)
            .args(flag)
            .args(["--solver", "mkl", "--threads", "1", "--require-intel-libm"]),
        &[0, 4],
        true,
    );
    assert_eq!(solved["verdict"], "written");
    assert_eq!(solved["unqualified_features_used"], json!([KEY]));
    assert_eq!(
        solved["capabilities"]["unqualified_features_used"],
        json!([KEY])
    );
    assert_eq!(
        solved["corrections"],
        json!([format!("unqualified feature used: {KEY}")])
    );
    let hdf = H5::open(&output).unwrap();
    let summary = hdf.attrs("Results/Unsteady/Summary").unwrap();
    assert_eq!(
        summary["Fast Unsteady Unqualified Features Used"].as_text(),
        Some(KEY)
    );
}
