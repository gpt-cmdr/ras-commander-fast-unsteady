mod common;

#[test]
fn missing_configured_intel_libm_is_an_error() {
    let missing = std::env::temp_dir().join(format!(
        "fast-unsteady-missing-intel-libm-{}.dll",
        std::process::id()
    ));
    let result_hdf = missing.with_extension("hdf");
    assert!(!missing.exists());
    assert!(!result_hdf.exists());

    for command in ["solve", "time"] {
        let mut cli = common::cli();
        cli.env("FAST_UNSTEADY_INTEL_LIBM", &missing)
            .env_remove("FAST_UNSTEADY_REQUIRE_INTEL_LIBM")
            .args([command, "input.p01.tmp.hdf"]);
        if command == "solve" {
            cli.arg("--out").arg(&result_hdf);
        }
        let result = cli.output().expect("start fast-unsteady");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains("FAST_UNSTEADY_INTEL_LIBM"), "{stderr}");
        assert!(stderr.contains(&missing.display().to_string()), "{stderr}");
        #[cfg(windows)]
        assert!(stderr.contains("os error 126"), "{stderr}");
        #[cfg(not(windows))]
        assert!(stderr.contains("supported on Windows only"), "{stderr}");
        assert!(!result_hdf.exists());
    }
}

fn scratch(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("fast-unsteady-{name}-{}.hdf", std::process::id()))
}

/// `--require-intel-libm` and `FAST_UNSTEADY_REQUIRE_INTEL_LIBM=1` refuse Rust math before the
/// bundle is opened, with a typed refusal and nothing written.
#[test]
fn required_intel_libm_refuses_rust_math() {
    let result_hdf = scratch("require-libm-refused");
    for by_env in [false, true] {
        for command in ["solve", "time"] {
            let mut cli = common::cli();
            cli.env_remove("FAST_UNSTEADY_INTEL_LIBM")
                .args([command, "missing-input.p01.tmp.hdf"]);
            if by_env {
                cli.env("FAST_UNSTEADY_REQUIRE_INTEL_LIBM", "1");
            } else {
                cli.env_remove("FAST_UNSTEADY_REQUIRE_INTEL_LIBM")
                    .arg("--require-intel-libm");
            }
            if command == "solve" {
                cli.arg("--out").arg(&result_hdf);
            }
            let result = cli.output().expect("start fast-unsteady");
            let stdout = String::from_utf8_lossy(&result.stdout);
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert_eq!(result.status.code(), Some(3), "{stdout}{stderr}");
            if command == "solve" {
                let report: serde_json::Value = serde_json::from_str(&stdout).expect("JSON");
                assert_eq!(report["verdict"], "refused");
                assert_eq!(report["output_written"], false);
                assert_eq!(report["libm"]["unsteady_friction_powf"], "Rust");
                assert_eq!(report["refusals"][0]["key"], "libm.intel_required");
            } else {
                assert!(stderr.contains("--require-intel-libm"), "{stderr}");
            }
            assert!(!result_hdf.exists());
        }
    }
}

/// Without the requirement the same command proceeds to the bundle (which does not exist).
#[test]
fn rust_math_is_accepted_by_default() {
    let result_hdf = scratch("require-libm-default");
    let result = common::cli()
        .env_remove("FAST_UNSTEADY_INTEL_LIBM")
        .env_remove("FAST_UNSTEADY_REQUIRE_INTEL_LIBM")
        .args(["solve", "missing-input.p01.tmp.hdf", "--out"])
        .arg(&result_hdf)
        .output()
        .expect("start fast-unsteady");
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert_ne!(result.status.code(), Some(3), "{stdout}");
    assert!(!stdout.contains("libm.intel_required"), "{stdout}");
    assert!(!result_hdf.exists());
}

#[test]
fn invalid_require_switch_is_a_usage_error() {
    let result_hdf = scratch("require-libm-invalid");
    for command in ["solve", "time"] {
        let mut cli = common::cli();
        cli.env("FAST_UNSTEADY_REQUIRE_INTEL_LIBM", "yes")
            .args([command, "missing-input.p01.tmp.hdf"]);
        if command == "solve" {
            cli.arg("--out").arg(&result_hdf);
        }
        let result = cli.output().expect("start fast-unsteady");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{stderr}");
        assert!(
            stderr.contains("FAST_UNSTEADY_REQUIRE_INTEL_LIBM"),
            "{stderr}"
        );
        assert!(!result_hdf.exists());
    }
}

/// With HEC-RAS 7.0.2's libmmd.dll loaded the requirement passes (Windows hosts that have it).
#[cfg(windows)]
#[test]
fn required_intel_libm_accepts_the_loaded_dll() {
    let dll = std::env::var("FAST_UNSTEADY_INTEL_LIBM")
        .unwrap_or_else(|_| r"C:\Program Files (x86)\HEC\HEC-RAS\7.0.2\x64\libmmd.dll".to_owned());
    if !std::path::Path::new(&dll).exists() {
        eprintln!("skipped: {dll} is not present");
        return;
    }
    let result_hdf = scratch("require-libm-accepted");
    let result = common::cli()
        .env("FAST_UNSTEADY_INTEL_LIBM", &dll)
        .env_remove("FAST_UNSTEADY_REQUIRE_INTEL_LIBM")
        .args([
            "solve",
            "missing-input.p01.tmp.hdf",
            "--require-intel-libm",
            "--out",
        ])
        .arg(&result_hdf)
        .output()
        .expect("start fast-unsteady");
    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    // The guard passed: the run stopped at the missing bundle instead.
    assert_ne!(result.status.code(), Some(3), "{stdout}{stderr}");
    assert!(!stdout.contains("libm.intel_required"), "{stdout}");
    assert!(stderr.contains("missing-input"), "{stderr}");
    assert!(!result_hdf.exists());
}
