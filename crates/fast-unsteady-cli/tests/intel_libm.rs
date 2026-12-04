use std::process::Command;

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
        let mut cli = Command::new(env!("CARGO_BIN_EXE_fast-unsteady"));
        cli.env("FAST_UNSTEADY_INTEL_LIBM", &missing)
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
