use std::process::Command;

#[test]
fn cli_help_documents_fast_imex_and_rejects_invalid_rust_modes() {
    let help = Command::new(env!("CARGO_BIN_EXE_fast-unsteady"))
        .arg("--help")
        .output()
        .expect("run fast-unsteady --help");
    assert_eq!(help.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(
        stdout.contains("--rust-mode strict|fast-imex|fast-gpu"),
        "{stdout}"
    );
    assert!(stdout.contains("FAST_UNSTEADY_IMEX_SLIVER_FT"), "{stdout}");
    assert!(stdout.contains("FAST_UNSTEADY_IMEX_CFL"), "{stdout}");
    assert!(
        stdout.contains("FAST_UNSTEADY_IMEX_MAX_IMP_FRAC"),
        "{stdout}"
    );
    assert!(stdout.contains("FAST_UNSTEADY_GPU_CFL"), "{stdout}");

    #[cfg(not(feature = "gpu-wgpu"))]
    {
        let out = Command::new(env!("CARGO_BIN_EXE_fast-unsteady"))
            .args([
                "solve",
                "nonexistent.p01.tmp.hdf",
                "--out",
                "unused.hdf",
                "--rust-mode",
                "fast-gpu",
            ])
            .output()
            .expect("run fast-unsteady with fast-gpu without feature");
        assert_eq!(out.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("--features gpu-wgpu"), "{stderr}");
    }

    for (mode, expected_msg) in [("invalid-mode", "unknown rust mode"), ("turbo", "turbo")] {
        let out = Command::new(env!("CARGO_BIN_EXE_fast-unsteady"))
            .args([
                "solve",
                "nonexistent.p01.tmp.hdf",
                "--out",
                "unused.hdf",
                "--rust-mode",
                mode,
            ])
            .output()
            .expect("run fast-unsteady with invalid rust-mode");
        assert_eq!(out.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(expected_msg), "mode={mode}: {stderr}");
    }
}
