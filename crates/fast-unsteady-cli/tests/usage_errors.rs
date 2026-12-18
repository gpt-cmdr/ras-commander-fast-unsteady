//! A command-line usage error exits 2, the code for invalid input. I/O errors keep exit 1.

mod common;

use std::process::Output;

const GHOST_SWITCH: &str = "FAST_UNSTEADY_IMPOSED_GHOSTS_DO_NOT_SEED";

fn run(args: &[&str]) -> Output {
    run_with(None, args)
}

/// Runs the CLI with the switches unset, then sets `ghost_switch` when it is given.
fn run_with(ghost_switch: Option<&str>, args: &[&str]) -> Output {
    let mut cli = common::cli();
    cli.env_remove("FAST_UNSTEADY_REQUIRE_INTEL_LIBM")
        .env_remove("FAST_UNSTEADY_PER_SEGMENT_POOL_BALANCE")
        .env_remove("FAST_UNSTEADY_PROFILE_REPEAT")
        .env_remove(GHOST_SWITCH);
    if let Some(value) = ghost_switch {
        cli.env(GHOST_SWITCH, value);
    }
    cli.args(args).output().expect("start fast-unsteady")
}

/// The imposed-ghost switch is checked before the plan is opened. The plan named here does not
/// exist, so an accepted value goes on to fail on the bundle instead.
#[test]
fn invalid_imposed_ghost_switch_exits_2() {
    let args = ["solve", "missing-input.p01.tmp.hdf", "--out", "unused.hdf"];
    for value in ["yes", "2"] {
        let result = run_with(Some(value), &args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{value}: {stderr}");
        assert!(stderr.contains(GHOST_SWITCH), "{value}: {stderr}");
        assert!(stderr.contains("must be 0 or 1"), "{value}: {stderr}");
        assert!(result.stdout.is_empty(), "{value}");
    }
    for value in ["", "0", "1"] {
        let result = run_with(Some(value), &args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!stderr.contains(GHOST_SWITCH), "{value}: {stderr}");
    }
}

/// Every case stops on the command line: none of the named files is opened.
#[test]
fn usage_errors_exit_2() {
    let cases: &[(&[&str], &str)] = &[
        (&[], "USAGE:"),
        (&["frobnicate"], "unknown command frobnicate"),
        (&["inspect"], "USAGE:"),
        (&["capabilities", "a.hdf", "b.hdf"], "USAGE:"),
        (&["solve"], "USAGE:"),
        (&["solve", "in.hdf"], "solve needs --out"),
        (&["solve", "in.hdf", "--out"], "--out needs a value"),
        (&["solve", "in.hdf", "--no-such-flag"], "unknown flag"),
        (
            &["solve", "in.hdf", "--solver", "other"],
            "unsupported solver",
        ),
        (
            &["solve", "in.hdf", "--threads", "0"],
            "--threads must be at least 1",
        ),
        (
            &["solve", "in.hdf", "--threads", "two"],
            "--threads needs an integer",
        ),
        (
            &["solve", "in.hdf", "--rust-mode", "turbo"],
            "turbo is not available",
        ),
        (&["time"], "USAGE:"),
        (&["strip-results", "only-one.hdf"], "USAGE:"),
    ];
    for (args, message) in cases {
        let result = run(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains(message), "{args:?}: {stderr}");
        assert!(result.stdout.is_empty(), "{args:?}");
    }
}

/// A faer build without `faer-parallel` cannot take more than one faer thread.
#[cfg(all(feature = "faer", not(feature = "faer-parallel")))]
#[test]
fn faer_threads_without_faer_parallel_exits_2() {
    let result = run(&["solve", "in.hdf", "--faer-threads", "2"]);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("faer-parallel"), "{stderr}");
}

/// The command line is valid here; the output already exists, which is not a usage error.
#[test]
fn an_existing_output_still_exits_1() {
    let out = std::env::temp_dir().join(format!(
        "fast-unsteady-usage-existing-{}.hdf",
        std::process::id()
    ));
    std::fs::write(&out, b"keep").expect("write the existing output");
    let result = run(&[
        "solve",
        "in.hdf",
        "--out",
        out.to_str().expect("UTF-8 path"),
    ]);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("refusing to overwrite"), "{stderr}");
    assert_eq!(std::fs::read(&out).expect("read back"), b"keep");
    std::fs::remove_file(&out).expect("remove the scratch file");
}
