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
        (&["early-check"], "USAGE:"),
        (&["early-check", "a.p01", "b.p01"], "USAGE:"),
        (&["solve"], "USAGE:"),
        (&["solve", "in.hdf"], "solve needs --out"),
        (
            &["capabilities", "in.hdf", "--ruleset", "6.4.1"],
            "--ruleset takes 6.6 or 7.0, not 6.4.1",
        ),
        (
            &["advise", "in.hdf", "--ruleset", "6.4.1"],
            "--ruleset takes 6.6 or 7.0, not 6.4.1",
        ),
        (
            &["solve-dag", "--graph", "g.json", "--ruleset", "6.6"],
            "--ruleset does not go with solve-dag",
        ),
        (
            &["solve-ensemble", "in.hdf", "--ruleset", "6.6"],
            "--ruleset does not go with solve-ensemble",
        ),
        (&["solve", "in.hdf", "--out"], "--out needs a value"),
        (
            &["solve", "in.hdf", "--out", "a.hdf", "--out", "b.hdf"],
            "--out is given more than once",
        ),
        (
            &["solve", "in.hdf", "--physics", "swe"],
            "--physics accepts auto, hecras-702, swe-hll-tsg, swe-sx, ras2025-explicit, not swe",
        ),
        (
            &["solve", "in.hdf", "--threads", "1", "--threads", "2"],
            "--threads is given more than once",
        ),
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
        (
            &["solve", "in.hdf", "--out", "out.hdf", "--stop-after-hours"],
            "--stop-after-hours needs a positive finite number of hours",
        ),
        (
            &[
                "solve",
                "in.hdf",
                "--out",
                "out.hdf",
                "--stop-after-hours",
                "0",
            ],
            "--stop-after-hours must be a positive finite number of hours",
        ),
        (
            &[
                "solve",
                "in.hdf",
                "--out",
                "out.hdf",
                "--stop-after-hours",
                "-1",
            ],
            "--stop-after-hours must be a positive finite number of hours",
        ),
        (
            &[
                "solve",
                "in.hdf",
                "--out",
                "out.hdf",
                "--stop-after-hours",
                "NaN",
            ],
            "--stop-after-hours must be a positive finite number of hours",
        ),
        (
            &[
                "solve",
                "in.hdf",
                "--out",
                "out.hdf",
                "--stop-after-hours",
                "inf",
            ],
            "--stop-after-hours must be a positive finite number of hours",
        ),
        (
            &[
                "solve",
                "in.hdf",
                "--out",
                "out.hdf",
                "--stop-after-hours",
                "-inf",
            ],
            "--stop-after-hours must be a positive finite number of hours",
        ),
        (
            &[
                "solve",
                "in.hdf",
                "--out",
                "out.hdf",
                "--stop-after-hours",
                "abc",
            ],
            "--stop-after-hours must be a positive finite number of hours",
        ),
        (
            &[
                "solve",
                "in.hdf",
                "--out",
                "out.hdf",
                "--stop-after-hours",
                "1",
                "--stop-after-hours",
                "2",
            ],
            "--stop-after-hours is given more than once",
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

/// A profile repeat never touches a file it did not write: an existing `--out` is refused, a
/// second `--out` is a usage error, and both files keep their contents.
#[test]
fn profile_repeat_keeps_existing_files() {
    let dir = std::env::temp_dir().join(format!("fast-unsteady-repeat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_owned();
    let files = ["a.hdf", "b.hdf", "a.hdf.omitted_outputs.json"];
    for name in files {
        std::fs::write(path(name), "mine").unwrap();
    }
    let run = |repeat: &str, args: &[&str]| {
        common::cli()
            .env("FAST_UNSTEADY_PROFILE_REPEAT", repeat)
            .args(args)
            .output()
            .expect("start fast-unsteady")
    };
    let (a, b, new) = (path("a.hdf"), path("b.hdf"), path("new.hdf"));
    for (repeat, args, code, text) in [
        (
            "3",
            &["solve", "in.hdf", "--out", &a][..],
            1,
            "refusing to overwrite",
        ),
        (
            "3",
            &["solve", "in.hdf", "--out", &new, "--out", &b],
            2,
            "more than once",
        ),
        ("3", &["solve", "in.hdf", "--out", &new], 2, ""),
        ("two", &["solve", "in.hdf", "--out", &new], 2, "at least 1"),
    ] {
        let result = run(repeat, args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(text), "{args:?}: {stderr}");
        if !text.is_empty() {
            assert_eq!(result.status.code(), Some(code), "{args:?}: {stderr}");
        }
        assert!(!result.status.success());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), files.len());
        for name in files {
            assert_eq!(
                std::fs::read_to_string(path(name)).unwrap(),
                "mine",
                "{name}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The refusal a command prints for `--physics` before it opens the plan, which does not exist.
fn physics_refusal(command: &[&str], flags: &[&str]) -> Option<String> {
    let result = run(&[command, flags].concat());
    let stderr = String::from_utf8_lossy(&result.stderr).into_owned();
    let refused = stderr.split("refused: ").nth(1)?.split(": ").next()?;
    assert_eq!(
        result.status.code(),
        Some(3),
        "{command:?} {flags:?}: {stderr}"
    );
    Some(refused.to_owned())
}

/// Research modes require their own grant. Only a standalone solve can run one.
#[test]
fn research_physics_requires_a_grant_and_a_supported_command() {
    let dir = std::env::temp_dir().join(format!("fu-physics-{}", std::process::id()));
    let out_dir = dir.to_str().unwrap();
    let commands: &[&[&str]] = &[
        &["capabilities", "missing-input.p01.tmp.hdf"],
        &["solve", "missing-input.p01.tmp.hdf", "--out", "unused.hdf"],
        &["time", "missing-input.p01.tmp.hdf"],
        &["advise", "missing-input.p01.tmp.hdf"],
        &[
            "solve-ensemble",
            "missing-input.p01.tmp.hdf",
            "--rain-scales",
            "1,2",
            "--out-dir",
            out_dir,
        ],
        &["solve-dag", "--graph", "missing.toml", "--out-dir", out_dir],
    ];
    let grants = [
        "--allow-unqualified-feature",
        "physics.swe_hll_tsg",
        "--allow-unqualified-feature",
        "physics.swe_sx",
        "--allow-unqualified-feature",
        "physics.ras2025_explicit",
    ];
    for command in commands {
        for (mode, key, other) in [
            ("swe-hll-tsg", "physics.swe_hll_tsg", "physics.swe_sx"),
            ("swe-sx", "physics.swe_sx", "physics.swe_hll_tsg"),
            (
                "ras2025-explicit",
                "physics.ras2025_explicit",
                "physics.swe_sx",
            ),
        ] {
            let ask = ["--physics", mode];
            let refused = |extra: &[&str]| physics_refusal(command, &[&ask, extra].concat());
            assert_eq!(refused(&[]).as_deref(), Some(key), "{command:?}");
            let wrong = refused(&["--allow-unqualified-feature", other]);
            assert_eq!(wrong.as_deref(), Some(key), "{command:?}");
            if command[0] == "solve" && mode != "swe-hll-tsg" {
                let result =
                    run(&[&command[..], &ask, &["--allow-unqualified-feature", key]].concat());
                let v: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
                assert!(!result.status.success());
                assert_eq!(v["physics"], mode);
                assert_eq!(v["regulatory_parity_qualified"], false);
                assert_eq!(v["output_written"], false);
                continue;
            }
            let granted = refused(&["--allow-unqualified-feature", key]);
            assert_eq!(granted.as_deref(), Some("physics.not_wired"), "{command:?}");
        }
        assert!(!dir.exists(), "{command:?}");
        for flags in [
            &["--physics", "auto"][..],
            &["--physics", "hecras-702"],
            &[],
        ] {
            let refused = physics_refusal(command, &[flags, &grants].concat());
            assert_eq!(refused, None, "{command:?} {flags:?}");
        }
        // An accepted ensemble creates its directory before it opens the plan.
        let _ = std::fs::remove_dir(&dir);
    }
}
