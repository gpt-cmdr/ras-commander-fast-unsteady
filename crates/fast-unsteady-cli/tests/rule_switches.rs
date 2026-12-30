//! The opt-in 2D rule switches at the command line. Each is off by default; the solve receipt
//! records which were on.

mod common;

const SWITCHES: [&str; 6] = [
    "FAST_UNSTEADY_FACE_SPLIT_INTEL_POWF",
    "FAST_UNSTEADY_WARMUP_WEIGHT_INTEL_POWF",
    "FAST_UNSTEADY_CAP_WARMUP_STEP",
    "FAST_UNSTEADY_CN_ROUNDING_NATIVE",
    "FAST_UNSTEADY_CN_LOSS_DIVIDES",
    "FAST_UNSTEADY_COURANT_ACCEPT_NATIVE",
];

/// Invalid input exits 2, in every command that takes a plan.
#[test]
fn an_unknown_switch_value_exits_2_before_the_input_is_read() {
    for switch in SWITCHES {
        for command in ["solve", "capabilities", "inspect", "time"] {
            let output = common::cli()
                .env(switch, "yes")
                .args([command, "missing-input.p01.tmp.hdf"])
                .output()
                .expect("start fast-unsteady");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(2), "{command}: {stderr}");
            assert!(stderr.contains(switch), "{command}: {stderr}");
            assert!(stderr.contains("must be 0 or 1"), "{command}: {stderr}");
        }
    }
}

/// `--cn-loss-mode` accepts only `windows` or `linux` and rejects anything else with exit 2.
#[test]
fn an_unknown_cn_loss_mode_exits_2_before_the_input_is_read() {
    let output = common::cli()
        .args([
            "solve",
            "missing-input.p01.tmp.hdf",
            "--cn-loss-mode",
            "macos",
        ])
        .output()
        .expect("start fast-unsteady");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(
        stderr.contains("--cn-loss-mode must be windows or linux"),
        "{stderr}"
    );

    let missing_val = common::cli()
        .args(["solve", "missing-input.p01.tmp.hdf", "--cn-loss-mode"])
        .output()
        .expect("start fast-unsteady");
    let stderr = String::from_utf8_lossy(&missing_val.stderr);
    assert_eq!(missing_val.status.code(), Some(2), "{stderr}");
    assert!(
        stderr.contains("--cn-loss-mode needs windows or linux"),
        "{stderr}"
    );
}
