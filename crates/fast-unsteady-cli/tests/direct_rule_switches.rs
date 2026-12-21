//! The rule switches of the direct reach-end exchange and of the diffusion-wave step, at the
//! command line.

mod common;

const SWITCHES: [&str; 4] = [
    "FAST_UNSTEADY_DIRECT_NATIVE_HANDOVER",
    "FAST_UNSTEADY_DIRECT_XS_SPLIT",
    "FAST_UNSTEADY_DW_DISCHARGE_AFTER_FLOOR",
    "FAST_UNSTEADY_DW_SKIP_DRY_STEP",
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
