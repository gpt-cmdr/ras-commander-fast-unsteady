//! The per-segment storage-area balance switch at the command line, and the
//! `per_segment_pool_balance` field of the solve receipt.
//!
//! The receipt test needs a compiled bundle of a 1D plan that solves, so it is ignored by default.
//! Name the `.tmp.hdf` (with its `.b##` and `.x##` beside it) in `FAST_UNSTEADY_POOL_BALANCE_BUNDLE`
//! and run with `--ignored`.

mod common;

use std::path::PathBuf;

const SWITCH: &str = "FAST_UNSTEADY_PER_SEGMENT_POOL_BALANCE";

/// Invalid input exits 2, in every command that takes a plan.
#[test]
fn an_unknown_switch_value_exits_2_before_the_input_is_read() {
    for command in ["solve", "capabilities", "inspect", "time"] {
        let output = common::cli()
            .env(SWITCH, "yes")
            .args([command, "missing-input.p01.tmp.hdf"])
            .output()
            .expect("start fast-unsteady");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{command}: {stderr}");
        assert!(stderr.contains(SWITCH), "{command}: {stderr}");
        assert!(stderr.contains("must be 0 or 1"), "{command}: {stderr}");
    }
}

#[test]
#[ignore = "requires a compiled 1D bundle (FAST_UNSTEADY_POOL_BALANCE_BUNDLE)"]
fn the_solve_receipt_records_which_balance_ran() {
    let Some(bundle) = common::data_variable(
        "FAST_UNSTEADY_POOL_BALANCE_BUNDLE",
        "the pool balance receipt bundle",
    ) else {
        return;
    };
    let bundle = PathBuf::from(bundle);
    for on in [false, true] {
        let out = std::env::temp_dir().join(format!(
            "fast-unsteady-pool-balance-{}-{on}.hdf",
            std::process::id()
        ));
        assert!(!out.exists());
        let mut command = common::cli();
        if on {
            command.env(SWITCH, "1");
        } else {
            command.env_remove(SWITCH);
        }
        let output = command
            .arg("solve")
            .arg(&bundle)
            .arg("--out")
            .arg(&out)
            .output()
            .expect("start fast-unsteady");
        let mut record = out.clone().into_os_string();
        record.push(".omitted_outputs.json");
        for created in [out, PathBuf::from(record)] {
            if created.exists() {
                std::fs::remove_file(&created).expect("remove a file this test created");
            }
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.stdout.is_empty(), "no receipt on stdout: {stderr}");
        let receipt: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON");
        assert_eq!(receipt["verdict"], "written", "{receipt}");
        assert_eq!(receipt["per_segment_pool_balance"], on, "{receipt}");
    }
}
