//! The default-off 1D rule switches at the command line, and their fields of the solve receipt.
//!
//! The receipt test needs a compiled bundle of a 1D plan that solves, so it is ignored by default.
//! Name the `.tmp.hdf` (with its `.b##` and `.x##` beside it) in `FAST_UNSTEADY_CORE_RULES_BUNDLE`
//! and run with `--ignored`.

mod common;

use std::path::PathBuf;

/// Each switch and the receipt field that records it.
const SWITCHES: [(&str, &str); 8] = [
    (
        "FAST_UNSTEADY_VOLUME_ERROR_TERM_ORDER",
        "volume_error_term_order",
    ),
    (
        "FAST_UNSTEADY_PROGRAM_SELECTS_FRICTION",
        "program_selects_friction",
    ),
    (
        "FAST_UNSTEADY_LATERAL_HEAD_ABOVE_TABLE",
        "lateral_head_above_table",
    ),
    ("FAST_UNSTEADY_PILOT_TIE_FIRST_ROW", "pilot_tie_first_row"),
    (
        "FAST_UNSTEADY_PUMP_SWITCH_ACCEPTED_STAGE",
        "pump_switch_accepted_stage",
    ),
    (
        "FAST_UNSTEADY_ENERGY_JUNCTION_THETA",
        "energy_junction_theta",
    ),
    (
        "FAST_UNSTEADY_STEP_BOUNDARY_VOLUMES",
        "step_boundary_volumes",
    ),
    (
        "FAST_UNSTEADY_PILOT_BELOW_TOP_FROM_INVERT",
        "pilot_below_top_from_invert",
    ),
];

/// Invalid input exits 2, in every command that takes a plan.
#[test]
fn an_unknown_switch_value_exits_2_before_the_input_is_read() {
    for (switch, _) in SWITCHES {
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

#[test]
#[ignore = "requires a compiled 1D bundle (FAST_UNSTEADY_CORE_RULES_BUNDLE)"]
fn the_solve_receipt_records_which_rules_ran() {
    let Some(bundle) = common::data_variable(
        "FAST_UNSTEADY_CORE_RULES_BUNDLE",
        "the 1D rule switch receipt bundle",
    ) else {
        return;
    };
    let bundle = PathBuf::from(bundle);
    for on in [false, true] {
        let out = std::env::temp_dir().join(format!(
            "fast-unsteady-core-rules-{}-{on}.hdf",
            std::process::id()
        ));
        assert!(!out.exists());
        let mut command = common::cli();
        for (switch, _) in SWITCHES {
            if on {
                command.env(switch, "1");
            } else {
                command.env_remove(switch);
            }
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
        for (_, field) in SWITCHES {
            assert_eq!(receipt[field], on, "{receipt}");
        }
    }
}
