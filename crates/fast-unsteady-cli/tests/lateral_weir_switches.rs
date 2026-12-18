//! The two lateral-structure rule switches at the command line.

mod common;

/// Invalid input exits 2 and names the switch.
#[test]
fn an_unknown_lateral_weir_switch_value_exits_2() {
    for switch in [
        "FAST_UNSTEADY_LATERAL_HEADWATER_CREST_POINTS",
        "FAST_UNSTEADY_LATERAL_TEXT_STATIONS",
    ] {
        let output = common::cli()
            .env(switch, "yes")
            .args(["solve", "missing-input.p01.tmp.hdf"])
            .output()
            .expect("start fast-unsteady");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{switch}: {stderr}");
        assert!(stderr.contains(switch), "{switch}: {stderr}");
        assert!(stderr.contains("must be 0 or 1"), "{switch}: {stderr}");
    }
}
