//! A connection without gates inside one 2D area is admitted without an opt-in.
//! A build without a 2D solver refuses every 2D plan, so these need one.
#![cfg(any(feature = "faer", feature = "mkl-link"))]

mod common;

use serde_json::Value;
use std::path::PathBuf;

/// The bundle is a plan whose only structures are such connections (derived BaldEagle p04
/// without its breaches).
#[test]
#[ignore = "requires a same-mesh levee bundle: set FAST_UNSTEADY_LEVEE_BUNDLE"]
fn a_levee_needs_no_opt_in_and_marks_none() {
    needs_no_opt_in("FAST_UNSTEADY_LEVEE_BUNDLE", &[]);
}

/// The same with gridded rain and no other precipitation or loss layer (derived Chippewa_2D p02).
#[test]
#[ignore = "requires a same-mesh levee bundle with gridded rain: set FAST_UNSTEADY_LEVEE_RAIN_BUNDLE"]
fn a_levee_in_gridded_rain_needs_no_opt_in() {
    needs_no_opt_in("FAST_UNSTEADY_LEVEE_RAIN_BUNDLE", &["event.2d_rainfall"]);
}

/// `keys` are supported features of the plan beside those of the connections.
fn needs_no_opt_in(variable: &str, keys: &[&str]) {
    let Some(bundle) =
        common::data_variable(variable, "the default levee admission case").map(PathBuf::from)
    else {
        return;
    };
    for flags in [
        &[][..],
        &[
            "--allow-unqualified-feature",
            "geometry.same_mesh_experimental",
        ],
    ] {
        let out = common::cli()
            .arg("capabilities")
            .arg(&bundle)
            .args(flags)
            .output()
            .expect("start fast-unsteady");
        let caps: Value = serde_json::from_slice(&out.stdout).expect("JSON report");
        assert!(matches!(out.status.code(), Some(0 | 4)), "{caps}");
        // The solve limit comes with these connections: `solve` reads it from this list.
        let own = ["geometry.same_mesh_overflow", "native_iteration_cap"];
        for key in own.iter().chain(keys) {
            assert!(
                caps["features"]
                    .as_array()
                    .expect("features")
                    .iter()
                    .any(|f| f["key"] == *key && f["support"] == "supported"),
                "{key}: {caps}"
            );
        }
        assert!(caps.get("unqualified_features_used").is_none(), "{caps}");
    }
}
