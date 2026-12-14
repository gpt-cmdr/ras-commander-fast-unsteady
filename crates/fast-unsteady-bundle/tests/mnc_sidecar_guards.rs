//! Sidecar-only plan inputs of the retained Manning'snCalibra bundles are refused by key.
//!
//! Set `FAST_UNSTEADY_MNC_BUNDLES` to the folder holding `manning-sncalibra-g01-pNN/bundle/`
//! (the retained pre-solve bundles p01 to p05). The test is skipped when it is unset.

use fast_unsteady_bundle::{Bundle, capability};
use std::path::PathBuf;

const GUARDS: [&str; 3] = [
    "plan.auto_calibration",
    "plan.flow_roughness_factors",
    "bc.forced_stage_internal",
];

fn guard_keys(root: &std::path::Path, plan: u8) -> Vec<String> {
    let hdf: PathBuf = root
        .join(format!("manning-sncalibra-g01-p{plan:02}"))
        .join("bundle")
        .join(format!("Manning'snCalibra.p{plan:02}.tmp.hdf"));
    let bundle = Bundle::open(&hdf, None).unwrap_or_else(|e| panic!("{}: {e}", hdf.display()));
    let report = capability::assess(&bundle).unwrap();
    let mut keys: Vec<String> = report
        .refusals()
        .map(|f| f.key.clone())
        .filter(|k| GUARDS.contains(&k.as_str()))
        .collect();
    keys.sort();
    keys.dedup();
    keys
}

#[test]
fn mnc_plans_are_refused_with_their_sidecar_keys() {
    let Some(root) = std::env::var_os("FAST_UNSTEADY_MNC_BUNDLES") else {
        eprintln!("skipping MnC sidecar guards: set FAST_UNSTEADY_MNC_BUNDLES");
        return;
    };
    let root = PathBuf::from(root);
    let expected: [(u8, &[&str]); 5] = [
        (1, &["plan.auto_calibration"]),
        (2, &[]),
        (3, &["plan.auto_calibration"]),
        (4, &["bc.forced_stage_internal", "plan.auto_calibration"]),
        (5, &["plan.flow_roughness_factors"]),
    ];
    for (plan, keys) in expected {
        assert_eq!(guard_keys(&root, plan), keys, "MnC p{plan:02}");
    }
}
