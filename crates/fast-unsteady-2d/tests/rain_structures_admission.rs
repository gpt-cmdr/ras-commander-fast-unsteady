//! Default admission of gridded rain with a same-mesh weir-only connection.
//!
//! The fixture here is BaldEagleDamBrk p03 with its gate group removed and its breach off, under
//! the p06 gridded DSS rain on a 72-hour window, as computed by HEC-RAS 7.0.2. Its one structure
//! is a same-mesh weir-only connection, and it has neither Courant controls nor storage areas, so
//! its rain is admitted by default exactly when `structures::SAME_MESH_WEIR_RAIN` is.

use fast_unsteady_2d::adaptive::NativeCourantControls;
use fast_unsteady_2d::route;
use fast_unsteady_2d::route::admission::{self, FeatureCombo, StructureForm};
use fast_unsteady_bundle::Bundle;
use std::path::PathBuf;

const STORAGE: &str = "Geometry/Storage Areas/Attributes";
/// Rain alone: no Courant stepping, no infiltration layer.
const RAIN: (bool, bool, bool) = (true, false, false);

#[test]
#[ignore = "requires the p03 rain bundle: set FAST_UNSTEADY_BE_P03_RAIN_BUNDLE"]
fn fixture_rain_admission_follows_the_weir_only_rain_cell() {
    let Some(path) = std::env::var_os("FAST_UNSTEADY_BE_P03_RAIN_BUNDLE").map(PathBuf::from) else {
        eprintln!("skipping the p03 rain admission case: set FAST_UNSTEADY_BE_P03_RAIN_BUNDLE");
        return;
    };
    let bundle = Bundle::open(&path, None).unwrap();
    assert_eq!(
        admission::structure_forms(&bundle).unwrap(),
        [StructureForm::SameMeshWeirOnly]
    );
    assert!(NativeCourantControls::read(&bundle.h5).unwrap().is_none());
    let storage = bundle.h5.shape(STORAGE).unwrap();
    assert_eq!(storage.and_then(|s| s.first().copied()).unwrap_or(0), 0);

    let cell = admission::cell(StructureForm::SameMeshWeirOnly, FeatureCombo::Rain);
    let gap = admission::structures_gap(&bundle, RAIN).unwrap();
    assert_eq!(gap, (!cell).then_some(admission::WITH_STRUCTURES));
    let rain: Vec<_> = route::precheck(&bundle)
        .unwrap()
        .into_iter()
        .filter(|r| r.key == route::UNQUALIFIED_RAIN)
        .map(|r| r.detail)
        .collect();
    if cell {
        assert!(rain.is_empty(), "{rain:?}");
    } else {
        let refused = format!(
            "2D gridded rainfall {} ({})",
            admission::WITH_STRUCTURES,
            route::QUALIFIED_FORM
        );
        assert_eq!(rain, [refused]);
    }
    let admitted = route::rain_courant_admitted(&bundle).unwrap();
    assert_eq!(admitted, (cell, false));
}

/// The fixture's 30 s fixed step ends on every hourly rain record time, so the cell's
/// straddling-step refusal does not apply to it, whether the cell is open or only the structures
/// refuse its rain.
#[test]
#[ignore = "requires the p03 rain bundle: set FAST_UNSTEADY_BE_P03_RAIN_BUNDLE"]
fn fixture_has_no_straddling_rain_step() {
    let Some(path) = std::env::var_os("FAST_UNSTEADY_BE_P03_RAIN_BUNDLE").map(PathBuf::from) else {
        eprintln!(
            "skipping the p03 rain straddling-step case: set FAST_UNSTEADY_BE_P03_RAIN_BUNDLE"
        );
        return;
    };
    let bundle = Bundle::open(&path, None).unwrap();
    for gap in [None, Some(admission::WITH_STRUCTURES)] {
        let found = admission::straddling_step(&bundle, true, false, gap).unwrap();
        assert_eq!(found, None, "{gap:?}");
    }
    let keys: Vec<_> = route::precheck(&bundle)
        .unwrap()
        .into_iter()
        .map(|r| r.key)
        .collect();
    assert!(!keys.contains(&admission::STRADDLING_STEP), "{keys:?}");
}
