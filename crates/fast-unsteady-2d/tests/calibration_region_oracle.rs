//! Calibration-region series of a fixed-step 2D-only DW run against a native 7.0.2 result.
//!
//! Set `FAST_UNSTEADY_CALREG_BUNDLE` (pre-solve bundle) and `FAST_UNSTEADY_CALREG_NATIVE` (native
//! result over the same window). `FAST_UNSTEADY_CALREG_HOURS` trims the plan window.
//! Every value of the 20 `Calibration Regions` datasets must match bitwise.

#![cfg(feature = "mkl-link")]

use fast_unsteady_2d::{dw, model::Model};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_results::twod::DssIntervals;
use std::path::Path;

#[test]
fn calibration_regions_match_native() {
    let (Some(bundle), Some(native)) = (
        std::env::var_os("FAST_UNSTEADY_CALREG_BUNDLE"),
        std::env::var_os("FAST_UNSTEADY_CALREG_NATIVE"),
    ) else {
        eprintln!(
            "skipping calibration-region oracle: set FAST_UNSTEADY_CALREG_BUNDLE and _NATIVE"
        );
        return;
    };
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    let bundle = Bundle::open(Path::new(&bundle), None).unwrap();
    let native = H5::open(Path::new(&native)).unwrap();
    let mut model = Model::read(&bundle).unwrap();
    if let Ok(hours) = std::env::var("FAST_UNSTEADY_CALREG_HOURS") {
        let hours: i64 = hours.parse().unwrap();
        assert!(hours > 0);
        model.end = model.end.min(model.start + 3600 * hours);
    }
    let dss = DssIntervals::read(&bundle, model.base_step_seconds()).unwrap();
    let output = model
        .run_fixed_step_outputs(dw::mkl_solver, dss.hydrograph_seconds)
        .unwrap();
    let tree = model.fixed_step_result_tree(&bundle, &output).unwrap();
    let mut compared = 0;
    for dataset in tree
        .datasets
        .iter()
        .filter(|d| d.name.contains("/Calibration Regions/"))
    {
        let (shape, expected) = native.f32_array(&dataset.name).unwrap();
        let (actual, remainder) = dataset.data.as_chunks::<4>();
        assert!(remainder.is_empty(), "{}: partial float", dataset.name);
        assert_eq!(
            dataset.shape.as_deref(),
            Some(&shape[..]),
            "{}: shape",
            dataset.name
        );
        assert_eq!(
            actual.len(),
            expected.len(),
            "{}: value count",
            dataset.name
        );
        let first = actual
            .iter()
            .zip(&expected)
            .position(|(&a, e)| u32::from_le_bytes(a) != e.to_bits());
        if let Some(i) = first {
            panic!(
                "{}: first difference at value {i}: native {} fu {}",
                dataset.name,
                expected[i],
                f32::from_le_bytes(actual[i])
            );
        }
        compared += 1;
    }
    assert_eq!(compared, 20, "expected 20 Calibration Regions datasets");
}
