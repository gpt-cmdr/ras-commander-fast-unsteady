//! The fixed `DSS Hydrograph Output` calibration-region block of a Courant-stepping native
//! result is the adaptive block's rows resampled at the fixed instants.
//!
//! Set `FAST_UNSTEADY_CALREG_RESAMPLE_NATIVE` to a native 7.0.2 result with the three blocks.
//! All 10 datasets of the fixed block must match bitwise.

use fast_unsteady_2d::model::{RegionBlock, RegionOutput};
use fast_unsteady_bundle::hdf::H5;
use std::path::Path;

const BLOCKS: &str = "Results/Unsteady/Output/Output Blocks";
const SERIES_NAMES: [&str; 10] = [
    "Flow Roughness Factor",
    "Inflow - Perimeter",
    "Net Inflow - Internal",
    "Net Inflow - Perimeter",
    "Outflow - Perimeter",
    "Volume",
    "Volume Error",
    "WSE Avg",
    "WSE Max",
    "WSE Min",
];

#[test]
fn fixed_region_block_is_the_resampled_adaptive_block() {
    let Some(native) = std::env::var_os("FAST_UNSTEADY_CALREG_RESAMPLE_NATIVE") else {
        eprintln!("skipping region resampler oracle: set FAST_UNSTEADY_CALREG_RESAMPLE_NATIVE");
        return;
    };
    let native = H5::open(Path::new(&native)).unwrap();
    let series = |block: &str, name: &str| {
        native
            .f32_array(&format!(
                "{BLOCKS}/{block}/Unsteady Time Series/Calibration Regions/{name}"
            ))
            .unwrap()
    };
    let days = |block: &str| {
        native
            .f64_array(&format!("{BLOCKS}/{block}/Unsteady Time Series/Time"))
            .unwrap()
            .1
    };
    let adaptive_days = days("DSS Adaptive Hydrograph Output");
    let fixed_days = days("DSS Hydrograph Output");
    let mut adaptive = RegionBlock::default();
    let mut count = 0;
    for (target, name) in adaptive.series.iter_mut().zip(SERIES_NAMES) {
        let (shape, values) = series("DSS Adaptive Hydrograph Output", name);
        count = shape[1] as usize;
        assert_eq!(shape[0] as usize, adaptive_days.len(), "{name}: rows");
        *target = values;
    }
    let output = RegionOutput {
        count,
        blocks: [RegionBlock::default(), adaptive],
    };
    let fixed = output.resample_fixed(&adaptive_days, &fixed_days);
    for (actual, name) in fixed.series.iter().zip(SERIES_NAMES) {
        let (shape, expected) = series("DSS Hydrograph Output", name);
        assert_eq!(
            shape,
            [fixed_days.len() as u64, count as u64],
            "{name}: shape"
        );
        assert_eq!(actual.len(), expected.len(), "{name}: value count");
        if let Some(i) = actual
            .iter()
            .zip(&expected)
            .position(|(a, e)| a.to_bits() != e.to_bits())
        {
            panic!(
                "{name}: first difference at value {i}: native {} fu {}",
                expected[i], actual[i]
            );
        }
    }
}
