//! The native placeholder reach of an all-2D plan supplies `Summary@Maximum WSEL Error`.

use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_fd1d::placeholder::maximum_placeholder_wsel_error;
use std::path::Path;

/// BaldEagle p19 adds a storage-area row, so native solves the placeholder reach.
#[test]
fn bald_eagle_p19_placeholder_error() {
    let (Some(bundle), Some(native)) = (
        std::env::var_os("FAST_UNSTEADY_BE19_STORAGE_BUNDLE"),
        std::env::var_os("FAST_UNSTEADY_BE19_STORAGE_NATIVE"),
    ) else {
        eprintln!("skipping p19 placeholder oracle: set both FAST_UNSTEADY_BE19_STORAGE_* paths");
        return;
    };
    let bundle = Bundle::open(Path::new(&bundle), None).unwrap();
    let native = H5::open(Path::new(&native)).unwrap();
    let expected = native.attrs("Results/Unsteady/Summary").unwrap()["Maximum WSEL Error"]
        .as_f64()
        .unwrap() as f32;
    let steps = 72 * 3600 / 20;
    let actual = maximum_placeholder_wsel_error(&bundle, steps).unwrap();
    assert_eq!(actual.map(f32::to_bits), Some(expected.to_bits()));
}

/// A placeholder-only 1D system (Chippewa p02) is not solved and reports zero.
#[test]
fn placeholder_only_system_is_not_solved() {
    let Some(bundle) = std::env::var_os("FAST_UNSTEADY_CHIPPEWA_BUNDLE") else {
        eprintln!("skipping placeholder-only check: set FAST_UNSTEADY_CHIPPEWA_BUNDLE");
        return;
    };
    let bundle = Bundle::open(Path::new(&bundle), None).unwrap();
    assert_eq!(maximum_placeholder_wsel_error(&bundle, 1).unwrap(), None);
}
