//! Bridge and culvert crossings against native HEC-RAS 7.0.2 result HDFs: the rated crossing
//! flow at the reported headwater and tailwater stages, and the computed starting profile.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_fv1d::{crossing::read_crossings, grid::Grid};
use std::path::PathBuf;

#[test]
#[ignore = "requires the three retained crossing bundles and Windows 7.0.2 results"]
fn crossing_ratings_match_sampled_native_outputs() {
    use fast_unsteady_bundle::hdf::H5;

    let path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    let prefix = "FAST_UNSTEADY_Q1D_CROSSING";
    let base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let datasets = [
        "Bridges/Butte Cr. Butte Cr. 0.22/Bridge Variables",
        "Culverts/Fall River Upper Reach 10.1/Culvert Variables",
        "Bridges/Fall River Lower Reach 9.55/Bridge Variables",
    ];
    for case in ["3R_P01", "JH_P01", "JH_P02"] {
        let bundle = Bundle::open(&path(&format!("{prefix}_{case}")), None).unwrap();
        let native = H5::open(&path(&format!("{prefix}_{case}_RESULT"))).unwrap();
        let grid = Grid::read(&bundle.h5).unwrap();
        let crossings = read_crossings(&bundle, &grid).unwrap();
        assert_eq!(crossings.len(), datasets.len(), "{case}");
        for (crossing, dataset) in crossings.iter().zip(datasets) {
            let (shape, data) = native.f32_array(&format!("{base}/{dataset}")).unwrap();
            assert_eq!(shape, [73, 3], "{case} {dataset}");
            // Time zero is a steady-state output. Subsequent rows contain rated flow.
            for (row, &[flow, head, tail]) in data.as_chunks::<3>().0.iter().enumerate().skip(1) {
                let response = crossing.response(head, tail).unwrap();
                assert_eq!(
                    response.flow_cfs.to_bits(),
                    flow.to_bits(),
                    "{case} {dataset} row {row} at {head} and {tail}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires the three retained crossing bundles and Windows 7.0.2 results"]
fn crossing_steady_profiles_match_native() {
    use fast_unsteady_bundle::hdf::H5;
    use fast_unsteady_fd1d::initial::InitialState;
    let path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    let prefix = "FAST_UNSTEADY_Q1D_CROSSING";
    let output = "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections";
    for case in ["3R_P01", "JH_P01", "JH_P02"] {
        let bundle = Bundle::open(&path(&format!("{prefix}_{case}")), None).unwrap();
        let native = H5::open(&path(&format!("{prefix}_{case}_RESULT"))).unwrap();
        let initial = InitialState::computed_with_crossings(&bundle).unwrap();
        for (name, rust) in [("WSE", initial.z), ("Q", initial.q)] {
            let (shape, native) = native
                .f32_array(&format!("{output}/Starting Differences {name}"))
                .unwrap();
            assert_eq!(shape[1] as usize, rust.len());
            let differences: Vec<_> = rust
                .iter()
                .zip(native)
                .enumerate()
                .filter_map(|(index, (&actual, expected))| {
                    (actual.to_bits() != expected.to_bits()).then_some((index, actual, expected))
                })
                .collect();
            assert!(differences.is_empty(), "{case} {name} {differences:?}");
        }
    }
}
