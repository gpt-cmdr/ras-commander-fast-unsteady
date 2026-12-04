//! Finite-volume startup against native HEC-RAS 7.0.2 result HDFs: the computed starting water
//! surfaces and flows at every face, and the downstream stage hydrograph as reported.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_fv1d::boundary::{self, Boundary};
use fast_unsteady_fv1d::grid::Grid;
use fast_unsteady_fv1d::initial::FaceProfile;
use std::path::PathBuf;

const SUMMARY: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections";

fn path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).expect(name))
}

/// The computed starting profile equals the native `Starting Differences` rows bitwise.
fn assert_starting_profile(bundle_env: &str, oracle_env: &str, label: &str) {
    let bundle = Bundle::open(&path(bundle_env), None).unwrap();
    let native = H5::open(&path(oracle_env)).unwrap();
    let profile = FaceProfile::computed(&bundle).unwrap();
    for (field, values) in [
        ("WSE", &profile.elevation_ft),
        ("Q", &profile.discharge_cfs),
    ] {
        let (shape, rows) = native
            .f32_array(&format!("{SUMMARY}/Starting Differences {field}"))
            .unwrap();
        assert_eq!(shape, [3, values.len() as u64], "{label} {field}");
        for (face, (&computed, &expected)) in values.iter().zip(&rows).enumerate() {
            assert_eq!(
                computed.to_bits(),
                f64::from(expected).to_bits(),
                "{label} face {} {field}: {computed} vs {expected}",
                face + 1
            );
        }
    }
}

#[test]
#[ignore = "requires finite-volume bundles and native results"]
fn steady_face_profile_matches_native() {
    assert_starting_profile(
        "FAST_UNSTEADY_Q1D_JH_HDF",
        "FAST_UNSTEADY_Q1D_JH_ORACLE",
        "JunctionHydraulics p04",
    );
    assert_starting_profile(
        "FAST_UNSTEADY_Q1D_3R_HDF",
        "FAST_UNSTEADY_Q1D_3R_ORACLE",
        "3ReachUnsteady p02",
    );
}

#[test]
#[ignore = "requires the MixedFlow FV bundle and native results"]
fn mixed_flow_steady_face_profile_matches_native() {
    assert_starting_profile(
        "FAST_UNSTEADY_Q1D_MIXED_BUNDLE",
        "FAST_UNSTEADY_Q1D_MIXED_ORACLE",
        "MixedFlow p02",
    );
}

#[test]
#[ignore = "requires the MixedFlow FV bundle and native results"]
fn mixed_flow_stage_boundary_matches_native_output() {
    let bundle = Bundle::open(&path("FAST_UNSTEADY_Q1D_MIXED_BUNDLE"), None).unwrap();
    let native = H5::open(&path("FAST_UNSTEADY_Q1D_MIXED_ORACLE")).unwrap();
    let grid = Grid::read(&bundle.h5).unwrap();
    let boundaries = boundary::read(&bundle.h5, &grid).unwrap();
    let Some(outlet @ Boundary::StageHydrograph { .. }) =
        boundaries.last().and_then(Option::as_ref)
    else {
        panic!("expected a downstream stage hydrograph");
    };
    let output = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let (shape, stages) = native
        .f32_array(&format!("{output}/Cross Sections/Cells"))
        .unwrap();
    let interval_s =
        fast_unsteady_results::time::parse_interval(&bundle.summary.plan.output_interval).unwrap();
    assert_eq!(shape[0], 96);
    for (index, row) in stages.chunks_exact(shape[1] as usize).enumerate() {
        let hour = index as f64 * interval_s as f64 / 3600.0;
        let stage = outlet.stage_at_hours(hour).unwrap();
        assert_eq!(
            stage.to_bits(),
            f64::from(*row.last().unwrap()).to_bits(),
            "row {index}"
        );
    }
}
