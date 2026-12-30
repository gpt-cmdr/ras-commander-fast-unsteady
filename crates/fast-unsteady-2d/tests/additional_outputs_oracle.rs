//! `Face Flow` and `Face Water Surface` of the fixed-step DW run against a native 7.0.2 result that wrote it (the BE-p18v
//! one-core native). Set `FAST_UNSTEADY_ADDL_BUNDLE` (pre-solve bundle) and
//! `FAST_UNSTEADY_ADDL_NATIVE` (native result of the same plan). `FAST_UNSTEADY_ADDL_HOURS` trims
//! the window. The test first requires the engine's Face Velocity to match the native bit for bit,
//! because a Face Flow comparison on a plan whose velocities already differ proves nothing. It
//! then enables the writer through [`Model::with_additional_outputs`], which the route never
//! calls, and compares every Face Flow and Face Water Surface value bitwise. The eddy-viscosity
//! zeros and the summary maximum shear stress zeros are compared through the result tree.

#![cfg(feature = "faer")]

use fast_unsteady_2d::{additional_outputs::AdditionalOutputs, dw, model::Model};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_results::twod::DssIntervals;
use std::path::Path;

const BASE: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";

#[test]
fn face_series_match_native() {
    let (Some(bundle), Some(native)) = (
        std::env::var_os("FAST_UNSTEADY_ADDL_BUNDLE"),
        std::env::var_os("FAST_UNSTEADY_ADDL_NATIVE"),
    ) else {
        eprintln!("skipping additional-output oracle: set FAST_UNSTEADY_ADDL_BUNDLE and _NATIVE");
        return;
    };
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    let bundle = Bundle::open(Path::new(&bundle), None).unwrap();
    let native = H5::open(Path::new(&native)).unwrap();
    let mut model = Model::read(&bundle)
        .unwrap()
        .with_additional_outputs(AdditionalOutputs {
            face_flow: true,
            face_water_surface: true,
            face_eddy_viscosity: true,
            summary_face_shear: true,
            cell_velocity: true,
            ..Default::default()
        });
    if let Ok(hours) = std::env::var("FAST_UNSTEADY_ADDL_HOURS") {
        let hours: i64 = hours.parse().unwrap();
        assert!(hours > 0);
        model.end = model.end.min(model.start + 3600 * hours);
    }
    let dss = DssIntervals::read(&bundle, model.base_step_seconds()).unwrap();
    let output = model
        .run_fixed_step_outputs(dw::faer_solver, dss.hydrograph_seconds)
        .unwrap();
    for (area, result) in model.geometry.areas.iter().zip(&output.areas) {
        let root = format!("{BASE}/2D Flow Areas/{}", area.name);
        let (shape, velocity) = native.f32_array(&format!("{root}/Face Velocity")).unwrap();
        let rows = shape[0] as usize;
        let faces = shape[1] as usize;
        assert_eq!(faces, result.face_count, "{}: face count", area.name);
        let compared = (result.face_velocity.len() / faces).min(rows);
        let differing = (0..compared * faces)
            .filter(|&i| result.face_velocity[i].to_bits() != velocity[i].to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "{}: {differing} Face Velocity values differ; Face Flow cannot be judged",
            area.name
        );
        for (dataset, values) in [
            ("Face Flow", &result.face_flow),
            ("Face Water Surface", &result.face_water_surface),
        ] {
            let (series_shape, series) = native.f32_array(&format!("{root}/{dataset}")).unwrap();
            assert_eq!(series_shape, shape, "{}: {dataset} shape", area.name);
            assert_eq!(
                values.len(),
                result.face_velocity.len(),
                "{}: {dataset} row count",
                area.name
            );
            let mut by_face = vec![0usize; faces];
            for i in 0..compared * faces {
                if values[i].to_bits() != series[i].to_bits() {
                    by_face[i % faces] += 1;
                }
            }
            let bad: Vec<_> = by_face
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .take(20)
                .collect();
            assert!(
                bad.is_empty(),
                "{}: {dataset} differs on {} faces; first (face, rows): {bad:?}",
                area.name,
                by_face.iter().filter(|n| **n > 0).count()
            );
        }
    }
    // Eddy viscosity and the summary maximum shear stress come from the result tree.
    let tree = model.fixed_step_result_tree(&bundle, &output).unwrap();
    let mut compared = 0;
    for dataset in tree.datasets.iter().filter(|d| {
        d.name.contains("Eddy Viscosity") || d.name.ends_with("/Maximum Face Shear Stress")
    }) {
        let (shape, expected) = native.f32_array(&dataset.name).unwrap();
        assert_eq!(
            dataset.shape.as_deref(),
            Some(&shape[..]),
            "{}",
            dataset.name
        );
        let (actual, _) = dataset.data.as_chunks::<4>();
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(&a, e)| u32::from_le_bytes(a) == e.to_bits()),
            "{}: values differ from native",
            dataset.name
        );
        compared += 1;
    }
    // Three eddy-viscosity datasets and one shear summary for each area.
    assert_eq!(compared, 4 * model.geometry.areas.len());
    // Cell Velocity is a weighted fit rebuilt from face values: count the cells that match the
    // native within 2e-6 relative and bound the misses (FAST_UNSTEADY_ADDL_CELL_MISS_MAX, default
    // 0) instead of asking for bitwise equality.
    let allowed: usize = std::env::var("FAST_UNSTEADY_ADDL_CELL_MISS_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut misses = 0;
    let mut velocity_sets = 0;
    for dataset in tree
        .datasets
        .iter()
        .filter(|d| d.name.contains("/Cell Velocity - Velocity "))
    {
        let (shape, expected) = native.f32_array(&dataset.name).unwrap();
        assert_eq!(
            dataset.shape.as_deref(),
            Some(&shape[..]),
            "{}",
            dataset.name
        );
        let (actual, _) = dataset.data.as_chunks::<4>();
        let mut bad = Vec::new();
        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            let a = f32::from_le_bytes(a);
            if (a - e).abs() > 2e-6 * a.abs().max(e.abs()) {
                bad.push((i % shape[1] as usize, i / shape[1] as usize, a, e));
            }
        }
        eprintln!(
            "{}: {} cells off; first {:?}",
            dataset.name,
            bad.len(),
            &bad[..bad.len().min(20)]
        );
        misses += bad.len();
        velocity_sets += 1;
    }
    assert_eq!(velocity_sets, 2 * model.geometry.areas.len());
    assert!(
        misses <= allowed,
        "{misses} Cell Velocity values off the native (allowed {allowed})"
    );
}
