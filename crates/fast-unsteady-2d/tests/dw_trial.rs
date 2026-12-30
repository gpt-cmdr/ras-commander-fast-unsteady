//! Run the experimental DW assembly on a native pre-solve bundle and measure WSE/velocity drift.

#![cfg(feature = "faer")]

use fast_unsteady_2d::{dw, model::Model};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_results::twod::{
    AreaIterations, AreaSeries, DssIntervals, add_area_summary, add_base_computations,
    add_boundary_lines, add_dss_hydrograph_computations, add_iterations, add_run_summary,
    fixed_step_series,
};
use std::path::Path;
use std::time::Instant;

const TS: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas";

#[test]
fn chippewa_prototype_comparison() {
    fast_unsteady_2d::par::force_parallel(
        std::env::var_os("FAST_UNSTEADY_2D_FORCE_PARALLEL").is_some(),
    );
    let Some(bundle) = std::env::var_os("FAST_UNSTEADY_DW_TRIAL_BUNDLE") else {
        eprintln!("skipping DW trial: set FAST_UNSTEADY_DW_TRIAL_BUNDLE");
        return;
    };
    let native_path = std::env::var_os("FAST_UNSTEADY_DW_TRIAL_NATIVE");
    let write_path = std::env::var_os("FAST_UNSTEADY_DW_TRIAL_OUT");
    if native_path.is_none() && write_path.is_none() {
        eprintln!("skipping DW trial: provide a native reference or candidate output path");
        return;
    }
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    let bundle = Bundle::open(Path::new(&bundle), None).unwrap();
    let oracle = native_path.map(|path| H5::open(Path::new(&path)).unwrap());
    let mut model = match std::env::var("FAST_UNSTEADY_DW_TRIAL_WITH_BRIDGES").as_deref() {
        Ok("1") => Model::read_bridge_trial(&bundle, true),
        Ok("0") => Model::read_bridge_trial(&bundle, false),
        Err(std::env::VarError::NotPresent) => Model::read(&bundle),
        other => panic!("unsupported bridge trial setting {other:?}"),
    }
    .unwrap();
    // The bridge controller's rated headwater is the lookup's value as it is; the former
    // `FAST_UNSTEADY_DW_TRIAL_BRIDGE_LOOKUP` is now `FAST_UNSTEADY_BRIDGE_LOOKUP`.
    assert!(
        std::env::var_os("FAST_UNSTEADY_DW_TRIAL_BRIDGE_LOOKUP").is_none(),
        "use FAST_UNSTEADY_BRIDGE_LOOKUP=max|direct|max-direct"
    );
    let hours: i64 = std::env::var("FAST_UNSTEADY_DW_TRIAL_HOURS")
        .map_or(Ok(2), |value| value.parse())
        .unwrap();
    assert!(hours > 0);
    model.end = model.end.min(model.start + 3600 * hours);
    let dss = DssIntervals::read(&bundle, model.base_step_seconds()).unwrap();
    let start = Instant::now();
    let solver = match std::env::var("FAST_UNSTEADY_DW_TRIAL_BACKEND").as_deref() {
        #[cfg(feature = "mkl-link")]
        Ok("mkl") => dw::mkl_solver,
        Ok("faer") | Err(std::env::VarError::NotPresent) => dw::faer_solver,
        other => panic!("unsupported trial backend {other:?}"),
    };
    let tolerance: Option<f32> = std::env::var("FAST_UNSTEADY_DW_TRIAL_WSE_TOL_FT")
        .ok()
        .map(|value| value.parse().unwrap());
    if let Some(tolerance) = tolerance {
        assert!(tolerance.is_finite() && tolerance >= 0.0);
    }
    let threads = std::env::var("FAST_UNSTEADY_DW_TRIAL_THREADS")
        .map_or(Ok(1), |value| value.parse())
        .unwrap();
    let output = model
        .run_fixed_step_outputs_with_threads(solver, dss.hydrograph_seconds, threads)
        .unwrap();
    eprintln!(
        "candidate engine wall seconds {:.6}",
        start.elapsed().as_secs_f64()
    );
    eprint!("{}", fast_unsteady_2d::prof::report());
    for (i, area) in model.geometry.areas.iter().enumerate() {
        let Some(oracle) = &oracle else {
            break;
        };
        let report = |label: &str, values: &[f32], width: usize| {
            let address = format!("{TS}/{}/{label}", area.name);
            let (shape, native) = oracle.f32_array(&address).unwrap();
            assert_eq!(shape[1] as usize, width);
            assert!(native.len() >= values.len());
            let compared = values
                .iter()
                .zip(&native)
                .filter(|&(v, w)| v.is_finite() && w.is_finite());
            let max_abs = compared.map(|(v, w)| (v - w).abs()).fold(0.0, f32::max);
            let bitwise = values
                .iter()
                .zip(&native)
                .filter(|(v, w)| v.to_bits() == w.to_bits())
                .count();
            eprintln!(
                "{label}: {bitwise}/{} bitwise, max absolute difference {max_abs}",
                values.len()
            );
            if label == "Face Velocity"
                && std::env::var_os("FAST_UNSTEADY_DW_TRIAL_VELOCITY_BITWISE").is_some()
                && bitwise != values.len()
            {
                let (i, (actual, expected)) = values
                    .iter()
                    .zip(&native)
                    .enumerate()
                    .find(|(_, (actual, expected))| actual.to_bits() != expected.to_bits())
                    .unwrap();
                panic!(
                    "Face Velocity differs at row {}, face {}: {actual} versus {expected}",
                    i / width,
                    i % width,
                );
            }
        };
        let a = &output.areas[i];
        report("Water Surface", &a.water_surface, a.cell_count);
        report("Face Velocity", &a.face_velocity, a.face_count);
        let (_, native) = oracle
            .f32_array(&format!("{TS}/{}/Water Surface", area.name))
            .unwrap();
        let max_physical = a
            .water_surface
            .chunks_exact(a.cell_count)
            .zip(native.chunks_exact(a.cell_count))
            .flat_map(|(x, y)| x[..area.mesh.physical_cell_count].iter().zip(y))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        eprintln!("physical cell WSE max absolute difference {max_physical} ft");
        if let Some(tolerance) = tolerance {
            assert!(a.water_surface.iter().all(|value| value.is_finite()));
            assert!(
                native[..a.water_surface.len()]
                    .iter()
                    .all(|value| value.is_finite())
            );
            assert!(
                max_physical <= tolerance,
                "physical cell WSE error {max_physical} ft exceeds {tolerance} ft"
            );
            if tolerance == 0.0 {
                assert!(
                    a.water_surface
                        .iter()
                        .zip(&native)
                        .all(|(v, w)| v.to_bits() == w.to_bits()),
                    "Water Surface differs bitwise, including ghost cells"
                );
            }
        }
    }
    if let Some(path) = write_path {
        let areas: Vec<_> = model
            .geometry
            .areas
            .iter()
            .zip(&output.areas)
            .map(|(a, r)| AreaSeries {
                name: &a.name,
                cell_count: r.cell_count,
                face_count: r.face_count,
                water_surface: (&r.water_surface).into(),
                face_velocity: (&r.face_velocity).into(),
            })
            .collect();
        let mut tree = fixed_step_series(
            &bundle,
            &output.times,
            &output.step_seconds,
            &areas,
            model.initial_output_day(&output),
        )
        .unwrap();
        for (area, values) in areas.iter().zip(&output.areas) {
            add_base_computations(&mut tree, area.name, &values.computations);
            add_boundary_lines(&mut tree, area.name, &values.boundaries).unwrap();
            fast_unsteady_2d::model::add_area_bridges(
                &mut tree,
                &values.bridges,
                &dss,
                model.output_seconds,
            )
            .unwrap();
            add_area_summary(&mut tree, area.name, values.summary.as_ref().unwrap()).unwrap();
            add_dss_hydrograph_computations(&mut tree, area.name, &values.hydrograph_computations);
        }
        let core_count = bundle
            .summary
            .plan_parameters
            .get("2D Cores (per mesh)")
            .and_then(|value| match value {
                fast_unsteady_bundle::hdf::Value::Ints(values) => values.iter().copied().max(),
                value => value.as_i64(),
            })
            .and_then(|n| i32::try_from(n).ok())
            .unwrap_or(1);
        let volume: Vec<_> = areas
            .iter()
            .zip(&output.areas)
            .map(|(area, values)| (area.name, values.volume_accounting))
            .collect();
        add_run_summary(&mut tree, core_count, &volume);
        let iterations: Vec<_> = areas
            .iter()
            .zip(&output.areas)
            .map(|(area, values)| AreaIterations {
                name: area.name,
                steps: &values.iterations,
            })
            .collect();
        add_iterations(
            &mut tree,
            &iterations,
            (model.output_seconds / model.base_step_seconds()) as usize,
            (dss.hydrograph_seconds / model.base_step_seconds()) as usize,
        )
        .unwrap();
        let io_start = std::time::Instant::now();
        let mut image =
            fast_unsteady_h5::image::read_image_passthrough(&bundle.summary.hdf, &["Results"])
                .unwrap();
        tree.apply(&mut image);
        fast_unsteady_h5::write_new(&image, Path::new(&path)).unwrap();
        eprintln!(
            "io phases: image read, apply, encode and write {:.3} s",
            io_start.elapsed().as_secs_f64()
        );
        let written = H5::open(Path::new(&path)).unwrap();
        let root = "Results/Unsteady/Output/Output Blocks";
        if let Some(oracle) = &oracle {
            for block in [
                "Base Output/Unsteady Time Series",
                "Computation Block/Global",
                "DSS Hydrograph Output/Unsteady Time Series",
                "DSS Profile Output/Unsteady Time Series",
            ] {
                let dataset = format!("{root}/{block}/Time");
                let (_, expected) = oracle.f64_array(&dataset).unwrap();
                let (_, actual) = written.f64_array(&dataset).unwrap();
                assert!(expected.len() >= actual.len(), "{dataset} length");
                for (row, (expected, actual)) in expected.iter().zip(&actual).enumerate() {
                    assert_eq!(expected.to_bits(), actual.to_bits(), "{dataset} row {row}");
                }
            }
        }
        for (area, values) in model.geometry.areas.iter().zip(&output.areas) {
            let (_, reread) = written
                .f32_array(&format!("{TS}/{}/Water Surface", area.name))
                .unwrap();
            assert_eq!(reread, values.water_surface);
        }
    }
}
