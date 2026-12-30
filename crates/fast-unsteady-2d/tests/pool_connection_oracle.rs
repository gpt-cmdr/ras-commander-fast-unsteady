//! Exercise the gated storage-to-2D route against the native no-breach BaldEagle result.

#![cfg(feature = "faer")]

use fast_unsteady_2d::{dw, model::Model};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_results::twod::DssIntervals;
use std::path::Path;
use std::time::Instant;

#[test]
fn bald_eagle_p19_no_breach() {
    fast_unsteady_2d::par::force_parallel(
        std::env::var_os("FAST_UNSTEADY_2D_FORCE_PARALLEL").is_some(),
    );
    let (Some(bundle), Some(native)) = (
        std::env::var_os("FAST_UNSTEADY_BE19_STORAGE_BUNDLE"),
        std::env::var_os("FAST_UNSTEADY_BE19_STORAGE_NATIVE"),
    ) else {
        eprintln!("skipping p19 routing oracle: set both FAST_UNSTEADY_BE19_STORAGE_* paths");
        return;
    };
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    let bundle = Bundle::open(Path::new(&bundle), None).unwrap();
    let native = H5::open(Path::new(&native)).unwrap();
    let mut model = Model::read(&bundle).unwrap();
    if let Ok(hours) = std::env::var("FAST_UNSTEADY_BE19_STORAGE_HOURS") {
        model.end = model
            .end
            .min(model.start + hours.parse::<i64>().unwrap() * 3600);
    }
    let solver = match std::env::var("FAST_UNSTEADY_DW_TRIAL_BACKEND").as_deref() {
        #[cfg(feature = "mkl-link")]
        Ok("mkl") => dw::mkl_solver,
        Ok("faer") | Err(std::env::VarError::NotPresent) => dw::faer_solver,
        other => panic!("unsupported p19 oracle backend {other:?}"),
    };
    let start = Instant::now();
    let dss = DssIntervals::read(&bundle, model.base_step_seconds()).unwrap();
    let threads = std::env::var("FAST_UNSTEADY_DW_TRIAL_THREADS")
        .map_or(Ok(1), |value| value.parse())
        .unwrap();
    let out = model
        .run_fixed_step_outputs_with_threads(solver, dss.hydrograph_seconds, threads)
        .unwrap();
    let seconds = start.elapsed().as_secs_f64();
    eprint!("{}", fast_unsteady_2d::prof::report());
    if let Some(path) = std::env::var_os("FAST_UNSTEADY_BE19_STORAGE_OUT") {
        let tree = model.fixed_step_result_tree(&bundle, &out).unwrap();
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
    }
    assert_eq!(out.storage_connection.len(), out.times.len());
    let base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let group = format!("{base}/SA 2D Area Conn/Dam");
    let (_, native_gate) = native
        .f32_array(&format!("{group}/Gate Groups/Gate #1"))
        .unwrap();
    let (_, native_storage) = native
        .f32_array(&format!("{base}/Storage Areas/Water Surface"))
        .unwrap();
    let (_, native_structure) = native
        .f32_array(&format!("{group}/Structure Variables"))
        .unwrap();
    let (_, native_stages) = native
        .f32_array(&format!("{base}/2D Flow Areas/BaldEagleCr/Water Surface"))
        .unwrap();
    let (_, native_days) = native.f64_array(&format!("{base}/Time")).unwrap();
    let mut pool_error = 0.0_f32;
    let mut gate_error = 0.0_f32;
    let mut weir_error = 0.0_f32;
    let mut peak_gate = 0.0_f32;
    let mut peak_weir = 0.0_f32;
    for (i, (sample, &time)) in out.storage_connection.iter().zip(&out.times).enumerate() {
        assert_eq!(
            time - model.start,
            (native_days[i] * 86400.0).round() as i64
        );
        assert!(sample.gate_cfs.is_finite() && sample.gate_cfs > 0.0);
        assert!(sample.inflow_cfs.is_finite() && sample.inflow_cfs > 0.0);
        assert_eq!(
            sample.opening_ft.to_bits(),
            native_gate[6 * i + 1].to_bits()
        );
        pool_error = pool_error.max((sample.pool_stage_ft - native_storage[i]).abs());
        gate_error = gate_error.max((sample.gate_cfs - native_gate[6 * i]).abs());
        weir_error = weir_error.max((sample.weir_cfs - native_structure[5 * i + 1]).abs());
        peak_gate = peak_gate.max(native_gate[6 * i].abs());
        peak_weir = peak_weir.max(native_structure[5 * i + 1].abs());
    }
    assert!(pool_error <= 0.01, "pool stage difference {pool_error} ft");
    assert!(
        gate_error <= 0.001 * peak_gate,
        "gate flow difference {gate_error} cfs"
    );
    assert!(
        weir_error <= 0.001 * peak_weir,
        "spillway flow difference {weir_error} cfs"
    );
    if std::env::var_os("FAST_UNSTEADY_BE19_STORAGE_REQUIRE_BITWISE_GATE").is_some() {
        let hydrograph =
            "Results/Unsteady/Output/Output Blocks/DSS Hydrograph Output/Unsteady Time Series";
        let (_, expected) = native
            .f32_array(&format!(
                "{hydrograph}/SA 2D Area Conn/Dam/Gate Groups/Gate #1"
            ))
            .unwrap();
        let stride = (dss.hydrograph_seconds / model.base_step_seconds()) as usize;
        let samples = &out.pool_results.as_ref().unwrap().samples;
        let pairs = samples
            .iter()
            .step_by(stride)
            .zip(expected.as_chunks::<6>().0);
        let prefix_rows = 2 * 3600 / dss.hydrograph_seconds as usize + 1;
        assert!(
            pairs
                .clone()
                .take(prefix_rows)
                .all(|(actual, expected)| actual.gate[0].to_bits() == expected[0].to_bits())
        );
        let compared = pairs.clone().count();
        let exact = pairs
            .filter(|(actual, expected)| actual.gate[0].to_bits() == expected[0].to_bits())
            .count();
        eprintln!("p19 DSS gate discharge bitwise: {exact}/{compared}");
        assert_eq!(gate_error, 0.0);
        assert_eq!(pool_error, 0.0);
    }
    let area = &out.areas[0];
    if std::env::var("FAST_UNSTEADY_DW_TRIAL_BACKEND").as_deref() == Ok("mkl") {
        for (block, interval) in [
            ("Base Output", model.output_seconds),
            ("DSS Hydrograph Output", dss.hydrograph_seconds),
        ] {
            let (_, native_active) = native
                .f32_array(&format!(
                    "Results/Unsteady/Output/Output Blocks/{block}/Unsteady Time Series/2D Flow Areas/BaldEagleCr/Computations/Percent Active Cells"
                ))
                .unwrap();
            let stride = (interval / model.base_step_seconds()) as usize;
            let actual = area.iterations.iter().step_by(stride);
            assert!(native_active.len() >= actual.len());
            for (row, (actual, expected)) in actual.zip(native_active).enumerate() {
                assert_eq!(
                    actual.percent_active.to_bits(),
                    expected.to_bits(),
                    "{block} active domain row {row}"
                );
            }
        }
    }
    let mesh = &model.geometry.areas[0].mesh;
    let (_, native_velocity) = native
        .f32_array(&format!("{base}/2D Flow Areas/BaldEagleCr/Face Velocity"))
        .unwrap();
    for face in [7255, 7260, 7303] {
        let observed = area
            .face_velocity
            .iter()
            .skip(face)
            .step_by(area.face_count);
        let expected = native_velocity.iter().skip(face).step_by(area.face_count);
        let max_error = observed
            .clone()
            .zip(expected.clone())
            .map(|(actual, native)| (actual - native).abs())
            .fold(0.0, f32::max);
        let peak = observed.map(|value| value.abs()).fold(0.0, f32::max);
        let native_peak = expected.map(|value| value.abs()).fold(0.0, f32::max);
        eprintln!(
            "p19 crest face {face}: peak {peak} ft/s vs {native_peak} ft/s, max difference {max_error} ft/s"
        );
        assert!(
            peak <= 3.0 * native_peak,
            "p19 shallow-crest velocity at face {face}"
        );
    }
    let count = mesh.physical_cell_count;
    assert_eq!(area.water_surface.len(), out.times.len() * area.cell_count);
    assert!(native_stages.len() >= area.water_surface.len());
    let mut worst = (0.0_f32, 0, 0, 0.0, 0.0);
    let mut stage_bitwise_count = 0;
    let mut first_stage_difference = None;
    let mut first_wetting_front_error = 0.0_f32;
    let mut early_wet_dry_differences = 0;
    let mut wet_dry_differences = 0;
    for (row, (actual, native)) in area
        .water_surface
        .chunks_exact(area.cell_count)
        .zip(native_stages.chunks_exact(area.cell_count))
        .enumerate()
    {
        let mut row_error = 0.0_f32;
        let mut row_wet_dry_differences = 0;
        for (cell, (&a, &b)) in actual[..count].iter().zip(&native[..count]).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            stage_bitwise_count += usize::from(a.to_bits() == b.to_bits());
            let error = (a - b).abs();
            if a.to_bits() != b.to_bits() {
                first_stage_difference.get_or_insert((row, cell, a, b));
            }
            row_error = row_error.max(error);
            let invert = mesh.cells[cell].minimum_elevation;
            row_wet_dry_differences += usize::from((a > invert) != (b > invert));
            if error > worst.0 {
                worst = (error, row, cell, a, b);
            }
        }
        wet_dry_differences += row_wet_dry_differences;
        if out.times[row] - model.start <= 12 * 3600 {
            early_wet_dry_differences += row_wet_dry_differences;
            first_wetting_front_error = first_wetting_front_error.max(row_error);
        }
        if row == 0 || row == 1 || row + 1 == native_days.len() || row % 72 == 0 {
            eprintln!("p19 row {row}: WSE max delta {row_error} ft");
        }
    }
    assert!(first_wetting_front_error <= 0.01);
    assert_eq!(early_wet_dry_differences, 0);
    let (stage_error, row, cell, actual, expected) = worst;
    if let Some((row, cell, actual, expected)) = first_stage_difference {
        eprintln!(
            "p19 first physical WSE difference: row {row}, cell {cell}: {actual} vs {expected} ft"
        );
    }
    eprintln!(
        "p19 physical WSE bitwise: {stage_bitwise_count}/{}; peak delta at row {row}, cell {cell}: {actual} vs {expected} ft",
        out.times.len() * count,
    );
    eprintln!(
        "p19 first 12 hours: peak WSE delta {first_wetting_front_error} ft. Full run wet/dry disagreements: {wet_dry_differences}"
    );
    eprintln!(
        "p19 {} accepted steps in {seconds:.3} s, pool delta {pool_error} ft, gate delta {gate_error} cfs, weir delta {weir_error} cfs, physical WSE delta {stage_error} ft",
        out.computation_times.len() - 1,
    );
    if std::env::var_os("FAST_UNSTEADY_BE19_STORAGE_REQUIRE_L2").is_some() {
        assert!(pool_error <= 0.01 && stage_error <= 0.01);
        assert_eq!(wet_dry_differences, 0);
    }
}
