//! Compare the coupled river and dry mesh on the retained Muncie baselines.

#![cfg(feature = "mkl-link")]

use fast_unsteady_2d::{dw::mkl_solver, model::LateralCoupledModel};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use std::{path::PathBuf, time::Instant};

fn write_comparison(
    label: &str,
    bundle: &Bundle,
    model: &LateralCoupledModel,
    output: &fast_unsteady_2d::model::LateralCoupledOutput,
    seconds: f64,
) {
    let Some(dir) = std::env::var_os("FAST_UNSTEADY_MUNCIE_OUTPUT_DIR").map(PathBuf::from) else {
        return;
    };
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{label}.hdf"));
    let tree = model
        .fixed_step_result_tree(bundle, output, seconds)
        .unwrap();
    let io_start = std::time::Instant::now();
    let mut image =
        fast_unsteady_h5::image::read_image_passthrough(&bundle.summary.hdf, &["Results"]).unwrap();
    tree.apply(&mut image);
    fast_unsteady_h5::write_new(&image, &path).unwrap();
    eprintln!(
        "io phases: image read, apply, encode and write {:.3} s",
        io_start.elapsed().as_secs_f64()
    );
    let file = H5::open(&path).unwrap();
    let base = fast_unsteady_results::BASE_TS;
    assert_eq!(
        file.f32_array(&format!("{base}/Cross Sections/Water Surface"))
            .unwrap()
            .1,
        output.river.wse
    );
    let area = &model.mesh.geometry.areas[0].name;
    assert_eq!(
        file.f32_array(&format!("{base}/2D Flow Areas/{area}/Water Surface"))
            .unwrap()
            .1,
        output.mesh.areas[0].water_surface
    );
}

fn threads() -> usize {
    std::env::var("FAST_UNSTEADY_DW_TRIAL_THREADS").map_or(1, |value| value.parse().unwrap())
}

#[test]
fn muncie_p03_p04_breach_disabled() {
    fast_unsteady_2d::par::force_parallel(
        std::env::var_os("FAST_UNSTEADY_2D_FORCE_PARALLEL").is_some(),
    );
    let Some(root) = std::env::var_os("FAST_UNSTEADY_MUNCIE_CASES").map(PathBuf::from) else {
        eprintln!("skipping Muncie coupling oracle: set FAST_UNSTEADY_MUNCIE_CASES");
        return;
    };
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    let base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    for plan in ["03", "04"] {
        let case = root.join(format!("MU{plan}"));
        let bundle = Bundle::open(&case.join(format!("pre/Muncie.p{plan}.tmp.hdf")), None).unwrap();
        let native = H5::open(&case.join(format!("c1/Muncie.p{plan}.hdf"))).unwrap();
        let model = LateralCoupledModel::read(&bundle).unwrap();
        assert_eq!(model.river.mesh_laterals.len(), 2);
        assert_eq!(model.river.params.warmup_steps, 20);
        let (_, native_start) = native
            .f32_array("Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections/Starting Differences WSE")
            .unwrap();
        let sections = model.river.ic.z.len();
        assert_eq!(
            model.river.ic.z,
            native_start[..sections],
            "Muncie p{plan} computed starting stages"
        );
        let started = Instant::now();
        let output = model.run_with_threads(mkl_solver, threads()).unwrap();
        let seconds = started.elapsed().as_secs_f64();
        write_comparison(
            &format!("Muncie.p{plan}"),
            &bundle,
            &model,
            &output,
            seconds,
        );
        assert_eq!(output.transfers.len(), 289);
        assert!(
            output
                .transfers
                .iter()
                .flatten()
                .flatten()
                .all(|&q| q == 0.0)
        );
        let area = &output.mesh.areas[0];
        for (path, actual, limit) in [
            (
                "Cross Sections/Water Surface",
                output.river.wse.as_slice(),
                0.0001,
            ),
            ("Cross Sections/Flow", output.river.flow.as_slice(), 1.0),
            (
                "2D Flow Areas/2D Interior Area/Water Surface",
                area.water_surface.as_slice(),
                0.0,
            ),
            (
                "2D Flow Areas/2D Interior Area/Face Velocity",
                area.face_velocity.as_slice(),
                0.0,
            ),
        ] {
            let (_, expected) = native.f32_array(&format!("{base}/{path}")).unwrap();
            assert_eq!(expected.len(), actual.len(), "Muncie p{plan} {path}");
            let peak = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            let exact = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() == b.to_bits())
                .count();
            eprintln!(
                "Muncie p{plan} {path}: {exact}/{} bitwise, max difference {peak}",
                actual.len()
            );
            assert!(
                peak <= limit,
                "Muncie p{plan} {path}: {peak} exceeds {limit}"
            );
        }
        eprintln!("Muncie p{plan} coupled one-core span: {seconds:.3} s");
    }
}

#[test]
fn muncie_p03_active_exchange() {
    fast_unsteady_2d::par::force_parallel(
        std::env::var_os("FAST_UNSTEADY_2D_FORCE_PARALLEL").is_some(),
    );
    let Some(case) = std::env::var_os("FAST_UNSTEADY_MUNCIE_ACTIVE").map(PathBuf::from) else {
        eprintln!("skipping active Muncie coupling oracle: set FAST_UNSTEADY_MUNCIE_ACTIVE");
        return;
    };
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    let bundle = Bundle::open(&case.join("pre/Muncie.p03.tmp.hdf"), None).unwrap();
    let native = H5::open(&case.join("c1/Muncie.p03.hdf")).unwrap();
    let model = LateralCoupledModel::read(&bundle).unwrap();
    let started = Instant::now();
    let output = model.run_with_threads(mkl_solver, threads()).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    write_comparison("Muncie-active.p03", &bundle, &model, &output, seconds);
    let base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    for (i, weir) in model.river.mesh_laterals.iter().enumerate() {
        let (_, expected) = native
            .f32_array(&format!(
                "{base}/Lateral Structures/{}/Structure Variables",
                weir.name
            ))
            .unwrap();
        assert_eq!(expected.len(), output.transfers.len() * 8);
        let expected = expected.as_chunks::<8>().0.iter().map(|row| row[0]);
        let actual = output
            .transfers
            .iter()
            .map(|row| row[i].iter().sum::<f32>());
        if let Some((row, discharge)) = expected.clone().enumerate().find(|&(_, flow)| flow > 0.0) {
            assert_eq!(
                actual.clone().nth(row).unwrap().to_bits(),
                discharge.to_bits(),
                "{} first saved positive exchange at row {row}",
                weir.name
            );
        }
        let error = actual
            .clone()
            .zip(expected.clone())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let peak_expected = expected.map(f32::abs).fold(0.0, f32::max);
        eprintln!(
            "{}: native peak {:.6} cfs, Rust peak {:.6} cfs, maximum transfer difference {:.6} cfs",
            weir.name,
            peak_expected,
            actual.map(f32::abs).fold(0.0, f32::max),
            error
        );
        // Round 11: every saved structure transfer matches native bitwise.
        assert_eq!(error, 0.0, "{} saved structure transfer", weir.name);
    }
    let area = &output.mesh.areas[0];
    let (_, expected) = native
        .f32_array(&format!(
            "{base}/2D Flow Areas/2D Interior Area/Water Surface"
        ))
        .unwrap();
    assert_eq!(expected.len(), area.water_surface.len());
    let physical = model.mesh.geometry.areas[0].mesh.physical_cell_count;
    let peak = area
        .water_surface
        .chunks_exact(area.cell_count)
        .zip(expected.chunks_exact(area.cell_count))
        .flat_map(|(a, b)| {
            a[..physical]
                .iter()
                .zip(&b[..physical])
                .map(|(a, b)| (a - b).abs())
        })
        .fold(0.0, f32::max);
    assert!(
        output
            .transfers
            .iter()
            .flatten()
            .flatten()
            .any(|&q| q > 0.0)
    );
    assert!(area.volume_accounting.flux_in > 0.0);
    // Physical mesh stages first differ by one float32 step near 934 ft at Base row 264.
    assert!(peak <= 6.2e-5, "physical mesh WSE difference {peak} ft");
    eprintln!(
        "Muncie p03 active: {seconds:.3} s, physical mesh max WSE delta {peak} ft, mesh inflow {} acre-ft",
        area.volume_accounting.flux_in
    );
}

#[test]
fn muncie_p03_iterative_exchange() {
    fast_unsteady_2d::par::force_parallel(
        std::env::var_os("FAST_UNSTEADY_2D_FORCE_PARALLEL").is_some(),
    );
    let Some(case) = std::env::var_os("FAST_UNSTEADY_MUNCIE_ITERATIVE").map(PathBuf::from) else {
        eprintln!("skipping iterative Muncie coupling oracle: set FAST_UNSTEADY_MUNCIE_ITERATIVE");
        return;
    };
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    for (variant, source, native_dir) in [("MU03i3", "pre", "c1"), ("MU03i3Tight", "source", "out")]
    {
        let case = case.join(variant);
        let bundle = Bundle::open(&case.join(source).join("Muncie.p03.tmp.hdf"), None).unwrap();
        let model = LateralCoupledModel::read(&bundle).unwrap();
        let started = Instant::now();
        let output = model.run_with_threads(mkl_solver, threads()).unwrap();
        assert_eq!(output.coupling_retries.len(), model.river.steps);
        let mut counts = [0; 4];
        for &retry in &output.coupling_retries {
            counts[retry as usize] += 1;
        }
        let first = output
            .coupling_retries
            .iter()
            .position(|&count| count != 0)
            .map(|i| i + 1);
        let native = H5::open(&case.join(native_dir).join("Muncie.p03.hdf")).unwrap();
        let base = fast_unsteady_results::BASE_TS;
        let data = &output.mesh.areas[0].water_surface;
        let (_, expected) = native
            .f32_array(&format!(
                "{base}/2D Flow Areas/2D Interior Area/Water Surface"
            ))
            .unwrap();
        assert_eq!(data.len(), expected.len());
        let max_wse = data
            .iter()
            .zip(expected)
            .map(|(&z, native)| (z - native).abs())
            .fold(0.0, f32::max);
        eprintln!(
            "{variant}: retries {counts:?}, first retry at main step {first:?}, WSE error {max_wse:.8} ft"
        );
        write_comparison(
            variant,
            &bundle,
            &model,
            &output,
            started.elapsed().as_secs_f64(),
        );
        if variant == "MU03i3Tight" {
            assert_eq!(first, Some(4519), "first retry in the native Linux trace");
            // Native Last Iteration totals 8,640 + 12,096 on both Windows 7.0.2 and Linux 7.0.1.
            let sweeps: u32 = output.coupling_retries.iter().sum();
            assert_eq!(sweeps, 12_096, "native discarded-sweep count");
        }
    }
}
