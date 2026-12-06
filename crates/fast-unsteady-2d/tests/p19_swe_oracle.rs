//! Compare the SWE-ELM storage connection with a one-core native p19 baseline.

#![cfg(feature = "mkl-link")]

use fast_unsteady_2d::swe_elm::model::fixed_step_results_with_threads;
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_linalg::pardiso::PardisoSolver;
use std::path::Path;
use std::time::Instant;

#[test]
fn bald_eagle_p19_swe_no_breach() {
    fast_unsteady_2d::par::force_parallel(
        std::env::var_os("FAST_UNSTEADY_2D_FORCE_PARALLEL").is_some(),
    );
    let (Some(bundle), Some(native), Some(destination)) = (
        std::env::var_os("FAST_UNSTEADY_BE19_SWE_BUNDLE"),
        std::env::var_os("FAST_UNSTEADY_BE19_SWE_NATIVE"),
        std::env::var_os("FAST_UNSTEADY_BE19_SWE_OUT"),
    ) else {
        eprintln!("set FAST_UNSTEADY_BE19_SWE_BUNDLE, _NATIVE and _OUT");
        return;
    };
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    let bundle = Bundle::open(Path::new(&bundle), None).unwrap();
    let native = H5::open(Path::new(&native)).unwrap();
    let start = Instant::now();
    let threads =
        std::env::var("FAST_UNSTEADY_SWE_THREADS").map_or(1, |value| value.parse().unwrap());
    let tree = fixed_step_results_with_threads(
        &bundle,
        |partial| Box::new(PardisoSolver::native_spd(partial)),
        threads,
    )
    .unwrap();
    eprintln!(
        "BaldEagle p19 SWE-ELM solve and result collection: {:.3} s",
        start.elapsed().as_secs_f64()
    );
    eprint!("{}", fast_unsteady_2d::prof::report());
    let io_start = std::time::Instant::now();
    let mut image =
        fast_unsteady_h5::image::read_image_passthrough(&bundle.summary.hdf, &["Results"]).unwrap();
    tree.apply(&mut image);
    let path = Path::new(&destination);
    fast_unsteady_h5::write_new(&image, path).unwrap();
    eprintln!(
        "io phases: image read, apply, encode and write {:.3} s",
        io_start.elapsed().as_secs_f64()
    );
    let output = H5::open(path).unwrap();
    let base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let series = format!("{base}/2D Flow Areas/BaldEagleCr");
    let structure = format!("{base}/SA 2D Area Conn/Dam");
    let (_, days) = native.f64_array(&format!("{base}/Time")).unwrap();
    let (_, actual_days) = output.f64_array(&format!("{base}/Time")).unwrap();
    assert_eq!(actual_days, days);
    let (_, bed) = native
        .f32_array("Geometry/2D Flow Areas/BaldEagleCr/Cells Minimum Elevation")
        .unwrap();
    let cells = bundle
        .h5
        .compound_number("Geometry/2D Flow Areas/Attributes", "Cell Count")
        .unwrap()[0] as usize;

    let (shape, stage) = output
        .f32_array(&format!("{series}/Water Surface"))
        .unwrap();
    let (native_shape, native_stage) = native
        .f32_array(&format!("{series}/Water Surface"))
        .unwrap();
    assert_eq!(shape, native_shape);
    let mut wet_dry = 0;
    for (i, (actual, expected)) in stage
        .chunks_exact(shape[1] as usize)
        .zip(native_stage.chunks_exact(shape[1] as usize))
        .enumerate()
    {
        let count = actual[..cells]
            .iter()
            .zip(&expected[..cells])
            .zip(&bed)
            .filter(|((a, b), bottom)| (*a > *bottom) != (*b > *bottom))
            .count();
        wet_dry += count;
        if i < 2 {
            eprintln!("Row {i}: {count} physical wet/dry differences");
        }
    }
    eprintln!("{wet_dry} total physical wet/dry differences");
    let mut bitwise = true;
    for (name, path, selected_column) in [
        ("WSE (ft)", format!("{series}/Water Surface"), None),
        (
            "Face velocity (ft/s)",
            format!("{series}/Face Velocity"),
            None,
        ),
        (
            "Pool stage (ft)",
            format!("{base}/Storage Areas/Water Surface"),
            None,
        ),
        (
            "Gate flow (cfs)",
            format!("{structure}/Gate Groups/Gate #1"),
            Some(0),
        ),
        (
            "Gate opening (ft)",
            format!("{structure}/Gate Groups/Gate #1"),
            Some(1),
        ),
        (
            "Weir flow (cfs)",
            format!("{structure}/Structure Variables"),
            Some(1),
        ),
    ] {
        let (shape, actual) = output.f32_array(&path).unwrap();
        let (expected_shape, expected) = native.f32_array(&path).unwrap();
        assert_eq!(shape, expected_shape, "{path}");
        if let Some(column) = selected_column {
            let values = |v: &[f32]| {
                v.chunks_exact(shape[1] as usize)
                    .map(|row| row[column])
                    .collect::<Vec<_>>()
            };
            bitwise &= compare(name, &values(&actual), &values(&expected));
        } else {
            bitwise &= compare(name, &actual, &expected);
        }
    }
    if std::env::var_os("FAST_UNSTEADY_BE19_SWE_REQUIRE_BITWISE").is_some() {
        assert!(bitwise);
    }
}

fn compare(name: &str, actual: &[f32], native: &[f32]) -> bool {
    assert_eq!(actual.len(), native.len(), "{name}");
    let (mut bitwise, mut first, mut worst) = (0, None, (0.0_f32, 0));
    for (i, (&a, &b)) in actual.iter().zip(native).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "{name}, index {i}");
        if a.to_bits() == b.to_bits() {
            bitwise += 1;
        } else {
            first.get_or_insert(i);
        }
        let delta = (a - b).abs();
        if delta > worst.0 {
            worst = (delta, i);
        }
    }
    eprintln!(
        "{name}: {bitwise}/{} bitwise, first differing index {first:?}, maximum delta {} at {}",
        actual.len(),
        worst.0,
        worst.1
    );
    bitwise == actual.len()
}
