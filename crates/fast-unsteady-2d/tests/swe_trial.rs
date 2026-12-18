//! Whole-plan SWE-ELM result qualification on the Chippewa pre-solve bundle.

#![cfg(feature = "faer")]

use fast_unsteady_2d::swe_elm::model::fixed_step_results_with_threads;
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_linalg::LinearSolver;
use std::path::Path;

const SERIES: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Perimeter 1";

fn threads() -> usize {
    std::env::var("FAST_UNSTEADY_SWE_THREADS").map_or(1, |value| value.parse().unwrap())
}

#[test]
fn chippewa_swe_writes_the_complete_plan() {
    fast_unsteady_2d::par::force_parallel(
        std::env::var_os("FAST_UNSTEADY_2D_FORCE_PARALLEL").is_some(),
    );
    let (Some(bundle), Some(native), Some(output)) = (
        std::env::var_os("FAST_UNSTEADY_SWE_TRIAL_BUNDLE"),
        std::env::var_os("FAST_UNSTEADY_SWE_TRIAL_NATIVE"),
        std::env::var_os("FAST_UNSTEADY_SWE_TRIAL_OUT"),
    ) else {
        eprintln!("set FAST_UNSTEADY_SWE_TRIAL_BUNDLE, _NATIVE and _OUT to run the SWE plan gate");
        return;
    };
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    let bundle = Bundle::open(Path::new(&bundle), None).unwrap();
    let native = H5::open(Path::new(&native)).unwrap();
    let backend = std::env::var("FAST_UNSTEADY_SWE_TRIAL_BACKEND");
    let solver = |_partial| -> Box<dyn LinearSolver> {
        match backend.as_deref() {
            #[cfg(feature = "mkl-link")]
            Ok("mkl") => Box::new(fast_unsteady_linalg::pardiso::PardisoSolver::native_spd(
                _partial,
            )),
            Ok("faer") | Err(std::env::VarError::NotPresent) => fast_unsteady_2d::dw::faer_solver(),
            selection => panic!("unsupported SWE trial backend {selection:?}"),
        }
    };
    let start = std::time::Instant::now();
    let tree = fixed_step_results_with_threads(&bundle, solver, threads()).unwrap();
    eprintln!(
        "SWE plan and result collection took {:.3} s",
        start.elapsed().as_secs_f64()
    );
    eprint!("{}", fast_unsteady_2d::prof::report());
    let io_start = std::time::Instant::now();
    let mut image =
        fast_unsteady_h5::image::read_image_passthrough(&bundle.summary.hdf, &["Results"]).unwrap();
    tree.apply(&mut image);
    let path = Path::new(&output);
    fast_unsteady_h5::write_new(&image, path).unwrap();
    eprintln!(
        "io phases: image read, apply, encode and write {:.3} s",
        io_start.elapsed().as_secs_f64()
    );
    let output = H5::open(path).unwrap();
    let mut wse_error = 0.0;
    for name in ["Water Surface", "Face Velocity"] {
        let address = format!("{SERIES}/{name}");
        let (expected_shape, expected) = native.f32_array(&address).unwrap();
        let (actual_shape, actual) = output.f32_array(&address).unwrap();
        assert_eq!(actual_shape, expected_shape);
        let count = actual.len();
        let bitwise = actual
            .iter()
            .zip(&expected)
            .filter(|(actual, expected)| actual.to_bits() == expected.to_bits())
            .count();
        assert!(actual.iter().chain(&expected).all(|v| v.is_finite()));
        let maximum = actual
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0, f32::max);
        eprintln!("{name} {bitwise}/{count} bitwise, maximum absolute difference {maximum}");
        if backend.as_deref() == Ok("mkl") {
            assert_eq!(bitwise, count, "{name}");
        }
        if name == "Water Surface" {
            wse_error = maximum;
        }
    }
    if backend.as_deref() != Ok("mkl") {
        assert!(wse_error <= 0.01, "SWE L2 WSE difference {wse_error} ft");
    }
}
