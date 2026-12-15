//! Full-run L1 gate: the engine's water surface, flow, velocity, iteration-summary and
//! volume-accounting output against native HEC-RAS 7.0.2 results of the same plan (1 core), bit
//! for bit, both with the initial stages computed from the bundle and with the native initial
//! stages as an oracle. The computed initial stages themselves are checked against native
//! `Starting Differences WSE` row 0. Needs (else skipped) `FAST_UNSTEADY_<CASE>_BUNDLE` (pre-solve bundle) and
//! `FAST_UNSTEADY_<CASE>_ORACLE` (native plan HDF) for CASE in JH, 3R, and for the energy-option
//! junction plans JH03 (JunctionHydraulics p03) and J03L (p03 with junction lengths 260/120).
//!
//! Derived variants (friction methods, theta, stage-hydrograph and rating-curve boundaries) run
//! when `FAST_UNSTEADY_VARIANT_ROOT` holds `bundles/<name>/*.tmp.hdf` and
//! `runs/<name>/n1/*.p04.hdf` (the layout `bcvariants.py` writes on the validation host), with computed and
//! with oracle initial stages. The geometric-mean variant gates L1 with
//! `FAST_UNSTEADY_INTEL_LIBM` and the L2 WSE tolerance with the default Rust backend.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_fd1d::engine::Engine;
use fast_unsteady_fd1d::libm::{self, PowfSource};
use fast_unsteady_fd1d::model::Model;
use std::path::PathBuf;

const TS: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Cross Sections";

fn env(k: &str) -> Option<PathBuf> {
    std::env::var_os(k)
        .map(PathBuf::from)
        .filter(|p| p.exists())
}

fn bitwise(name: &str, native: &[f32], ours: &[f32]) {
    assert_eq!(native.len(), ours.len(), "{name}: length");
    let bad = native
        .iter()
        .zip(ours)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    if let Some(k) = bad {
        panic!(
            "{name}: first difference at element {k}: native {:e}, ours {:e}",
            native[k], ours[k]
        );
    }
}

fn case(tag: &str) {
    let (Some(bp), Some(op)) = (
        env(&format!("FAST_UNSTEADY_{tag}_BUNDLE")),
        env(&format!("FAST_UNSTEADY_{tag}_ORACLE")),
    ) else {
        eprintln!("{tag}: skipped (bundle or oracle not available)");
        return;
    };
    run_case(tag, &bp, &op);
}

fn run_case(tag: &str, bp: &std::path::Path, op: &std::path::Path) {
    let l2_friction = tag == "JH_fs3" && libm::source() == PowfSource::Rust;
    let bundle = Bundle::open(bp, None).unwrap();
    let h = H5::open(op).unwrap();
    let n = bundle.summary.cross_sections as usize;
    let (_, sd) = h
        .f32_array(&format!("{SUMMARY}/Starting Differences WSE"))
        .unwrap();
    for (label, oracle) in [("computed IC", None), ("oracle IC", Some(op))] {
        let m = Model::from_bundle(&bundle, oracle).unwrap();
        bitwise(&format!("{tag} {label} initial stages"), &sd[..n], &m.ic.z);
        let out = Engine::new(&m).run().unwrap();
        if l2_friction {
            let (_, native) = h.f32_array(&format!("{TS}/Water Surface")).unwrap();
            assert_eq!(native.len(), out.wse.len(), "{tag} {label} WSE length");
            let mut max_delta_ft = 0.0_f64;
            for (&native, &rust) in native.iter().zip(&out.wse) {
                assert!(native.is_finite() && rust.is_finite(), "{tag} {label} WSE");
                max_delta_ft = max_delta_ft.max((f64::from(native) - f64::from(rust)).abs());
            }
            assert!(
                max_delta_ft <= 0.01,
                "{tag} {label} max WSE delta {max_delta_ft} ft"
            );
            eprintln!("{tag} {label}: L2 max WSE delta {max_delta_ft} ft (Rust sqrt)");
            continue;
        }
        let attrs = h.attrs("Results/Unsteady/Summary").unwrap();
        let fast_unsteady_bundle::hdf::Value::Float(max_wsel_error) = attrs["Maximum WSEL Error"]
        else {
            panic!("{tag} {label} Maximum WSEL Error is not a float");
        };
        bitwise(
            &format!("{tag} {label} Maximum WSEL Error"),
            &[max_wsel_error as f32],
            &[out.max_zerr],
        );
        for (name, ours) in [
            ("Water Surface", &out.wse),
            ("Flow", &out.flow),
            ("Velocity Channel", &out.vch),
            ("Velocity Total", &out.vtot),
        ] {
            let (_, native) = h.f32_array(&format!("{TS}/{name}")).unwrap();
            bitwise(&format!("{tag} {label} {name}"), &native, ours);
        }
        for (name, ours) in [
            ("Maximum Velocity Flow Distribution", &out.fd_max),
            ("Minimum Velocity Flow Distribution", &out.fd_min),
        ] {
            if !ours.is_empty() {
                let (_, native) = h.f32_array(&format!("{SUMMARY}/{name}")).unwrap();
                bitwise(&format!("{tag} {label} {name}"), &native, ours);
            }
        }
        if !out.flow_lateral.is_empty() {
            let (_, native) = h.f32_array(&format!("{TS}/Flow Lateral")).unwrap();
            bitwise(
                &format!("{tag} {label} Flow Lateral"),
                &native,
                &out.flow_lateral,
            );
        }

        let report = fast_unsteady_fd1d::report::values(&m, &out, 0.0);
        let root = "Results/Unsteady/Output/Output Blocks";
        for (index, block) in ["Base Output", "DSS Hydrograph Output", "DSS Profile Output"]
            .into_iter()
            .enumerate()
        {
            for connection in &report.storage_connections {
                let path = format!(
                    "{root}/{block}/Unsteady Time Series/SA 2D Area Conn/{}/Structure Variables",
                    connection.name
                );
                let (shape, native) = h.f32_array(&path).unwrap();
                let actual: Vec<_> = connection.samples[index]
                    .iter()
                    .flat_map(|row| row[..shape[1] as usize].iter().copied())
                    .collect();
                bitwise(&path, &native, &actual);
            }
        }
        let (_, last) = h.i32_array(&format!("{SUMMARY}/Last Iteration")).unwrap();
        assert_eq!(last, out.last_iteration, "{tag} {label} Last Iteration");
        let (_, maxit) = h
            .i32_array(&format!("{SUMMARY}/Maximum Iteration"))
            .unwrap();
        assert_eq!(maxit, out.max_iteration, "{tag} {label} Maximum Iteration");
        let va = fast_unsteady_fd1d::report::volume_accounting(&out);
        let at = h.attrs(VA).unwrap();
        for (k, ours) in [
            ("Error", va.error),
            ("Error Percent", va.error_percent),
            ("Total Boundary Flux of Water In", va.flux_in),
            ("Total Boundary Flux of Water Out", va.flux_out),
            ("Volume Starting", va.volume_start),
            ("Volume Ending", va.volume_end),
        ] {
            let native = match &at[k] {
                fast_unsteady_bundle::hdf::Value::Float(v) => *v as f32,
                v => panic!("{tag} {k}: {v:?}"),
            };
            bitwise(
                &format!("{tag} {label} Volume Accounting@{k}"),
                &[native],
                &[ours],
            );
        }
        let pools = h.attrs(&format!("{VA}/Volume Accounting 1D")).unwrap();
        for (k, ours) in [("SA Starting", va.sa_start), ("SA Final", va.sa_end)] {
            let native = pools[k].as_f64().unwrap() as f32;
            bitwise(k, &[native], &[ours]);
        }
        eprintln!(
            "{tag} {label}: {} output rows bitwise (initial stages, WSE, flow, velocities,              volume accounting; iteration summaries equal)",
            out.output_rows
        );
    }
}

const VA: &str = "Results/Unsteady/Summary/Volume Accounting";
const SUMMARY: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections";

#[test]
fn derived_variants_bitwise() {
    let Some(root) = env("FAST_UNSTEADY_VARIANT_ROOT") else {
        eprintln!("variants: skipped (FAST_UNSTEADY_VARIANT_ROOT not set)");
        return;
    };
    let find = |dir: PathBuf, suffix: &str| -> Option<PathBuf> {
        std::fs::read_dir(dir)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| p.to_string_lossy().ends_with(suffix))
    };
    let mut ran = 0;
    for e in std::fs::read_dir(root.join("bundles")).unwrap() {
        let dir = e.unwrap().path();
        let name = dir.file_name().unwrap().to_string_lossy().to_string();
        if name == "JH_fs3" && std::env::var_os("FAST_UNSTEADY_INTEL_LIBM").is_some() {
            assert!(
                matches!(libm::source(), PowfSource::IntelDll(_)),
                "Intel parity requested but the DLL could not be loaded"
            );
        }
        let (Some(bp), Some(op)) = (
            find(dir.clone(), ".tmp.hdf"),
            find(root.join("runs").join(&name).join("n1"), ".p04.hdf"),
        ) else {
            continue;
        };
        run_case(&name, &bp, &op);
        ran += 1;
    }
    eprintln!("variants: {ran} checked");
}

#[test]
fn junction_hydraulics_p04_bitwise() {
    case("JH");
}

#[test]
fn three_reach_p02_bitwise() {
    case("3R");
}

#[test]
fn junction_hydraulics_p03_energy_junction_bitwise() {
    case("JH03");
}

#[test]
fn junction_hydraulics_p03_lengths_260_120_bitwise() {
    case("J03L");
}

#[test]
fn ungaged_area_p03_lateral_inflows_bitwise() {
    case("LAT");
}

#[test]
fn isolated_storage_area_bitwise() {
    case("SAIN");
    isolated_storage_case("SAIN");
}

#[test]
fn isolated_elevation_volume_bitwise() {
    case("SACURVE");
    isolated_storage_case("SACURVE");
}

fn isolated_storage_case(tag: &str) {
    let (Some(bp), Some(op)) = (
        env(&format!("FAST_UNSTEADY_{tag}_BUNDLE")),
        env(&format!("FAST_UNSTEADY_{tag}_ORACLE")),
    ) else {
        eprintln!("{tag}: skipped (bundle or oracle not available)");
        return;
    };
    let bundle = Bundle::open(&bp, None).unwrap();
    let h = H5::open(&op).unwrap();
    let model = Model::from_bundle(&bundle, Some(&op)).unwrap();
    let out = Engine::new(&model).run().unwrap();
    for (name, ours) in [("Water Surface", &out.wse), ("Flow", &out.flow)] {
        let (_, native) = h.f32_array(&format!("{TS}/{name}")).unwrap();
        bitwise(name, &native, ours);
    }
    let report = fast_unsteady_fd1d::report::values(&model, &out, 0.0);
    assert_eq!(report.storage.len(), 1);
    let storage = &report.storage[0];
    let root = "Results/Unsteady/Output/Output Blocks";
    for (name, series) in [
        ("Base Output", storage.base),
        ("DSS Hydrograph Output", storage.hydrograph),
        ("DSS Profile Output", storage.profile),
    ] {
        let (shape, native) = h
            .f32_array(&format!(
                "{root}/{name}/Unsteady Time Series/Storage Areas/{}/Storage Area Variables",
                storage.name
            ))
            .unwrap();
        assert_eq!(shape, [series.len() as u64, 6]);
        bitwise(name, &native, series.as_flattened());
    }
}

#[test]
fn ungaged_area_constant_pool_and_reach_inflows_bitwise() {
    case("SALAT");
}

#[test]
fn pure_storage_area_weir_bitwise() {
    case("SACPURE");
    case("R2SACSUB");
    case("R2SACSUBREV");
    case("R2SACNEAR");
    case("R2SACREVERSE");
}

#[test]
fn ungaged_area_elevation_volume_pool_and_reach_inflows_bitwise() {
    case("SALATCURVE");
}

#[test]
fn isolated_elevation_volume_extrapolation_bitwise() {
    case("R3SAEXTRAP");
    isolated_storage_case("R3SAEXTRAP");
}

#[test]
fn standard_out_of_system_lateral_weir_bitwise() {
    case("LSWFREE");
    lateral_weir_case("LSWFREE");
}

#[test]
fn standard_lateral_weir_to_level_pool_bitwise() {
    for tag in ["LSWPOOL", "LMXFREE", "LMX", "R2LMXSLOPE"] {
        case(tag);
        lateral_weir_case(tag);
    }
}

#[test]
fn standard_lateral_weir_to_another_reach_bitwise() {
    for tag in ["LSWREACH", "LSWREACHF2", "R2LSWSUB"] {
        case(tag);
        lateral_weir_case(tag);
    }
}

#[test]
fn stock_hager_shapes_bitwise() {
    for tag in ["HAG6", "HAG7", "HAG8"] {
        case(tag);
        lateral_weir_case(tag);
    }
}

#[test]
fn submerged_hager_shapes_to_level_pool_bitwise() {
    for tag in ["R2HAGERBROAD", "R2HAGERSHARP", "R2HAGEROGEE"] {
        case(tag);
        lateral_weir_case(tag);
    }
}

fn lateral_weir_case(tag: &str) {
    let (Some(bp), Some(op)) = (
        env(&format!("FAST_UNSTEADY_{tag}_BUNDLE")),
        env(&format!("FAST_UNSTEADY_{tag}_ORACLE")),
    ) else {
        eprintln!("{tag}: skipped (bundle or oracle not available)");
        return;
    };
    let bundle = Bundle::open(&bp, None).unwrap();
    let model = Model::from_bundle(&bundle, Some(&op)).unwrap();
    let native = H5::open(&op).unwrap();
    let out = Engine::new(&model).run().unwrap();
    for (name, ours) in [
        ("Water Surface", &out.wse),
        ("Flow", &out.flow),
        ("Flow Lateral", &out.flow_lateral),
    ] {
        let (_, reference) = native.f32_array(&format!("{TS}/{name}")).unwrap();
        bitwise(name, &reference, ours);
    }
    let result = fast_unsteady_fd1d::report::values(&model, &out, 0.0);
    let weir = result.lateral_weir.unwrap();
    for (name, series) in ["Base Output", "DSS Hydrograph Output", "DSS Profile Output"]
        .into_iter()
        .zip(weir.cadences)
    {
        let root = format!(
            "Results/Unsteady/Output/Output Blocks/{name}/Unsteady Time Series/Lateral Structures/{}",
            weir.name
        );
        let (_, segments) = native
            .f32_array(&format!("{root}/HW TW Segments/Flow"))
            .unwrap();
        bitwise(name, &segments, &series.segment_flow);
        let (_, variables) = native
            .f32_array(&format!("{root}/Structure Variables"))
            .unwrap();
        bitwise(name, &variables, series.structure.as_flattened());
        let (_, weir_variables) = native.f32_array(&format!("{root}/Weir Variables")).unwrap();
        let actual = series.weir.as_flattened();
        assert_eq!(weir_variables.len(), actual.len());
        for (i, (expected, result)) in weir_variables.iter().zip(actual).enumerate() {
            assert!(
                expected.to_bits() == result.to_bits() || (expected.is_nan() && result.is_nan()),
                "{tag} {name} weir variable {i}: native {expected}, Rust {result}"
            );
        }
    }
    let accounting = native.attrs(VA).unwrap();
    for (name, actual) in [
        ("Error", result.volume.error),
        ("Error Percent", result.volume.error_percent),
        ("Total Boundary Flux of Water Out", result.volume.flux_out),
    ] {
        let expected = accounting[name].as_f64().unwrap() as f32;
        bitwise(name, &[expected], &[actual]);
    }
}

#[test]
fn two_junctions_with_three_outlets_bitwise() {
    case("NET3");
}

#[test]
fn junction_hydraulics_lpi_bitwise() {
    case("JH_LPI");
}

#[test]
fn modpuls_leveed_initial_profile_bitwise() {
    case("MODPULS06");
}

#[test]
fn modpuls_wetted_permanent_ineffective_areas_bitwise() {
    case("MODPULS_PERMANENT");
}

#[test]
fn mixed_flow_initial_profile_bitwise() {
    case("MIXED02");
}

#[test]
fn mixed_flow_through_junctions_bitwise() {
    case("MIXED_JUNCTION");
    case("MIXED_CONFLUENCE");
}

#[test]
fn modpuls_right_permanent_area_and_levee_overlap_bitwise() {
    case("MODPULS_PERMANENT_RIGHT");
    case("MODPULS_PERMANENT_LEVEE");
    case("MODPULS_PERMANENT_OVERTOP");
}

#[test]
fn mixed_flow_with_blocked_obstructions_bitwise() {
    case("MIXED_BLOCK");
}

#[test]
fn known_tailwater_below_critical_depth_bitwise() {
    case("JH_CRITICAL_TAILWATER");
}

#[test]
fn constant_high_water_marks_bitwise() {
    let Some(path) = env("FAST_UNSTEADY_JH_OBSERVED_HWM_BUNDLE") else {
        eprintln!("JH_OBSERVED_HWM: skipped (bundle unavailable)");
        return;
    };
    let bundle = Bundle::open(&path, None).unwrap();
    let report = fast_unsteady_bundle::capability::assess(&bundle).unwrap();
    assert!(report.is_supported(), "{report:?}");
    assert!(
        report
            .features
            .iter()
            .any(|f| f.key == "event.observed_high_water_marks")
    );
    case("JH_OBSERVED_HWM");
}

#[cfg(feature = "mkl-link")]
#[test]
fn single_precision_pardiso_bitwise() {
    case("JH_PARD");
    case("3R_PARD");
}
