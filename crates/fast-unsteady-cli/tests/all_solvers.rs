//! Compare the matrix with separate CLI processes on a generated channel in feet.
#[path = "common/channel.rs"]
mod channel;
mod common;
#[path = "common/fv_channel.rs"]
mod fv_channel;

use channel::{PARAMETERS, SWE_KEY, Scratch, plan, set, text_attr, wave, write_plan};
use serde_json::{Value, json};
use std::path::Path;

const SOLVERS: [&str; 5] = ["mkl", "faer", "amg", "gpu-amg", "gpu-amg-vram"];

fn run(hdf: &Path, flags: &[&str], solver: &[&str]) -> (i32, Value) {
    let output = common::cli()
        .arg("capabilities")
        .arg(hdf)
        .args(flags)
        .args(solver)
        .output()
        .unwrap();
    let report =
        serde_json::from_slice(&output.stdout).unwrap_or_else(|e| panic!("{e}: {output:?}"));
    (output.status.code().unwrap(), report)
}

fn compare(hdf: &Path, flags: &[&str]) -> Value {
    let (code, matrix) = run(hdf, flags, &["--all-solvers"]);
    assert_eq!(matrix["prepared_by"], "HEC-RAS 7.0.2 October 2026");
    assert_eq!(matrix["schema"], "fast-unsteady-solver-matrix/v1");
    let rows = matrix["solvers"].as_array().unwrap();
    assert_eq!(rows.len(), SOLVERS.len());
    let can_run = rows
        .iter()
        .any(|r| r["status"] != "refused" && r["available_on_host"] == true);
    assert_eq!(code, if can_run { 0 } else { 3 }, "{matrix}");
    for (row, name) in rows.iter().zip(SOLVERS) {
        let (code, single) = run(hdf, flags, &["--solver", name]);
        assert_eq!(row["solver"], name);
        assert_eq!(row["exit_code"], code, "{row} {single}");
        // The matrix evaluates resident plan support independently of the
        // build. A direct request still refuses an unavailable backend.
        let unbuilt_resident = name == "gpu-amg-vram" && !cfg!(feature = "gpu-amg");
        if unbuilt_resident && single["features"].is_array() {
            assert_eq!(row["available_on_host"], false);
            assert_eq!(code, 3);
            assert!(
                single.to_string().contains("route.backend_unavailable"),
                "{single}"
            );
            assert_eq!(row["status"], "supported", "{row}");
            assert_eq!(row["refusals"], json!([]));
            assert_eq!(row["qualified"], false);
            assert_eq!(row["opt_in_keys"], json!([]));
            continue;
        }
        assert_eq!(
            row["status"] == "supported",
            single["verdict"] == "supported",
            "{row}"
        );
        assert_eq!(
            row["unavailable_reason"].is_null(),
            row["available_on_host"].as_bool().unwrap()
        );
        if row["available_on_host"] == false {
            let reason = row["unavailable_reason"].as_str().unwrap();
            assert!(!reason.is_empty());
            assert!(!reason.contains(name), "{reason}");
        }
        assert!(row["qualified"].is_boolean());
        if row["status"] == "supported" {
            assert_eq!(row.get("plain_reason"), Some(&Value::Null));
            assert_eq!(row.get("reason_key"), Some(&Value::Null));
            assert!(row["route"].as_str().is_some(), "{row}");
            assert!(
                matches!(
                    row["threading"].as_str(),
                    Some("single" | "multi" | "device")
                ),
                "{row}"
            );
            assert_eq!(row["route"], single["route"], "{name}");
            assert_eq!(row["threading"], single["threading"], "{name}");
            assert_eq!(row["max_threads"], single["max_threads"], "{name}");
        } else {
            if row["status"] == "supported_with_opt_in" {
                assert!(row["route"].as_str().is_some(), "{row}");
                assert!(
                    matches!(
                        row["threading"].as_str(),
                        Some("single" | "multi" | "device")
                    ),
                    "{row}"
                );
            } else {
                assert!(row["route"].is_null(), "{row}");
                assert!(row["threading"].is_null(), "{row}");
                assert!(row["max_threads"].is_null(), "{row}");
            }
            let reason = row["plain_reason"].as_str().unwrap();
            assert_eq!(reason.lines().count(), 1);
            assert!(reason.ends_with('.') && !reason.contains(['/', '_']));
            assert!(!row["reason_key"].as_str().unwrap().is_empty());
            assert!(!reason.contains(row["reason_key"].as_str().unwrap()));
            assert_eq!(row["qualified"], false);
        }
        if !row["unqualified_keys"].as_array().unwrap().is_empty() {
            assert_eq!(row["qualified"], false);
        }
        let refusals = if let Some(features) = single["features"].as_array() {
            let expected = match single["ruleset"].as_str() {
                Some("hecras_6_6") => "6.6",
                Some("hecras_7_0") => "7.0",
                other => panic!("unexpected ruleset {other:?}"),
            };
            assert_eq!(matrix["ruleset"], expected);
            json!(
                features
                    .iter()
                    .filter(|f| f["support"] == "refused")
                    .collect::<Vec<_>>()
            )
        } else {
            single["refusals"].clone()
        };
        if name == "gpu-amg-vram"
            && row["status"] == "refused"
            && single["features"].is_null()
            && !flags.contains(&"--no-opt-in-hints")
        {
            // The matrix follows the consent check through to the plan refusal.
            assert_eq!(refusals[0]["key"], "solver.vram_resident_unavailable");
            assert!(
                row["refusals"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|r| r["key"] == row["reason_key"])
            );
            assert!(
                row["refusals"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|r| r["detail"]
                        .as_str()
                        .unwrap()
                        .contains("6.6 velocity and friction rules")),
                "{row}"
            );
            assert_eq!(row["opt_in_keys"], json!([]));
            continue;
        }
        assert_eq!(row["refusals"], refusals, "{name}");
        assert_eq!(row["opt_in"], single["opt_in"], "{name}");
        assert_eq!(row["omitted_outputs"], single["omitted_outputs"], "{name}");
        for (field, original) in [
            ("warnings", "run_with_warning"),
            ("unqualified_keys", "unqualified_features_used"),
        ] {
            assert_eq!(
                row[field],
                single.get(original).cloned().unwrap_or(json!([])),
                "{name}"
            );
        }
        let keys = row["opt_in_keys"].as_array().unwrap();
        if row["status"] == "supported_with_opt_in" {
            assert!(!keys.is_empty());
            assert_eq!(code, 3);
            let mut granted = flags.to_vec();
            for key in keys {
                if key != "--allow-unqualified-ruleset" {
                    granted.push("--allow-unqualified-feature");
                }
                granted.push(key.as_str().unwrap());
            }
            let (admitted, trial) = run(hdf, &granted, &["--solver", name]);
            if unbuilt_resident {
                assert_eq!(admitted, 3);
                assert!(
                    trial.to_string().contains("route.backend_unavailable"),
                    "{trial}"
                );
            } else {
                assert!(matches!(admitted, 0 | 4), "{row} {trial}");
            }
        } else {
            assert!(keys.is_empty());
            assert!(matches!(
                row["status"].as_str(),
                Some("supported" | "refused")
            ));
        }
    }
    let pick = &matrix["recommended"];
    let eligible = |row: &&Value| row["available_on_host"] == true && row["status"] != "refused";
    if pick.is_null() {
        assert!(!rows.iter().any(|row| eligible(&row)));
    } else {
        let row = rows
            .iter()
            .filter(eligible)
            .find(|r| r["solver"] == pick["solver"])
            .unwrap();
        if rows
            .iter()
            .filter(eligible)
            .any(|r| r["status"] == "supported")
        {
            assert_eq!(row["status"], "supported");
        }
        assert!(pick["hint"].as_str().unwrap().split_whitespace().count() <= 10);
    }
    matrix
}

#[test]
fn physical_cells_exit_codes_and_host_availability() {
    let tmp = Scratch::new("matrix-dw");
    let mut file = plan(&wave(500.0));
    set(
        &mut file,
        PARAMETERS,
        text_attr("HDF Additional Output Variables", "Synthetic Output"),
    );
    let hdf = write_plan(&tmp.path("in"), &file);
    let matrix = compare(&hdf, &[]);
    let plan = &matrix["plan_summary"];
    assert_eq!(matrix["ruleset"], "7.0");
    assert_eq!(plan["has_1d"], false);
    assert_eq!(plan["has_2d"], true);
    assert_eq!(plan["route_kind"], "2d-only");
    assert_eq!(plan["equation_set"], "Diffusion Wave");
    assert_eq!(plan["cell_count_2d"], channel::LONG * channel::WIDE);
    let rows = &matrix["solvers"];
    for idx in 0..4 {
        if rows[idx]["status"] != "refused" {
            assert_eq!(rows[idx]["route"], "2d_diffusion_wave", "{}", rows[idx]);
            assert_eq!(rows[idx]["threading"], "multi", "{}", rows[idx]);
            assert_eq!(rows[idx]["max_threads"], 4, "{}", rows[idx]);
        }
    }
    if rows[4]["status"] != "refused" {
        assert_eq!(rows[4]["route"], "2d_diffusion_wave", "{}", rows[4]);
        assert_eq!(rows[4]["threading"], "device", "{}", rows[4]);
        assert!(rows[4]["max_threads"].is_null(), "{}", rows[4]);
    }
    assert_eq!(
        rows[0]["available_on_host"],
        fast_unsteady_linalg::mkl_version().is_some()
    );
    assert_eq!(
        rows[1]["available_on_host"],
        fast_unsteady_2d::route::Backend::Faer.available()
    );
    assert_eq!(rows[2]["available_on_host"], true);
    assert_eq!(plan["host_gpu_available"], rows[3]["available_on_host"]);
    assert_eq!(rows[2]["qualified"], false);
    #[cfg(all(feature = "mkl-link", target_os = "windows", target_arch = "x86_64"))]
    assert_eq!(rows[0]["qualified"], true);
    if !cfg!(feature = "gpu-amg") {
        assert_eq!(rows[3]["available_on_host"], false);
        assert_eq!(rows[4]["available_on_host"], false);
        assert!(
            rows[3]["unavailable_reason"]
                .as_str()
                .unwrap()
                .starts_with("GPU-assisted")
        );
        assert!(
            rows[4]["unavailable_reason"]
                .as_str()
                .unwrap()
                .starts_with("Full GPU")
        );
    }
    if cfg!(feature = "faer") {
        assert_eq!(rows[1]["exit_code"], 4, "{matrix}");
        assert_eq!(matrix["recommended"]["solver"], "faer");
    }
    assert_eq!(
        rows[4]["refusals"][0]["key"],
        "solver.vram_resident_unavailable"
    );
    let granted = compare(&hdf, &["--allow-unqualified-feature", "solver.gpu_dw_vram"]);
    assert_ne!(
        granted["solvers"][4]["refusals"][0]["key"],
        "solver.vram_resident_unavailable"
    );
}

#[test]
fn model_rejection_survives_multiple_missing_grants() {
    if fast_unsteady_2d::route::Backend::default_available().is_none() {
        return;
    }
    use fast_unsteady_h5::build::compound_strings_dataset;
    let tmp = Scratch::new("matrix-rejected");
    let mut file = plan(&wave(500.0));
    channel::bridge_without_samples(&mut file);
    channel::internal_line(&mut file);
    file.datasets.push(compound_strings_dataset(
        "Geometry/Land Cover (Manning's n)/Attributes",
        &[("Name", 16)],
        &[vec!["Region".into()]],
    ));
    let hdf = write_plan(&tmp.path("in"), &file);
    let solver = ["--solver", "faer"];
    let (_, granted) = run(
        &hdf,
        &[
            "--allow-unqualified-feature",
            "geometry.2d_bridges",
            "--allow-unqualified-feature",
            channel::INTERNAL_LINE_KEY,
        ],
        &solver,
    );
    let refused = |report: &Value| {
        json!(
            report["features"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|f| f["support"] == "refused")
                .collect::<Vec<_>>()
        )
    };
    let expected = refused(&granted);
    assert_eq!(expected.as_array().unwrap().len(), 1, "{expected}");
    assert_eq!(expected[0]["key"], "route.model_rejected", "{expected}");
    assert!(
        expected[0]["detail"]
            .as_str()
            .unwrap()
            .contains("Geometry/2D Flow Areas/Mesh/Faces Perimeter Info")
    );
    for flags in [&[][..], &["--qualified-only"]] {
        let (code, single) = run(&hdf, flags, &solver);
        assert_eq!(code, 3);
        assert_eq!(refused(&single), expected);
        let (code, matrix) = run(&hdf, flags, &["--all-solvers"]);
        assert_eq!(code, 3);
        for row in matrix["solvers"].as_array().unwrap() {
            assert_eq!(row["status"], "refused");
            assert_eq!(row["reason_key"], "route.model_rejected", "{row}");
            assert_eq!(row["refusals"], expected);
            assert_eq!(row["opt_in_keys"], json!([]));
        }
        for report in [&single, &matrix] {
            assert!(!report.to_string().contains("this route was not built"));
        }
    }
}

#[test]
fn only_actual_grants_are_reported_for_a_runnable_plan() {
    if fast_unsteady_2d::route::Backend::default_available().is_none() {
        return;
    }
    let tmp = Scratch::new("matrix-grants");
    let mut file = plan(&wave(500.0));
    channel::area_rain(&mut file);
    channel::internal_line(&mut file);
    let hdf = write_plan(&tmp.path("in"), &file);
    let flags = ["--qualified-only"];
    let (_, matrix) = run(&hdf, &flags, &["--all-solvers"]);
    let row = &matrix["solvers"][1];
    assert_eq!(row["status"], "supported_with_opt_in", "{row}");
    let keys = row["opt_in_keys"].as_array().unwrap();
    assert_eq!(keys.len(), 2, "{row}");
    assert!(keys.contains(&json!(channel::INTERNAL_LINE_KEY)));
    assert!(keys.contains(&json!("bc.2d_precipitation_hydrograph")));
    let (_, single) = run(&hdf, &flags, &["--solver", "faer"]);
    assert_eq!(single["opt_in"]["verdict_with_keys"], "supported");
    assert_eq!(single["opt_in"]["keys"], row["opt_in_keys"]);
    for features in [&row["refusals"], &single["features"]] {
        for feature in features.as_array().unwrap() {
            if feature["support"] == "refused" {
                assert!(!matches!(
                    feature["key"].as_str().unwrap(),
                    "plan.2d_only"
                        | "geometry.2d_flow_areas"
                        | "geometry.bc_lines"
                        | "geometry.no_cross_sections"
                        | "geometry.calibration_region_output"
                ));
                assert!(
                    !feature["detail"]
                        .as_str()
                        .unwrap()
                        .contains("this route was not built")
                );
            }
        }
    }
}

#[test]
fn resident_dw_needs_consent_independently_of_host_availability() {
    let tmp = Scratch::new("matrix-resident");
    let mut file = plan(&wave(500.0));
    let key = "solver.gpu_dw_vram";
    for rain in [false, true] {
        if rain {
            channel::area_rain(&mut file);
        }
        let hdf = write_plan(&tmp.path(if rain { "rain" } else { "dry" }), &file);
        let flags: &[&str] = if rain { &["--qualified-only"] } else { &[] };
        let (_, matrix) = run(&hdf, flags, &["--all-solvers"]);
        let row = &matrix["solvers"][4];
        assert_eq!(row["solver"], "gpu-amg-vram");
        assert_eq!(row["status"], "supported_with_opt_in", "{row}");
        assert_eq!(row["qualified"], false);
        assert_eq!(row["reason_key"], key);
        let expected = if rain {
            json!([key, "bc.2d_precipitation_hydrograph"])
        } else {
            json!([key])
        };
        assert_eq!(row["opt_in_keys"], expected);
        if !cfg!(feature = "gpu-amg") {
            assert_eq!(row["available_on_host"], false);
            assert_ne!(matrix["recommended"]["solver"], row["solver"]);
        }
    }
}

#[test]
fn resident_plan_restrictions_apply_even_in_cpu_only_builds() {
    let tmp = Scratch::new("matrix-host-seeds");
    let hdf = write_plan(&tmp.path("in"), &plan(&wave(500.0)));
    let (_, matrix) = run(
        &hdf,
        &[
            "--allow-unqualified-feature",
            "dw.native_partial_structure_seeds",
        ],
        &["--all-solvers"],
    );
    let row = &matrix["solvers"][4];
    assert_eq!(row["status"], "refused", "{row}");
    assert_eq!(row["opt_in_keys"], json!([]));
    assert!(
        row["refusals"][0]["detail"]
            .as_str()
            .unwrap()
            .contains("local-grid structure seeds"),
        "{row}"
    );
}

#[test]
fn resident_solver_requires_a_2d_only_plan_before_checking_consent() {
    let tmp = Scratch::new("matrix-1d");
    let mut coupled = plan(&wave(500.0));
    set(&mut coupled, PARAMETERS, text_attr("2D Only", "False"));
    for (kind, hdf) in [
        ("1d", fv_channel::write(&tmp.path("one"))),
        ("coupled", write_plan(&tmp.path("both"), &coupled)),
    ] {
        for flags in [
            &[][..],
            &["--allow-unqualified-feature", "solver.gpu_dw_vram"],
            &["--no-opt-in-hints"],
        ] {
            let (_, matrix) = run(&hdf, flags, &["--all-solvers"]);
            assert_eq!(matrix["plan_summary"]["route_kind"], kind);
            let row = &matrix["solvers"][4];
            assert_eq!(row["status"], "refused");
            assert_eq!(row["reason_key"], "solver.amg_route_unqualified", "{row}");
            assert!(row["plain_reason"].as_str().unwrap().contains("2D-only"));
            assert_eq!(row["refusals"][0]["key"], row["reason_key"]);
            assert!(
                row["refusals"][0]["detail"]
                    .as_str()
                    .unwrap()
                    .contains("2D-only")
            );
            assert_eq!(row["opt_in_keys"], json!([]));
        }
    }
}

#[test]
fn experimental_first_row_keeps_2d_support_but_removes_qualification() {
    let tmp = Scratch::new("matrix-first-row");
    let hdf = write_plan(&tmp.path("in"), &plan(&wave(500.0)));
    let (code, mut expected) = run(&hdf, &[], &["--all-solvers"]);
    #[cfg(all(feature = "mkl-link", target_os = "windows", target_arch = "x86_64"))]
    assert_eq!(expected["solvers"][0]["qualified"], true);
    for row in expected["solvers"].as_array_mut().unwrap() {
        row["qualified"] = json!(false);
    }
    let (actual_code, actual) = run(&hdf, &["--experimental-first-row-rule"], &["--all-solvers"]);
    assert_eq!(actual_code, code);
    assert_eq!(actual, expected);
}

fn check_invalid_setting(hdf: &Path, setting: &str) {
    let invalid = |flags: &[&str]| {
        common::cli()
            .arg("capabilities")
            .arg(hdf)
            .args(flags)
            .env(setting, "invalid")
            .output()
            .unwrap()
    };
    let solver = if cfg!(feature = "faer") {
        "faer"
    } else {
        "mkl"
    };
    let single = invalid(&["--solver", solver]);
    let matrix = invalid(&["--all-solvers"]);
    assert!(matches!(single.status.code(), Some(1 | 2)), "{single:?}");
    assert_eq!(matrix.status.code(), single.status.code(), "{setting}");
    assert!(matrix.stdout.is_empty());
    let diagnostic = String::from_utf8(matrix.stderr).unwrap();
    assert!(
        diagnostic.contains(setting) && diagnostic.contains("invalid"),
        "{diagnostic}"
    );
    assert_eq!(diagnostic.as_bytes(), single.stderr);
}

#[test]
fn command_wide_assessment_errors_keep_the_original_exit_and_diagnostic() {
    let tmp = Scratch::new("matrix-invalid-setting");
    let hdf = write_plan(&tmp.path("in"), &plan(&wave(500.0)));
    check_invalid_setting(&hdf, fast_unsteady_2d::dw::FENCHEL_GATE_ENV);
    // The reference-output switch is read only when a standalone model can be built.
    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    check_invalid_setting(&hdf, fast_unsteady_2d::route::REFERENCE_OUTPUT_ENV);
}

#[test]
fn a_solver_setting_refusal_stays_in_its_row_with_the_original_detail() {
    let tmp = Scratch::new("matrix-amg-setting");
    let hdf = write_plan(&tmp.path("in"), &plan(&wave(500.0)));
    let result = common::cli()
        .arg("capabilities")
        .arg(&hdf)
        .arg("--all-solvers")
        .env("FAST_UNSTEADY_AMG_TOL", "invalid")
        .output()
        .unwrap();
    let matrix: Value = serde_json::from_slice(&result.stdout).unwrap();
    let row = &matrix["solvers"][2];
    assert_eq!(row["status"], "refused");
    assert_eq!(row["exit_code"], 3);
    assert_eq!(row["plain_reason"], "A solver setting is invalid.");
    assert_eq!(row["reason_key"], "solver.setting_invalid");
    let detail = row["refusals"][0]["detail"].as_str().unwrap();
    assert!(detail.contains("FAST_UNSTEADY_AMG_TOL") && detail.contains("invalid"));
    // The resident solver first refuses the missing grant. Its retry finds the bad setting.
    #[cfg(feature = "gpu-amg")]
    assert!(String::from_utf8_lossy(&result.stderr).contains("FAST_UNSTEADY_AMG_TOL"));
    if cfg!(feature = "faer") {
        assert_eq!(result.status.code(), Some(0));
        assert_eq!(matrix["recommended"]["solver"], "faer");
    }
}

#[test]
fn swe_warning_grants_and_ruleset_do_not_leak_between_solvers() {
    let tmp = Scratch::new("matrix-swe");
    let mut file = plan(&wave(500.0));
    channel::swe(&mut file);
    let hdf = write_plan(&tmp.path("in"), &file);
    let plain = compare(&hdf, &[]);
    let strict = compare(&hdf, &["--qualified-only"]);
    let flags = [
        "--qualified-only",
        "--ruleset",
        "6.6",
        "--allow-unqualified-ruleset",
        "--allow-unqualified-feature",
        SWE_KEY,
    ];
    let granted = compare(&hdf, &flags);
    for alias in ["--allow-unqualified", "--allow-experimental"] {
        let mut named = flags;
        named[4] = alias;
        let (code, matrix) = run(&hdf, &named, &["--all-solvers"]);
        assert_eq!(
            code,
            if granted["recommended"].is_null() {
                3
            } else {
                0
            }
        );
        assert_eq!(matrix, granted);
        let missing_key = common::cli()
            .arg("capabilities")
            .arg(&hdf)
            .args(["--all-solvers", alias])
            .output()
            .unwrap();
        assert_eq!(missing_key.status.code(), Some(2));
    }
    assert_eq!(granted["ruleset"], "6.6");
    assert_eq!(granted["plan_summary"]["equation_set"], "SWE-ELM");
    for idx in 0..4 {
        if plain["solvers"][idx]["status"] != "refused" {
            assert_eq!(plain["solvers"][idx]["route"], "2d_swe_elm");
            assert_eq!(plain["solvers"][idx]["threading"], "multi");
            assert!(plain["solvers"][idx]["max_threads"].is_null());
        }
    }
    if plain["solvers"][4]["status"] != "refused" {
        assert_eq!(plain["solvers"][4]["route"], "2d_swe_elm");
        assert_eq!(plain["solvers"][4]["threading"], "device");
        assert!(plain["solvers"][4]["max_threads"].is_null());
    }
    if cfg!(all(feature = "gpu-amg", feature = "faer")) {
        // The first single-solver hint fixes the outlet. Only then is the GPU key visible.
        let gpu = &strict["solvers"][3];
        assert_eq!(gpu["status"], "supported_with_opt_in", "{gpu}");
        assert_eq!(gpu["opt_in_keys"], json!([SWE_KEY, "solver.gpu_swe"]));
        assert_eq!(
            plain["solvers"][3]["opt_in_keys"],
            json!(["solver.gpu_swe"])
        );
        assert_eq!(
            strict["solvers"][4]["opt_in_keys"],
            json!(["solver.gpu_swe", SWE_KEY])
        );
    }
    if cfg!(feature = "faer") {
        let faer = &plain["solvers"][1];
        assert_eq!(faer["status"], "supported");
        assert_eq!(faer["warnings"][0]["key"], SWE_KEY);
        let faer = &strict["solvers"][1];
        assert_eq!(faer["status"], "supported_with_opt_in", "{faer}");
        assert_eq!(faer["opt_in_keys"], json!([SWE_KEY]));
        assert_eq!(faer["reason_key"], SWE_KEY);
        assert_eq!(granted["solvers"][1]["qualified"], false);
        assert_eq!(granted["solvers"][1]["status"], "supported");
        assert_eq!(granted["solvers"][1]["warnings"], json!([]));
        let missing = compare(
            &hdf,
            &[
                "--qualified-only",
                "--ruleset",
                "6.6",
                "--allow-unqualified-feature",
                SWE_KEY,
            ],
        );
        if !matches!(fast_unsteady_linalg::mkl_version(), Some(((2021, 3), _))) {
            assert_eq!(
                missing["solvers"][1]["opt_in_keys"],
                json!(["--allow-unqualified-ruleset"])
            );
        }
    }
}

#[test]
fn all_refusals_still_print_a_matrix_and_exit_three() {
    let tmp = Scratch::new("matrix-refused");
    let mut file = plan(&wave(500.0));
    set(
        &mut file,
        PARAMETERS,
        text_attr("2D Equation Set", "Unknown"),
    );
    let hdf = write_plan(&tmp.path("in"), &file);
    let matrix = compare(&hdf, &["--no-opt-in-hints"]);
    assert!(matrix["recommended"].is_null());
    assert!(
        matrix["solvers"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["status"] == "refused")
    );
}

#[test]
fn usage_and_bundle_errors_stay_nonzero() {
    for args in [
        &[
            "capabilities",
            "missing.hdf",
            "--all-solvers",
            "--solver",
            "auto",
        ][..],
        &[
            "capabilities",
            "missing.hdf",
            "--solver",
            "direct",
            "--all-solvers",
        ],
        &[
            "capabilities",
            "missing.hdf",
            "--backend",
            "faer",
            "--all-solvers",
        ],
        &["inspect", "missing.hdf", "--all-solvers"],
    ] {
        let out = common::cli().args(args).output().unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&out.stderr).contains("--all-solvers"));
    }
    let out = common::cli()
        .args(["capabilities", "missing.hdf", "--all-solvers"])
        .output()
        .unwrap();
    assert!(!out.status.success());
}

#[cfg(feature = "gpu-amg")]
#[test]
fn a_missing_plugin_rules_out_both_gpu_solvers() {
    let tmp = Scratch::new("matrix-no-plugin");
    let hdf = write_plan(&tmp.path("in"), &plan(&wave(500.0)));
    let result = common::cli()
        .arg("capabilities")
        .arg(hdf)
        .arg("--all-solvers")
        .env("FAST_UNSTEADY_GPU_AMG_LIB", tmp.path("absent-plugin"))
        .output()
        .unwrap();
    let matrix: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(
        result.status.code(),
        Some(if matrix["recommended"].is_null() {
            3
        } else {
            0
        })
    );
    assert_eq!(matrix["plan_summary"]["host_gpu_available"], false);
    for row in &matrix["solvers"].as_array().unwrap()[3..] {
        assert_eq!(row["available_on_host"], false);
        assert_eq!(row["unavailable_reason"], "Could not load the CUDA plugin");
        assert_ne!(matrix["recommended"]["solver"], row["solver"]);
    }
}
