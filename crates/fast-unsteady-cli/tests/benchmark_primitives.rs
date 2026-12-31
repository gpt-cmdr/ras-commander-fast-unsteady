//! End-to-end synthetic CLI tests for uniform solver benchmark primitives:
//! - Additive `timings`, `memory`, `threads`, `device`, and `truncated_hours` fields in every
//!   `solve` JSON report (keeping all existing fields backwards-compatible, and emitting `null`
//!   — never `0.0` — for phases that cannot be measured).
//! - Uniform `--progress` (`fast-unsteady-progress/v1`) and `FAST_UNSTEADY_PROGRESS=1` lines on
//!   stderr without polluting stdout JSON.
//! - `--stop-after-hours <HOURS>` validation, fail-closed refusal when the plan window is shorter
//!   than `<HOURS>`, `FAST_UNSTEADY_STOP_AFTER_HOURS` fallback + CLI precedence, and clean early
//!   termination writing a valid HDF with fewer output rows and computation steps.

#[cfg(feature = "faer")]
#[path = "common/channel.rs"]
mod channel;
mod common;
#[cfg(feature = "faer")]
#[path = "common/fv_channel.rs"]
mod fv_channel;

use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, compound_strings_dataset, f32_dataset,
};
use fast_unsteady_h5::{File, write_new};
use serde_json::Value;
use std::path::{Path, PathBuf};

const BASE_TIME: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Time";
const EXCEEDS_KEY: &str = "run.stop_after_hours_exceeds_window";
const TRUNCATED_KEY: &str = "run.truncated_window";

fn run_cli(args: &[&str], envs: &[(&str, &str)]) -> (Option<i32>, String, String) {
    let mut cmd = common::cli();
    cmd.env_remove("FAST_UNSTEADY_STOP_AFTER_HOURS")
        .env_remove("FAST_UNSTEADY_PROGRESS")
        .env_remove("FAST_UNSTEADY_STAGE_DIR")
        .args(args)
        .envs(envs.iter().copied());
    let out = cmd.output().expect("start fast-unsteady");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn parse_single_receipt(stdout: &str, stderr: &str) -> Value {
    serde_json::from_str(stdout).unwrap_or_else(|e| {
        panic!(
            "stdout must be a single clean JSON receipt ({e}):\nstdout={stdout}\nstderr={stderr}"
        )
    })
}

#[cfg(all(feature = "faer", feature = "gpu-amg"))]
#[test]
fn hybrid_cpu_delegation_reports_no_device_or_device_memory() {
    use channel::{Scratch, plan, text, wave, write_plan};
    let tmp = Scratch::new("hybrid-cpu");
    let hdf = write_plan(&tmp.path("in"), &plan(&wave(500.0)));
    let out = tmp.path("out.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&hdf),
            "--solver",
            "gpu-amg",
            "--out",
            text(&out),
        ],
        &[("FAST_UNSTEADY_GPU_AMG_MIN_N", "4096")],
    );
    assert!(matches!(code, Some(0 | 4)), "{stdout} {stderr}");
    let receipt = parse_single_receipt(&stdout, &stderr);
    let engine = &receipt["engine_report"];
    assert_eq!(engine["solver_requested"], "gpu-amg");
    assert_eq!(engine["solver"], "amg");
    assert_eq!(engine["gpu_amg"]["gpu_solves"], 0);
    assert!(engine["gpu_amg"]["cpu_delegated_solves"].as_u64().unwrap() > 0);
    assert_eq!(receipt.get("device"), Some(&Value::Null));
    assert_eq!(
        receipt["memory"].get("peak_device_bytes"),
        Some(&Value::Null)
    );
    assert!(stderr.contains("min_n=4096"), "{stderr}");
}

fn base_output_rows(hdf: &Path) -> u64 {
    let h5 = H5::open(hdf).unwrap_or_else(|e| panic!("open {}: {e}", hdf.display()));
    let shape = h5
        .shape(BASE_TIME)
        .unwrap()
        .unwrap_or_else(|| panic!("{}: missing {BASE_TIME}", hdf.display()));
    shape[0]
}

fn assert_finite_nonneg(val: &Value, label: &str) -> f64 {
    let x = val
        .as_f64()
        .unwrap_or_else(|| panic!("{label}: expected finite number, got {val}"));
    assert!(x.is_finite() && x >= 0.0, "{label}: invalid value {x}");
    x
}

#[cfg(feature = "faer")]
fn assert_computed_benchmark_fields(receipt: &Value, label: &str) {
    // Existing backwards-compatible fields remain present.
    assert_eq!(receipt["schema"], "fast-unsteady-solve/v1", "{label}");
    assert!(receipt["total_s"].as_f64().is_some(), "{label}: total_s");
    assert!(receipt["timing"].is_object(), "{label}: timing");
    assert!(receipt["phases_s"].is_object(), "{label}: phases_s");
    assert!(
        receipt["engine_report"].is_object(),
        "{label}: engine_report"
    );
    assert!(receipt["provenance"].is_object(), "{label}: provenance");

    // Uniform additive `timings` (all 5 non-negative finite on computed runs).
    let timings = receipt["timings"]
        .as_object()
        .unwrap_or_else(|| panic!("{label}: missing timings object: {receipt}"));
    for key in ["read_s", "setup_s", "solve_s", "write_s", "total_s"] {
        assert_finite_nonneg(&timings[key], &format!("{label}.timings.{key}"));
    }
    let total_s = timings["total_s"].as_f64().unwrap();
    let solve_s = timings["solve_s"].as_f64().unwrap();
    assert!(
        total_s >= solve_s,
        "{label}: total_s ({total_s}) must be >= solve_s ({solve_s})"
    );

    // Uniform additive `memory` (`peak_rss_bytes > 0`, `peak_device_bytes == null` on CPU).
    let memory = receipt["memory"]
        .as_object()
        .unwrap_or_else(|| panic!("{label}: missing memory object: {receipt}"));
    assert!(
        memory["peak_device_bytes"].is_null(),
        "{label}: CPU run must report peak_device_bytes: null, got {}",
        memory["peak_device_bytes"]
    );
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    assert!(
        memory["peak_rss_bytes"].as_u64().is_some_and(|n| n > 0),
        "{label}: expected positive peak_rss_bytes, got {}",
        memory["peak_rss_bytes"]
    );

    // Uniform additive `threads` and `device`.
    assert!(
        receipt["threads"].as_u64().is_some_and(|n| n >= 1),
        "{label}: expected threads >= 1, got {}",
        receipt["threads"]
    );
    assert!(
        receipt["device"].is_null(),
        "{label}: CPU run must report device: null, got {}",
        receipt["device"]
    );
}

#[cfg(feature = "faer")]
fn parse_progress_lines(stderr: &str) -> Vec<Value> {
    stderr
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if !trimmed.starts_with('{') {
                return None;
            }
            let parsed: Value = serde_json::from_str(trimmed).ok()?;
            (parsed["schema"] == "fast-unsteady-progress/v1").then_some(parsed)
        })
        .collect()
}

#[cfg(feature = "faer")]
fn assert_valid_progress_stream(stderr: &str, label: &str) {
    let lines = parse_progress_lines(stderr);
    assert!(
        lines.len() >= 2,
        "{label}: expected at least start + done progress lines on stderr, got {lines:?}\nstderr:\n{stderr}"
    );
    let first = lines.first().unwrap();
    let last = lines.last().unwrap();
    assert_eq!(first["done"], false, "{label}: first line {first}");
    assert_eq!(first["steps"], 0, "{label}: first line {first}");
    assert_eq!(last["done"], true, "{label}: last line {last}");
    assert!(
        last["steps"].as_u64().is_some_and(|n| n > 0),
        "{label}: last line steps > 0: {last}"
    );
    assert!(
        last["sim_hours"]
            .as_f64()
            .is_some_and(|h| h.is_finite() && h > 0.0),
        "{label}: last line sim_hours > 0: {last}"
    );
    assert!(
        last["total_hours"]
            .as_f64()
            .is_some_and(|h| h.is_finite() && h > 0.0),
        "{label}: last line total_hours > 0: {last}"
    );
    assert!(
        last["step_seconds"]
            .as_f64()
            .is_some_and(|s| s.is_finite() && s > 0.0),
        "{label}: last line step_seconds > 0: {last}"
    );
    assert!(
        last["wall_seconds"]
            .as_f64()
            .is_some_and(|s| s.is_finite() && s >= 0.0),
        "{label}: last line wall_seconds >= 0: {last}"
    );
}

#[cfg(feature = "faer")]
#[test]
fn opted_in_fv_stage_honors_the_stop_and_reports_two_steps() {
    let dir = channel::Scratch::new("fv-stage-benchmark");
    let plan = fv_channel::write(&dir.path("input"));
    let out = dir.path("out.hdf");
    let hours = 4.0 / 3600.0;
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            channel::text(&plan),
            "--out",
            channel::text(&out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            "solver.faer_fv_stage",
            "--stop-after-hours",
            &hours.to_string(),
            "--progress",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "{stdout} {stderr}");
    let receipt = parse_single_receipt(&stdout, &stderr);
    assert_computed_benchmark_fields(&receipt, "fv-stage");
    assert_valid_progress_stream(&stderr, "fv-stage");
    assert_eq!(receipt["engine_report"]["solver"], "faer");
    assert_eq!(receipt["engine_report"]["accuracy_tier"], "unqualified");
    assert_eq!(receipt["engine_report"]["simulation_steps"], 2);
    assert_eq!(parse_progress_lines(&stderr).last().unwrap()["steps"], 2);
    assert!((receipt["truncated_hours"].as_f64().unwrap() - hours).abs() < 1e-12);
    assert_eq!(base_output_rows(&out), 3);
}

/// Minimal synthetic 1-hour 1D FD bundle (10-minute computation and output intervals).
fn write_synthetic_1d_bundle(dir: &Path) -> PathBuf {
    const RELEASE: &str = "HEC-RAS 7.0.2 October 2026";
    std::fs::create_dir_all(dir).unwrap();
    let mut file = File {
        attrs: vec![
            attr_str("File Type", "HEC-RAS Results"),
            attr_str("File Version", RELEASE),
            attr_str("Units System", "US Customary"),
        ],
        ..File::default()
    };
    file.group_attrs.push((
        "Plan Data/Plan Information".into(),
        vec![
            attr_str("Plan Name", "OneDBench"),
            attr_str("Plan ShortID", "ONEDBENCH"),
            attr_str("Geometry Filename", "OneDBench.g01"),
            attr_str("Simulation Start Time", "01Jan2020 00:00:00"),
            attr_str("Simulation End Time", "01Jan2020 01:00:00"),
            attr_str("Computation Time Step Base", "10MIN"),
            attr_str("Base Output Interval", "10MIN"),
        ],
    ));
    file.group_attrs.push((
        "Plan Data/Plan Parameters".into(),
        vec![
            attr_str("1D Methodology", "Finite Difference"),
            attr_f32("1D Theta", 1.0),
            attr_i32("1D Cores", 1),
            attr_i32("1D-2D Number of Warmup Steps", 0),
        ],
    ));
    file.group_attrs.push((
        "Geometry".into(),
        vec![attr_str("Complete Geometry", "True")],
    ));
    file.group_attrs
        .push(("Geometry/GeomPreprocess".into(), Vec::new()));
    file.group_attrs.push((
        "Event Conditions".into(),
        vec![attr_str("Completed Successfully", "True")],
    ));
    file.group_attrs.push((
        "Event Conditions/Unsteady/Initial Conditions".into(),
        vec![attr_str("Startup Mode", "Computed")],
    ));
    file.datasets.push(compound_strings_dataset(
        "Geometry/Cross Sections/Attributes",
        &[("River", 16), ("Reach", 16), ("RS", 8), ("Name", 16)],
        &[
            vec!["River".into(), "Reach".into(), "200".into(), String::new()],
            vec!["River".into(), "Reach".into(), "100".into(), String::new()],
        ],
    ));
    file.datasets.push(f32_dataset(
        "Event Conditions/Unsteady/Boundary Conditions/Flow Hydrographs/XS 200",
        &[2, 2],
        &[0.0, 100.0, 1.0, 100.0],
        Vec::new(),
    ));
    let hdf = dir.join("OneDBench.p01.tmp.hdf");
    write_new(&file, &hdf).unwrap();
    let b01 = format!(
        "{RELEASE}\r\nInitial Conditions Flow Information\r\n1\r\n\
         Flow and Seasonal Roughness Flag (plan)\r\nF F\r\n2 0 0\r\n3.1E+38\r\n1 1 0 0\r\n\
         Project Title, Plan Title and Plan ShortID\r\nOneDBench\r\nOneDBench\r\nONEDBENCH\r\n\
         Job Control Information\r\n  Computation Interval  = 10MIN\r\n\
         \x20 Instantaneous Profile = 10MIN\r\n  Hydrograph Interval   = 10MIN\r\n"
    );
    std::fs::write(dir.join("OneDBench.b01"), b01).unwrap();
    std::fs::write(
        dir.join("OneDBench.x01"),
        format!("{RELEASE}\r\nSection - Arrays Sizes\r\nONEDBENCH\r\n 1 2\r\n"),
    )
    .unwrap();
    hdf
}

#[test]
fn env_validation_rejects_invalid_stop_after_hours_and_progress_values() {
    let args = ["solve", "missing-plan.p01.tmp.hdf", "--out", "unused.hdf"];
    for bad in ["0", "-1", "-0.25", "NaN", "inf", "-inf", "abc"] {
        let (code, stdout, stderr) = run_cli(&args, &[("FAST_UNSTEADY_STOP_AFTER_HOURS", bad)]);
        assert_eq!(code, Some(2), "{bad}: {stderr}");
        assert!(stdout.is_empty(), "{bad}: stdout={stdout}");
        assert!(
            stderr.contains("FAST_UNSTEADY_STOP_AFTER_HOURS"),
            "{bad}: {stderr}"
        );
    }
    for bad in ["2", "yes", "true"] {
        let (code, stdout, stderr) = run_cli(&args, &[("FAST_UNSTEADY_PROGRESS", bad)]);
        assert_eq!(code, Some(2), "{bad}: {stderr}");
        assert!(stdout.is_empty(), "{bad}: stdout={stdout}");
        assert!(stderr.contains("FAST_UNSTEADY_PROGRESS"), "{bad}: {stderr}");
    }
}

/// On a 1D `--placeholder` solve, no solver runs so `timings.setup_s` and `timings.solve_s` MUST
/// be `null` (never `0.0`), `threads` is `null`, `device` is `null`, and `--stop-after-hours`
/// truncates cleanly or refuses fail-closed when exceeding the plan duration.
#[test]
fn one_d_placeholder_reports_null_unmeasured_phases_and_enforces_stop_after_hours() {
    let dir = std::env::temp_dir().join(format!("fu-bench-1d-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let plan = write_synthetic_1d_bundle(&dir.join("plan"));
    let plan_s = plan.to_str().unwrap();

    // 1. Full 1-hour placeholder run.
    let full_out = dir.join("full.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            plan_s,
            "--out",
            full_out.to_str().unwrap(),
            "--placeholder",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let full_receipt = parse_single_receipt(&stdout, &stderr);
    assert_finite_nonneg(&full_receipt["timings"]["read_s"], "1d.read_s");
    assert!(
        full_receipt["timings"]["setup_s"].is_null(),
        "placeholder setup_s must be null, not 0.0: {}",
        full_receipt["timings"]
    );
    assert!(
        full_receipt["timings"]["solve_s"].is_null(),
        "placeholder solve_s must be null, not 0.0: {}",
        full_receipt["timings"]
    );
    assert_finite_nonneg(&full_receipt["timings"]["write_s"], "1d.write_s");
    assert_finite_nonneg(&full_receipt["timings"]["total_s"], "1d.total_s");
    assert!(full_receipt["memory"]["peak_device_bytes"].is_null());
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    assert!(
        full_receipt["memory"]["peak_rss_bytes"]
            .as_u64()
            .is_some_and(|n| n > 0)
    );
    assert!(full_receipt["threads"].is_null());
    assert!(full_receipt["device"].is_null());
    assert!(full_receipt["truncated_hours"].is_null());
    let full_rows = base_output_rows(&full_out);
    assert_eq!(full_rows, 7); // 0, 10, 20, 30, 40, 50, 60 min

    // 2. Truncated 0.5-hour placeholder run.
    let short_out = dir.join("short.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            plan_s,
            "--out",
            short_out.to_str().unwrap(),
            "--placeholder",
            "--stop-after-hours",
            "0.5",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let short_receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(short_receipt["truncated_hours"], 0.5);
    assert!(
        short_receipt["provenance"]["unqualified_features_used"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == TRUNCATED_KEY),
        "{short_receipt}"
    );
    let short_rows = base_output_rows(&short_out);
    assert_eq!(short_rows, 4); // 0, 10, 20, 30 min
    assert!(short_rows < full_rows);

    // 3. Fail-closed refusal when `--stop-after-hours` exceeds the 1-hour plan duration.
    let refused_out = dir.join("refused.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            plan_s,
            "--out",
            refused_out.to_str().unwrap(),
            "--placeholder",
            "--stop-after-hours",
            "1.5",
        ],
        &[],
    );
    assert_eq!(code, Some(3), "expected refusal exit 3\nstderr={stderr}");
    let refused = parse_single_receipt(&stdout, &stderr);
    assert_eq!(refused["verdict"], "refused");
    assert_eq!(refused["output_written"], false);
    assert_eq!(refused["refusals"][0]["key"], EXCEEDS_KEY);
    assert!(
        !refused_out.exists(),
        "refused solve must not create output file"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "faer")]
#[test]
fn two_d_dw_emits_uniform_timings_memory_progress_and_stop_after_hours() {
    use channel::{Scratch, courant, plan, text, wave, write_plan};

    let scratch = Scratch::new("bench-dw");
    let fixed_plan = write_plan(&scratch.path("fixed"), &plan(&wave(500.0)));
    let mut courant_file = plan(&wave(500.0));
    courant(&mut courant_file);
    let courant_plan = write_plan(&scratch.path("courant"), &courant_file);

    // 1. Full 2-hour fixed-step DW run with `--progress`: stderr gets progress JSON, stdout stays
    //    a single clean JSON receipt.
    let full_out = scratch.path("dw_full.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&fixed_plan),
            "--out",
            text(&full_out),
            "--solver",
            "faer",
            "--progress",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let full_receipt = parse_single_receipt(&stdout, &stderr);
    assert_computed_benchmark_fields(&full_receipt, "dw-full");
    assert!(full_receipt["truncated_hours"].is_null());
    assert_valid_progress_stream(&stderr, "dw-full");
    let full_rows = base_output_rows(&full_out);
    let full_steps = full_receipt["timing"]["steps"].as_u64().unwrap();
    assert_eq!(full_rows, 13); // 0..=120 min at 10 min
    assert_eq!(full_steps, 240); // 7200 s / 30 s

    // 2. `--stop-after-hours 0.5` on fixed-step DW: clean early stop, valid HDF, fewer rows/steps.
    let half_out = scratch.path("dw_half.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&fixed_plan),
            "--out",
            text(&half_out),
            "--solver",
            "faer",
            "--stop-after-hours",
            "0.5",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let half_receipt = parse_single_receipt(&stdout, &stderr);
    assert_computed_benchmark_fields(&half_receipt, "dw-half");
    assert_eq!(half_receipt["truncated_hours"], 0.5);
    assert_eq!(half_receipt["engine_report"]["truncated_hours"], 0.5);
    assert_eq!(half_receipt["accuracy_tier"], "unqualified");
    assert_eq!(half_receipt["provenance"]["accuracy_tier"], "unqualified");
    assert!(
        half_receipt["provenance"]["unqualified_features_used"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == TRUNCATED_KEY)
    );
    assert_eq!(base_output_rows(&half_out), 4);
    assert_eq!(half_receipt["timing"]["steps"].as_u64().unwrap(), 60);

    // 3. Non-output-aligned `--stop-after-hours 0.25` (15 min on 10-min output interval, 30 s step).
    let quarter_out = scratch.path("dw_quarter.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&fixed_plan),
            "--out",
            text(&quarter_out),
            "--solver",
            "faer",
            "--stop-after-hours",
            "0.25",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let quarter_receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(quarter_receipt["truncated_hours"], 0.25);
    assert_eq!(base_output_rows(&quarter_out), 2); // 0 min and 10 min
    assert_eq!(quarter_receipt["timing"]["steps"].as_u64().unwrap(), 30);

    // 4. `FAST_UNSTEADY_STOP_AFTER_HOURS` backwards-compatible fallback + `FAST_UNSTEADY_PROGRESS=1`.
    let env_out = scratch.path("dw_env.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&fixed_plan),
            "--out",
            text(&env_out),
            "--solver",
            "faer",
        ],
        &[
            ("FAST_UNSTEADY_STOP_AFTER_HOURS", "0.5"),
            ("FAST_UNSTEADY_PROGRESS", "1"),
        ],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let env_receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(env_receipt["truncated_hours"], 0.5);
    assert_eq!(base_output_rows(&env_out), 4);
    assert!(
        stderr.contains("[progress] loop start") && stderr.contains(" done"),
        "expected [progress] heartbeat lines on stderr:\n{stderr}"
    );

    // 5. CLI `--stop-after-hours` takes precedence over `FAST_UNSTEADY_STOP_AFTER_HOURS`.
    let prec_out = scratch.path("dw_precedence.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&fixed_plan),
            "--out",
            text(&prec_out),
            "--solver",
            "faer",
            "--stop-after-hours",
            "0.5",
        ],
        &[("FAST_UNSTEADY_STOP_AFTER_HOURS", "1.5")],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let prec_receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(prec_receipt["truncated_hours"], 0.5);
    assert_eq!(base_output_rows(&prec_out), 4);

    // 6. Fail-closed refusal when `--stop-after-hours` or env exceeds the 2-hour plan duration.
    for (label, extra_args, extra_envs) in [
        ("cli-exceeds", &["--stop-after-hours", "2.5"][..], &[][..]),
        (
            "env-exceeds",
            &[][..],
            &[("FAST_UNSTEADY_STOP_AFTER_HOURS", "3.0")][..],
        ),
    ] {
        let refused_out = scratch.path(&format!("dw_{label}.hdf"));
        let mut args = vec![
            "solve",
            text(&fixed_plan),
            "--out",
            text(&refused_out),
            "--solver",
            "faer",
        ];
        args.extend_from_slice(extra_args);
        let (code, stdout, stderr) = run_cli(&args, extra_envs);
        assert_eq!(code, Some(3), "{label}: expected exit 3\nstderr={stderr}");
        let refused = parse_single_receipt(&stdout, &stderr);
        assert_eq!(refused["verdict"], "refused", "{label}");
        assert_eq!(refused["output_written"], false, "{label}");
        assert_eq!(refused["refusals"][0]["key"], EXCEEDS_KEY, "{label}");
        assert!(!refused_out.exists(), "{label}: must not write HDF");
    }

    // 7. Courant-stepped 2D DW: `--stop-after-hours 0.5` + `--progress`.
    let courant_full = scratch.path("dw_courant_full.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&courant_plan),
            "--out",
            text(&courant_full),
            "--solver",
            "faer",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let courant_full_receipt = parse_single_receipt(&stdout, &stderr);
    let courant_full_rows = base_output_rows(&courant_full);
    let courant_full_steps = courant_full_receipt["timing"]["steps"].as_u64().unwrap();

    let courant_short = scratch.path("dw_courant_short.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&courant_plan),
            "--out",
            text(&courant_short),
            "--solver",
            "faer",
            "--stop-after-hours",
            "0.5",
            "--progress",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let courant_short_receipt = parse_single_receipt(&stdout, &stderr);
    assert_computed_benchmark_fields(&courant_short_receipt, "dw-courant-short");
    assert_valid_progress_stream(&stderr, "dw-courant-short");
    assert_eq!(courant_short_receipt["truncated_hours"], 0.5);
    assert!(base_output_rows(&courant_short) < courant_full_rows);
    assert!(courant_short_receipt["timing"]["steps"].as_u64().unwrap() < courant_full_steps);
}

#[cfg(feature = "faer")]
#[test]
fn two_d_swe_elm_emits_uniform_timings_memory_progress_and_stop_after_hours() {
    use channel::{SWE_KEY, Scratch, courant, plan, swe, text, wave, write_plan};

    let scratch = Scratch::new("bench-swe");
    let mut fixed_file = plan(&wave(500.0));
    swe(&mut fixed_file);
    let fixed_plan = write_plan(&scratch.path("fixed"), &fixed_file);

    let mut courant_file = plan(&wave(500.0));
    swe(&mut courant_file);
    courant(&mut courant_file);
    let courant_plan = write_plan(&scratch.path("courant"), &courant_file);

    // 1. Full 2-hour fixed-step SWE-ELM with `--progress`.
    let full_out = scratch.path("swe_full.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&fixed_plan),
            "--out",
            text(&full_out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            SWE_KEY,
            "--progress",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let full_receipt = parse_single_receipt(&stdout, &stderr);
    assert_computed_benchmark_fields(&full_receipt, "swe-full");
    assert!(full_receipt["truncated_hours"].is_null());
    assert_valid_progress_stream(&stderr, "swe-full");
    let full_rows = base_output_rows(&full_out);
    let full_steps = full_receipt["timing"]["steps"].as_u64().unwrap();
    assert_eq!(full_rows, 13);
    assert!(full_steps >= 240, "expected >= 240 steps, got {full_steps}");

    // 2. Fixed-step SWE-ELM `--stop-after-hours 0.5`.
    let short_out = scratch.path("swe_short.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&fixed_plan),
            "--out",
            text(&short_out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            SWE_KEY,
            "--stop-after-hours",
            "0.5",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let short_receipt = parse_single_receipt(&stdout, &stderr);
    assert_computed_benchmark_fields(&short_receipt, "swe-short");
    assert_eq!(short_receipt["truncated_hours"], 0.5);
    assert_eq!(short_receipt["engine_report"]["truncated_hours"], 0.5);
    assert_eq!(short_receipt["accuracy_tier"], "unqualified");
    assert!(
        short_receipt["provenance"]["unqualified_features_used"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == TRUNCATED_KEY)
    );
    assert_eq!(base_output_rows(&short_out), 4);
    let short_steps = short_receipt["timing"]["steps"].as_u64().unwrap();
    assert!(
        (60..full_steps).contains(&short_steps),
        "expected 60 <= short_steps ({short_steps}) < full_steps ({full_steps})"
    );

    // 3. Courant-stepped SWE-ELM `--stop-after-hours 0.5` + `--progress`.
    let courant_full = scratch.path("swe_courant_full.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&courant_plan),
            "--out",
            text(&courant_full),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            SWE_KEY,
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let courant_full_receipt = parse_single_receipt(&stdout, &stderr);
    let courant_full_rows = base_output_rows(&courant_full);
    let courant_full_steps = courant_full_receipt["timing"]["steps"].as_u64().unwrap();

    let courant_short = scratch.path("swe_courant_short.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&courant_plan),
            "--out",
            text(&courant_short),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            SWE_KEY,
            "--stop-after-hours",
            "0.5",
            "--progress",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let courant_short_receipt = parse_single_receipt(&stdout, &stderr);
    assert_computed_benchmark_fields(&courant_short_receipt, "swe-courant-short");
    assert_valid_progress_stream(&stderr, "swe-courant-short");
    assert_eq!(courant_short_receipt["truncated_hours"], 0.5);
    assert!(base_output_rows(&courant_short) < courant_full_rows);
    assert!(courant_short_receipt["timing"]["steps"].as_u64().unwrap() < courant_full_steps);

    // 4. Fail-closed refusal when `--stop-after-hours` exceeds the 2-hour SWE-ELM plan duration.
    let refused_out = scratch.path("swe_refused.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&fixed_plan),
            "--out",
            text(&refused_out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            SWE_KEY,
            "--stop-after-hours",
            "3.0",
        ],
        &[],
    );
    assert_eq!(code, Some(3), "expected exit 3\nstderr={stderr}");
    let refused = parse_single_receipt(&stdout, &stderr);
    assert_eq!(refused["verdict"], "refused");
    assert_eq!(refused["output_written"], false);
    assert_eq!(refused["refusals"][0]["key"], EXCEEDS_KEY);
    assert!(!refused_out.exists(), "refused solve must not create HDF");
}
