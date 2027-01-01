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
#[allow(dead_code)]
#[path = "common/fv_channel.rs"]
mod fv_channel;

use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, compound_strings_dataset, f32_dataset, i32_dataset,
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
    let delegated = engine["gpu_amg"]["cpu_delegated_solves"].as_u64().unwrap();
    let expected_cells = (channel::LONG * channel::WIDE) as u64;
    assert_eq!(engine["gpu_amg"]["gpu_solves"], 0);
    assert!(delegated > 0);
    assert_eq!(engine["gpu_amg"]["execution_backend"], "cpu_delegated");
    assert_eq!(engine["gpu_amg"]["delegated_to_cpu_reason"], "below_min_n");
    assert_eq!(engine["gpu_amg"]["max_delegated_n"], expected_cells);
    assert_eq!(receipt.get("device"), Some(&Value::Null));
    assert_eq!(receipt["execution_backend"], "cpu_delegated");
    let note = receipt["device_note"]
        .as_str()
        .expect("device_note explains CPU delegation");
    assert!(
        note.contains("CPU AMG")
            && note.contains(&delegated.to_string())
            && note.contains(&expected_cells.to_string())
            && note.contains("min_n=4096"),
        "{note}"
    );
    assert_eq!(engine["gpu_amg"]["device_note"], note);
    assert_eq!(
        receipt["gpu_delegation"],
        serde_json::json!({
            "reason": "below_min_n",
            "gpu_solves": 0,
            "cpu_delegated_solves": delegated,
            "min_n": 4096,
            "max_delegated_n": expected_cells,
        })
    );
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
    assert_eq!(
        receipt["execution_backend"], "cpu",
        "{label}: CPU-only solver must report execution_backend: \"cpu\", got {}",
        receipt["execution_backend"]
    );
    assert!(
        receipt["device_note"].is_null(),
        "{label}: CPU-only solver must report device_note: null, got {}",
        receipt["device_note"]
    );
    assert!(
        receipt["gpu_delegation"].is_null(),
        "{label}: CPU-only solver must report gpu_delegation: null, got {}",
        receipt["gpu_delegation"]
    );
}

fn parse_progress_lines(stderr: &str) -> Vec<Value> {
    let mut lines = Vec::new();
    for line in stderr.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let parsed: Value = serde_json::from_str(trimmed)
            .unwrap_or_else(|e| panic!("torn or invalid JSON on stderr ({e}): {trimmed}"));
        if parsed["schema"] == "fast-unsteady-progress/v1" {
            lines.push(parsed);
        }
    }
    lines
}

fn phase_rank(phase: &str) -> usize {
    match phase {
        "read" => 0,
        "setup" => 1,
        "solve" => 2,
        "write" => 3,
        other => panic!("unexpected progress phase {other:?}"),
    }
}

fn assert_valid_progress_stream(stderr: &str, label: &str) {
    let lines = parse_progress_lines(stderr);
    assert!(
        lines.len() >= 5,
        "{label}: expected phased read/setup/solve/write progress lines on stderr, got {lines:?}\nstderr:\n{stderr}"
    );
    let mut seen_phases = [false; 4];
    let mut prev_rank = 0usize;
    let mut prev_wall = -1.0_f64;
    let mut prev_write_frac = -1.0_f64;
    for (idx, line) in lines.iter().enumerate() {
        let phase = line["phase"]
            .as_str()
            .unwrap_or_else(|| panic!("{label}: line {idx} missing phase: {line}"));
        let rank = phase_rank(phase);
        assert!(
            rank >= prev_rank,
            "{label}: phase went backward from {} to {phase} at line {idx}: {line}",
            ["read", "setup", "solve", "write"][prev_rank]
        );
        prev_rank = rank;
        seen_phases[rank] = true;

        let wall = line["wall_seconds"]
            .as_f64()
            .unwrap_or_else(|| panic!("{label}: line {idx} missing wall_seconds: {line}"));
        assert!(
            wall.is_finite() && wall >= 0.0 && wall >= prev_wall,
            "{label}: non-monotonic wall_seconds ({wall} < {prev_wall}) at line {idx}: {line}"
        );
        prev_wall = wall;

        if phase == "read" || phase == "setup" {
            assert_eq!(line["steps"], 0, "{label}: {phase} line {idx}: {line}");
            assert_eq!(
                line["sim_hours"].as_f64(),
                Some(0.0),
                "{label}: {phase} line {idx}: {line}"
            );
        }
        if phase != "setup" {
            assert!(
                line.get("warmup").is_none() || line["warmup"] == false,
                "{label}: warmup outside setup on line {idx}: {line}"
            );
        }
        if phase != "write" {
            assert!(
                line.get("write_fraction").is_none() || line["write_fraction"].is_null(),
                "{label}: write_fraction outside write on line {idx}: {line}"
            );
        } else if let Some(frac) = line.get("write_fraction").and_then(Value::as_f64) {
            assert!(
                frac.is_finite() && (0.0..=1.0).contains(&frac) && frac >= prev_write_frac,
                "{label}: invalid write_fraction {frac} (prev {prev_write_frac}) on line {idx}: {line}"
            );
            prev_write_frac = frac;
        }
        let is_last = idx + 1 == lines.len();
        assert_eq!(
            line["done"],
            is_last,
            "{label}: line {idx}/{} done mismatch: {line}",
            lines.len()
        );
    }
    assert_eq!(
        seen_phases,
        [true, true, true, true],
        "{label}: expected all four phases [read, setup, solve, write], saw {seen_phases:?}\nlines={lines:?}"
    );
    let first = lines.first().unwrap();
    let last = lines.last().unwrap();
    assert_eq!(first["phase"], "read", "{label}: first line {first}");
    assert_eq!(first["done"], false, "{label}: first line {first}");
    assert_eq!(first["steps"], 0, "{label}: first line {first}");
    assert_eq!(last["phase"], "write", "{label}: last line {last}");
    assert_eq!(last["done"], true, "{label}: last line {last}");
    assert_eq!(
        last["write_fraction"].as_f64(),
        Some(1.0),
        "{label}: last line write_fraction == 1.0: {last}"
    );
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
    assert!(full_receipt["execution_backend"].is_null());
    assert!(full_receipt["device_note"].is_null());
    assert!(full_receipt["gpu_delegation"].is_null());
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

fn add_fd_plan_params(file: &mut File, warmup_steps: i32) {
    if let Some((_, attrs)) = file
        .group_attrs
        .iter_mut()
        .find(|(p, _)| p == "Plan Data/Plan Parameters")
    {
        let extra = [
            attr_str("1D Methodology", "Finite Difference"),
            attr_i32("1D-2D Number of Warmup Steps", warmup_steps),
            attr_str("Pardiso Solver", "False"),
            attr_f32("1D Flow Tolerance", 0.0),
            attr_f32("1D Maximum Water Surface Error To Abort", 100.0),
            attr_f32("1D Theta Warmup", 1.0),
            attr_i32("1D Maximum Iterations Without Improvement", 0),
            attr_f32("1D Storage Area Elevation Tolerance", 0.05),
            attr_str("HDF Write Warmup", "False"),
        ];
        for attr in extra {
            attrs.retain(|a| a.name != attr.name);
            attrs.push(attr);
        }
    }
}

/// Synthetic computed 1D FD 3-section rectangular channel (derived from `fv_channel` with
/// Finite Difference methodology and full 6x6 skyline arrays, plus configurable warm-up steps).
fn write_synthetic_fd_channel(dir: &Path, warmup_steps: i32) -> PathBuf {
    fv_channel::write_with(dir, |file| {
        add_fd_plan_params(file, warmup_steps);
        let pre = "Geometry/GeomPreprocess";
        let sk = format!("{pre}/Skyline");
        file.datasets.extend([
            i32_dataset(&format!("{sk}/IROWZSA"), &[0], &[], vec![]),
            i32_dataset(&format!("{sk}/IDIA"), &[6], &[1, 3, 7, 13, 21, 31], vec![]),
            i32_dataset(&format!("{sk}/ILEFT"), &[6], &[0, 1, 2, 3, 4, 5], vec![]),
            i32_dataset(&format!("{sk}/IHIGH"), &[6], &[0, 1, 2, 3, 4, 5], vec![]),
            i32_dataset(&format!("{sk}/IRIGHT"), &[6], &[5, 4, 3, 2, 1, 0], vec![]),
            i32_dataset(&format!("{sk}/ICSPRW"), &[6], &[1, 1, 1, 1, 1, 1], vec![]),
            i32_dataset(&format!("{sk}/ICIDX"), &[2], &[1, 1], vec![]),
            i32_dataset(&format!("{sk}/ICSP"), &[1], &[1], vec![]),
            i32_dataset(
                &format!("{pre}/NODE2ICS/NODE2IBC"),
                &[3],
                &[0, 0, 0],
                vec![],
            ),
            i32_dataset(
                &format!("{pre}/NODE2ICS/NODE2NRC"),
                &[3],
                &[0, 0, 0],
                vec![],
            ),
        ]);
    })
}

#[test]
fn one_d_fd_computed_emits_phased_progress_with_warmup_and_handles_refusal_and_bad_out() {
    let dir = std::env::temp_dir().join(format!("fu-progress-fd1d-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Computed 1D FD solve with 2 warm-up steps: full read -> setup (warmup:true) -> solve -> write.
    let plan = write_synthetic_fd_channel(&dir.join("fd_plan"), 2);
    let plan_s = plan.to_str().unwrap();
    let out = dir.join("fd_out.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            plan_s,
            "--out",
            out.to_str().unwrap(),
            "--progress",
        ],
        &[],
    );
    assert!(
        matches!(code, Some(0 | 4)),
        "code={code:?}\n{stdout}\n{stderr}"
    );
    let receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(receipt["engine_report"]["engine"], "fd1d");
    assert_eq!(receipt["engine_report"]["route"], "fd1d");
    assert_valid_progress_stream(&stderr, "fd1d-computed");
    let lines = parse_progress_lines(&stderr);
    assert!(
        lines
            .iter()
            .any(|l| l["phase"] == "setup" && l.get("warmup") == Some(&Value::Bool(true))),
        "expected setup line with warmup:true for 1D FD warm-up: {lines:?}"
    );

    // 2. Placeholder 1D FD with `--progress`: read -> write (done: true), no fake setup/solve.
    let ph_plan = write_synthetic_1d_bundle(&dir.join("ph_plan"));
    let ph_out = dir.join("ph_out.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            ph_plan.to_str().unwrap(),
            "--out",
            ph_out.to_str().unwrap(),
            "--placeholder",
            "--progress",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "code={code:?}\n{stderr}");
    let _ = parse_single_receipt(&stdout, &stderr);
    let ph_lines = parse_progress_lines(&stderr);
    assert!(ph_lines.len() >= 2, "{ph_lines:?}");
    assert_eq!(ph_lines.first().unwrap()["phase"], "read");
    assert_eq!(ph_lines.last().unwrap()["phase"], "write");
    assert_eq!(ph_lines.last().unwrap()["done"], true);
    assert_eq!(
        ph_lines.last().unwrap()["write_fraction"].as_f64(),
        Some(1.0)
    );
    assert!(
        !ph_lines
            .iter()
            .any(|l| matches!(l["phase"].as_str(), Some("setup" | "solve"))),
        "placeholder should not emit setup/solve lines: {ph_lines:?}"
    );

    // 3. Refused plan with `--progress`: clean exit 3, ONLY `read` lines (no `setup`/`solve`/`write`,
    //    no `done: true`, no output file).
    let refused_out = dir.join("refused.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            plan_s,
            "--out",
            refused_out.to_str().unwrap(),
            "--stop-after-hours",
            "10.0",
            "--progress",
        ],
        &[],
    );
    assert_eq!(code, Some(3), "expected exit 3\n{stdout}\n{stderr}");
    let refused = parse_single_receipt(&stdout, &stderr);
    assert_eq!(refused["verdict"], "refused");
    assert!(!refused_out.exists());
    let ref_lines = parse_progress_lines(&stderr);
    assert!(
        !ref_lines.is_empty(),
        "expected read progress line before refusal"
    );
    for line in &ref_lines {
        assert_eq!(
            line["phase"], "read",
            "unexpected non-read line on refusal: {line}"
        );
        assert_eq!(
            line["done"], false,
            "refused run must not emit done:true: {line}"
        );
    }

    // 4. Bad output path (missing parent directory): runs read -> setup -> solve -> write and fails
    //    cleanly with exit 1, valid JSON lines up to failure, and NO `done: true`.
    let bad_out = dir.join("missing_subdir").join("out.hdf");
    let (code, _stdout, stderr) = run_cli(
        &[
            "solve",
            plan_s,
            "--out",
            bad_out.to_str().unwrap(),
            "--progress",
        ],
        &[],
    );
    assert_eq!(
        code,
        Some(1),
        "expected exit 1 on missing output dir\n{stderr}"
    );
    assert!(!bad_out.exists());
    let fail_lines = parse_progress_lines(&stderr);
    assert!(
        fail_lines.iter().any(|l| l["phase"] == "write"),
        "expected progress up to write before I/O failure: {fail_lines:?}"
    );
    assert!(
        fail_lines.iter().all(|l| l["done"] == false),
        "failed run must never emit done:true: {fail_lines:?}"
    );

    // 5. Existing output path refuses before bundle open (exit 1, zero torn JSON, no done:true).
    let (code, _stdout, stderr) = run_cli(
        &[
            "solve",
            plan_s,
            "--out",
            out.to_str().unwrap(),
            "--progress",
        ],
        &[],
    );
    assert_eq!(
        code,
        Some(1),
        "expected exit 1 on existing output\n{stderr}"
    );
    let dup_lines = parse_progress_lines(&stderr);
    assert!(
        dup_lines.iter().all(|l| l["done"] == false),
        "{dup_lines:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "faer")]
#[test]
fn progress_flag_is_bit_identical_and_marks_warmup_across_fv_dw_and_swe() {
    use channel::{
        PARAMETERS, SWE_KEY, Scratch, f32_attr, i32_attr, plan, set, swe, text, wave, write_plan,
    };

    let scratch = Scratch::new("progress-bit-identical");

    // 1. 1D FV bit-for-bit invariance + warm-up marker.
    let fv_plan = fv_channel::write_with(&scratch.path("fv_warm"), |file| {
        if let Some((_, attrs)) = file
            .group_attrs
            .iter_mut()
            .find(|(p, _)| p == "Plan Data/Plan Parameters")
        {
            attrs.retain(|a| a.name != "1D-2D Number of Warmup Steps");
            attrs.push(attr_i32("1D-2D Number of Warmup Steps", 2));
        }
    });
    let fv_plain = scratch.path("fv_plain.hdf");
    let fv_prog = scratch.path("fv_prog.hdf");
    for (out, with_prog) in [(&fv_plain, false), (&fv_prog, true)] {
        let mut args = vec![
            "solve",
            text(&fv_plan),
            "--out",
            text(out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            "solver.faer_fv_stage",
        ];
        if with_prog {
            args.push("--progress");
        }
        let (code, stdout, stderr) = run_cli(&args, &[]);
        assert!(
            matches!(code, Some(0 | 4)),
            "fv code={code:?}\n{stdout}\n{stderr}"
        );
        let _ = parse_single_receipt(&stdout, &stderr);
        if with_prog {
            assert_valid_progress_stream(&stderr, "fv1d-warm");
            let lines = parse_progress_lines(&stderr);
            assert!(
                lines
                    .iter()
                    .any(|l| l["phase"] == "setup" && l.get("warmup") == Some(&Value::Bool(true))),
                "expected warmup:true under setup for 1D FV: {lines:?}"
            );
        } else {
            assert!(parse_progress_lines(&stderr).is_empty(), "{stderr}");
        }
    }
    assert_eq!(
        std::fs::read(&fv_plain).unwrap(),
        std::fs::read(&fv_prog).unwrap(),
        "1D FV output HDF must be bit-for-bit identical with vs without --progress"
    );

    // 2. 2D DW with warm-up: bit-for-bit invariance + warmup:true under setup.
    let mut dw_file = plan(&wave(500.0));
    set(
        &mut dw_file,
        PARAMETERS,
        f32_attr("2D Initial Conditions Ramp Up Time (hrs)", &[0.05]),
    );
    set(
        &mut dw_file,
        PARAMETERS,
        attr_i32("1D-2D Number of Warmup Steps", 2),
    );
    let dw_plan = write_plan(&scratch.path("dw_warm"), &dw_file);
    let dw_plain = scratch.path("dw_plain.hdf");
    let dw_prog = scratch.path("dw_prog.hdf");
    for (out, with_prog) in [(&dw_plain, false), (&dw_prog, true)] {
        let mut args = vec![
            "solve",
            text(&dw_plan),
            "--out",
            text(out),
            "--solver",
            "faer",
            "--stop-after-hours",
            "0.25",
        ];
        if with_prog {
            args.push("--progress");
        }
        let (code, stdout, stderr) = run_cli(&args, &[]);
        assert!(
            matches!(code, Some(0 | 4)),
            "dw code={code:?}\n{stdout}\n{stderr}"
        );
        let _ = parse_single_receipt(&stdout, &stderr);
        if with_prog {
            assert_valid_progress_stream(&stderr, "dw-warm");
            let lines = parse_progress_lines(&stderr);
            assert!(
                lines
                    .iter()
                    .any(|l| l["phase"] == "setup" && l.get("warmup") == Some(&Value::Bool(true))),
                "expected warmup:true under setup for 2D DW: {lines:?}"
            );
        } else {
            assert!(parse_progress_lines(&stderr).is_empty(), "{stderr}");
        }
    }
    assert_eq!(
        std::fs::read(&dw_plain).unwrap(),
        std::fs::read(&dw_prog).unwrap(),
        "2D DW output HDF must be bit-for-bit identical with vs without --progress"
    );

    // 3. 2D SWE-ELM with warm-up: bit-for-bit invariance + warmup:true under setup.
    let mut swe_file = plan(&wave(500.0));
    swe(&mut swe_file);
    set(
        &mut swe_file,
        PARAMETERS,
        f32_attr("2D Initial Conditions Ramp Up Time (hrs)", &[0.05]),
    );
    set(
        &mut swe_file,
        PARAMETERS,
        i32_attr("2D Number of Time Slices", &[1]),
    );
    let swe_plan = write_plan(&scratch.path("swe_warm"), &swe_file);
    let swe_plain = scratch.path("swe_plain.hdf");
    let swe_prog = scratch.path("swe_prog.hdf");
    for (out, with_prog) in [(&swe_plain, false), (&swe_prog, true)] {
        let mut args = vec![
            "solve",
            text(&swe_plan),
            "--out",
            text(out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            SWE_KEY,
            "--stop-after-hours",
            "0.25",
        ];
        if with_prog {
            args.push("--progress");
        }
        let (code, stdout, stderr) = run_cli(&args, &[]);
        assert!(
            matches!(code, Some(0 | 4)),
            "swe code={code:?}\n{stdout}\n{stderr}"
        );
        let _ = parse_single_receipt(&stdout, &stderr);
        if with_prog {
            assert_valid_progress_stream(&stderr, "swe-warm");
            let lines = parse_progress_lines(&stderr);
            assert!(
                lines
                    .iter()
                    .any(|l| l["phase"] == "setup" && l.get("warmup") == Some(&Value::Bool(true))),
                "expected warmup:true under setup for 2D SWE-ELM: {lines:?}"
            );
        } else {
            assert!(parse_progress_lines(&stderr).is_empty(), "{stderr}");
        }
    }
    assert_eq!(
        std::fs::read(&swe_plain).unwrap(),
        std::fs::read(&swe_prog).unwrap(),
        "2D SWE-ELM output HDF must be bit-for-bit identical with vs without --progress"
    );
}

/// Synthetic coupled 1D FD + 2D DW plan (`1d_2d_direct_diffusion_wave`): the upstream end of a
/// 3-section 1D FD reach connects directly to the downstream perimeter faces of the synthetic 2D
/// channel mesh.
#[cfg(feature = "faer")]
fn write_synthetic_coupled_1d_2d(dir: &Path) -> PathBuf {
    use channel::{INFORMATION, LONG, PARAMETERS, WIDE, f32_attr, i32_attr, plan, set, wave};

    const RELEASE: &str = "HEC-RAS 7.0.2 October 2026";
    let mut file = plan(&wave(40.0));
    add_fd_plan_params(&mut file, 0);
    set(&mut file, PARAMETERS, attr_str("2D Only", "False"));
    set(
        &mut file,
        PARAMETERS,
        attr_i32("1D-2D Maximum Iterations", 0),
    );
    set(
        &mut file,
        PARAMETERS,
        attr_f32("1D-2D Flow Tolerance", 0.01),
    );
    set(
        &mut file,
        PARAMETERS,
        attr_f32("1D-2D Minimum Flow Tolerance", 1.0),
    );
    set(
        &mut file,
        PARAMETERS,
        attr_f32("1D-2D Water Surface Tolerance", 0.01),
    );
    set(
        &mut file,
        PARAMETERS,
        attr_f32("1D Water Surface Elevation Tolerance", 0.0001),
    );
    set(&mut file, PARAMETERS, attr_i32("1D Maximum Iterations", 40));
    set(
        &mut file,
        PARAMETERS,
        attr_str("Friction Slope Average Method (XS)", "Average Conveyance"),
    );
    set(
        &mut file,
        INFORMATION,
        attr_str("Simulation End Time", "01Jan2020 00:10:00"),
    );
    set(
        &mut file,
        INFORMATION,
        attr_str("Computation Time Step Base", "30SEC"),
    );
    set(
        &mut file,
        INFORMATION,
        attr_str("Base Output Interval", "5MIN"),
    );

    // Replace the mesh's Normal Depth outlet BC with the direct reach-end attachment.
    file.datasets.retain(|d| {
        d.name != "Geometry/GeomPreprocess/Reach Connections/ICSU"
            && !d.name.contains("Normal Depths/2D: Mesh BCLine: Out")
    });
    // Rewrite BC lines table to list only `In` (the outlet faces now attach to the 1D reach).
    let bc_lines_path = "Geometry/Boundary Condition Lines/Attributes";
    file.datasets.retain(|d| d.name != bc_lines_path);
    file.datasets.push(compound_strings_dataset(
        bc_lines_path,
        &[("Name", 16), ("SA-2D", 16), ("Type", 16)],
        &[vec!["In".into(), "Mesh".into(), "External".into()]],
    ));

    // Attach 1D reach upstream end (RS 200) to the 2D mesh's downstream faces (across[LONG]).
    // In `channel::plan`, across[i] has WIDE faces starting at i * WIDE:
    // for LONG = 10, WIDE = 2, across[10] = [20, 21], points = [(10,0)=10, (10,1)=21, (10,2)=32].
    let attach_faces: Vec<i32> = (0..WIDE).map(|j| (LONG * WIDE + j) as i32).collect();
    let attach_points: Vec<i32> = (0..=WIDE).map(|j| (LONG + (LONG + 1) * j) as i32).collect();
    let attach_fracs: Vec<f32> = (0..=WIDE).map(|j| j as f32 / WIDE as f32).collect();
    file.group_attrs.push((
        "Geometry/2D Flow Areas/Mesh/Reach Connections/Channel Reach 200".into(),
        vec![
            attr_str("River", "Channel"),
            attr_str("Reach", "Reach"),
            attr_str("River Station", "200"),
            i32_attr("Face Indexes", &attach_faces),
            i32_attr("Face Point Indexes", &attach_points),
            f32_attr("Face Point Fraction Along XS", &attach_fracs),
        ],
    ));
    file.datasets.push(compound_strings_dataset(
        "Geometry/River Centerlines/Attributes",
        &[
            ("River Name", 16),
            ("Reach Name", 16),
            ("US Type", 16),
            ("US Name", 16),
            ("DS Type", 16),
            ("DS Name", 16),
        ],
        &[vec![
            "Channel".into(),
            "Reach".into(),
            "2D Flow Area".into(),
            "Mesh".into(),
            "External".into(),
            String::new(),
        ]],
    ));

    // 3-section rectangular channel matching the mesh outlet bed elevation (~97.0 ft).
    let pre = "Geometry/GeomPreprocess";
    let rc = format!("{pre}/Reach Connections");
    let sk = format!("{pre}/Skyline");
    let tables = "Geometry/Cross Sections/Property Tables";
    file.group_attrs
        .push((sk.clone(), vec![attr_i32("NROW", 6)]));
    file.datasets.push(compound_strings_dataset(
        "Geometry/Cross Sections/Attributes",
        &[("River", 16), ("Reach", 16), ("RS", 8), ("Name", 16)],
        &["200", "100", "0"].map(|rs| vec!["Channel".into(), "Reach".into(), rs.into(), "".into()]),
    ));
    file.datasets.push(compound_strings_dataset(
        &format!("{pre}/Node Info/Node Attributes"),
        &[
            ("River", 16),
            ("Reach", 16),
            ("Station", 8),
            ("Name", 16),
            ("Type", 16),
        ],
        &["200", "100", "0"].map(|rs| {
            vec![
                "Channel".into(),
                "Reach".into(),
                rs.into(),
                String::new(),
                "Cross Section".into(),
            ]
        }),
    ));
    for (key, value) in [
        ("ICSU", 1),
        ("ICSD", 3),
        ("IUSTYP", 5),
        ("IDSTYP", 0),
        ("NUCON", 1),
        ("NDCON", 0),
        ("NNUCON", 1),
        ("NNDCON", 0),
        ("IRUCON", -1),
    ] {
        file.datasets
            .push(i32_dataset(&format!("{rc}/{key}"), &[1], &[value], vec![]));
    }
    file.datasets.push(i32_dataset(
        &format!("{pre}/Storage Areas/NSAC"),
        &[1],
        &[1],
        vec![],
    ));
    for key in ["QSIGNU", "QSIGND"] {
        file.datasets
            .push(f32_dataset(&format!("{rc}/{key}"), &[1], &[0.0], vec![]));
    }
    file.datasets.extend([
        i32_dataset(
            &format!("{pre}/NODE2ICS/ICS2NODE"),
            &[3],
            &[1, 2, 3],
            vec![],
        ),
        i32_dataset(
            &format!("{pre}/NODE2ICS/NODE2ICS"),
            &[3],
            &[1, 2, 3],
            vec![],
        ),
        i32_dataset(
            &format!("{pre}/NODE2ICS/NODE2IBC"),
            &[3],
            &[0, 0, 0],
            vec![],
        ),
        i32_dataset(
            &format!("{pre}/NODE2ICS/NODE2NRC"),
            &[3],
            &[0, 0, 0],
            vec![],
        ),
        i32_dataset(&format!("{sk}/IROWZ"), &[3], &[2, 4, 6], vec![]),
        i32_dataset(&format!("{sk}/IROWZSA"), &[1], &[0], vec![]),
        i32_dataset(&format!("{sk}/IDIA"), &[6], &[1, 3, 7, 13, 21, 31], vec![]),
        i32_dataset(&format!("{sk}/ILEFT"), &[6], &[0, 1, 2, 3, 4, 5], vec![]),
        i32_dataset(&format!("{sk}/IHIGH"), &[6], &[0, 1, 2, 3, 4, 5], vec![]),
        i32_dataset(&format!("{sk}/IRIGHT"), &[6], &[5, 4, 3, 2, 1, 0], vec![]),
        i32_dataset(&format!("{sk}/ICSPRW"), &[6], &[1, 1, 1, 1, 1, 1], vec![]),
        i32_dataset(&format!("{sk}/ICIDX"), &[2], &[1, 1], vec![]),
        i32_dataset(&format!("{sk}/ICSP"), &[1], &[1], vec![]),
    ]);
    let bed = 97.0_f32;
    for (key, v) in [
        ("ZSTRT", bed + 1.0),
        ("ZINC", 1.0),
        ("ZMN", bed),
        ("ELV", bed + 10.0),
        ("Z_OB_Store", bed + 10.0),
        ("Top of Pilot Channel", 3.4e38),
        ("Priessman Elevation", 3.4e38),
        ("SLGCH", 100.0),
        ("SLGV", 100.0),
    ] {
        file.datasets.push(f32_dataset(
            &format!("{pre}/XSEC Properties/{key}"),
            &[3],
            &[v; 3],
            vec![],
        ));
    }
    let rows: Vec<f32> = (0..=10)
        .flat_map(|i| {
            let depth = i as f32;
            let mut row = [0.0; 23];
            row[0] = bed + depth;
            row[2] = 200.0 * depth;
            row[11] = 200.0 + 2.0 * depth;
            row[14] = 0.03;
            row[8] = 1.486 / row[14] * row[2] * (row[2] / row[11]).powf(2.0 / 3.0);
            row[16] = 200.0;
            row[20] = 1.0;
            row
        })
        .collect();
    file.datasets.extend([
        i32_dataset(
            &format!("{tables}/XSEC Info"),
            &[3, 3],
            &[0, 11, 0, 11, 11, 0, 22, 11, 0],
            vec![],
        ),
        f32_dataset(
            &format!("{tables}/XSEC Value"),
            &[33, 23],
            &rows.repeat(3),
            vec![],
        ),
        f32_dataset(
            "Event Conditions/Unsteady/Boundary Conditions/Stage Hydrographs/Outlet",
            &[2, 2],
            &[0.0, bed + 2.0, 1.0, bed + 2.0],
            vec![
                attr_i32("Node Index", 3),
                attr_str("River", "Channel"),
                attr_str("Reach", "Reach"),
                attr_str("RS", "0"),
                attr_str("Data Type", "INST-VAL"),
                attr_str("Interval", "Days"),
            ],
        ),
    ]);

    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("Coupled.p01.tmp.hdf");
    write_new(&file, &path).unwrap();
    let boundary = format!(
        "{RELEASE}\r\nInitial Conditions Flow Information\r\n1\r\n40 1\r\n\
         Flow and Seasonal Roughness Flag (plan)\r\nF F\r\n2 0 0\r\n\
         1 99.0 0\r\n3.1E+38\r\n1 1 0 0\r\n\
         Project Title, Plan Title and Plan ShortID\r\nChannel\r\nChannel\r\nCHANNEL\r\n\
         Job Control Information\r\n  Computation Interval  = 30SEC\r\n\
         \x20 Instantaneous Profile = 5MIN\r\n  Hydrograph Interval   = 5MIN\r\n"
    );
    std::fs::write(dir.join("Coupled.b01"), boundary).unwrap();
    let nodes = [200, 100, 0].map(|station| {
        format!(
            "NODE   1{:<16}{station:8}{:8}{:8}{:8}\n1 F\n4\n\
             {x0:8}{top:8}{x0:8}{bed:8}{x1:8}{bed:8}{x1:8}{top:8}\n\
             Section - XS Manning's/Roughness Data\n1 F F 0\n{x0:8}     .03\n\
             {x0:8}{x0:8}{x0:8}{x0:8}       F       F{x0:8}{x1:8}       F       F{x0:8}{x0:8}{x0:8}{x0:8}\n\
             0 0 F\n0 F\n      .5     .47      20\n",
            "Channel",
            100,
            100,
            100,
            x0 = 0,
            x1 = 200,
            bed = 97,
            top = 107,
        )
    });
    let x = format!(
        "{RELEASE}\nSection - Arrays Sizes\nCHANNEL\n 1 3\n\
         Section - XS Data\n{}{}{}",
        nodes[0], nodes[1], nodes[2]
    );
    std::fs::write(dir.join("Coupled.x01"), x).unwrap();
    path
}

#[cfg(feature = "faer")]
#[test]
fn coupled_1d_2d_emits_phased_progress_in_order() {
    use channel::{Scratch, text};

    let scratch = Scratch::new("progress-coupled");
    let plan = write_synthetic_coupled_1d_2d(&scratch.path("plan"));
    let out = scratch.path("coupled.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&plan),
            "--out",
            text(&out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            "geometry.direct_1d_2d_interface",
            "--progress",
        ],
        &[],
    );
    assert!(
        matches!(code, Some(0 | 4)),
        "coupled code={code:?}\nstdout={stdout}\nstderr={stderr}"
    );
    let receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(
        receipt["engine_report"]["route"],
        "1d_2d_direct_diffusion_wave"
    );
    assert_valid_progress_stream(&stderr, "coupled-1d-2d");
}

#[cfg(feature = "faer")]
#[test]
fn courant_stop_after_hours_keeps_total_hours_consistent_across_setup_and_solve() {
    use channel::{Scratch, courant, plan, text, wave, write_plan};

    let scratch = Scratch::new("courant-total-hours");
    let fixed_plan = write_plan(&scratch.path("fixed"), &plan(&wave(500.0)));
    let mut courant_file = plan(&wave(500.0));
    courant(&mut courant_file);
    let courant_plan = write_plan(&scratch.path("courant"), &courant_file);

    // 0.01 h = 36 s on a 30 s base step:
    // - Courant caps to 36 s (0.01 h) in setup, solve, and write.
    // - Fixed-step aligns up to 60 s (60/3600 h) in setup, solve, and write.
    for (label, input, expected_hours) in [
        ("courant-0.01h", &courant_plan, 36.0 / 3600.0),
        ("fixed-0.01h", &fixed_plan, 60.0 / 3600.0),
    ] {
        let out = scratch.path(&format!("{label}.hdf"));
        let (code, stdout, stderr) = run_cli(
            &[
                "solve",
                text(input),
                "--out",
                text(&out),
                "--solver",
                "faer",
                "--stop-after-hours",
                "0.01",
                "--progress",
            ],
            &[],
        );
        assert!(
            matches!(code, Some(0 | 4)),
            "{label}: code={code:?}\n{stdout}\n{stderr}"
        );
        let _ = parse_single_receipt(&stdout, &stderr);
        assert_valid_progress_stream(&stderr, label);
        let lines = parse_progress_lines(&stderr);
        for line in lines.iter().filter(|l| l["phase"] != "read") {
            let total = line["total_hours"].as_f64().unwrap();
            assert!(
                (total - expected_hours).abs() < 1e-12,
                "{label}: expected total_hours={expected_hours}, got {total} on line {line}"
            );
        }
    }
}

#[cfg(feature = "faer")]
#[test]
fn slab_run_emits_read_setup_solve_and_write_progress_lines() {
    use channel::{Scratch, courant, plan, text, wave, write_plan};

    let scratch = Scratch::new("slab-progress");
    let mut stepping = plan(&wave(500.0));
    courant(&mut stepping);
    let plan = write_plan(&scratch.path("plan"), &stepping);
    let state = scratch.path("end.state");
    let out = scratch.path("unused.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&plan),
            "--out",
            text(&out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            "run.slab_checkpoint",
            "--progress",
        ],
        &[
            ("FAST_UNSTEADY_STATE_OUT", text(&state)),
            ("FAST_UNSTEADY_SLAB_END_HOURS", "1"),
        ],
    );
    assert_eq!(code, Some(0), "slab code={code:?}\n{stdout}\n{stderr}");
    let receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(receipt["verdict"], "slab_state_written");
    assert!(
        receipt["timings"]["solve_s"]
            .as_f64()
            .is_some_and(|s| s.is_finite() && s >= 0.0),
        "expected measured solve_s on slab receipt: {}",
        receipt["timings"]
    );
    assert!(state.exists() && !out.exists());

    let lines = parse_progress_lines(&stderr);
    assert!(lines.len() >= 5, "expected phased slab lines: {lines:?}");
    let mut seen = [false; 4];
    let mut prev_rank = 0usize;
    let mut prev_wall = -1.0_f64;
    for (idx, line) in lines.iter().enumerate() {
        let phase = line["phase"].as_str().expect("phase");
        let rank = phase_rank(phase);
        assert!(rank >= prev_rank, "phase regressed at {idx}: {line}");
        prev_rank = rank;
        seen[rank] = true;
        let wall = line["wall_seconds"].as_f64().expect("wall_seconds");
        assert!(wall >= prev_wall, "wall_seconds regressed at {idx}: {line}");
        prev_wall = wall;
        // Slab writes binary checkpoint files rather than HDF5; never fabricate write_fraction.
        assert!(
            line.get("write_fraction").is_none(),
            "slab run must not fabricate write_fraction: {line}"
        );
        let is_last = idx + 1 == lines.len();
        assert_eq!(line["done"], is_last, "line {idx}: {line}");
    }
    assert_eq!(seen, [true, true, true, true], "lines={lines:?}");
    let last = lines.last().unwrap();
    assert_eq!(last["phase"], "write", "{last}");
    assert_eq!(last["done"], true, "{last}");
    assert!(last["steps"].as_u64().is_some_and(|n| n > 0), "{last}");
    assert!(
        (last["sim_hours"].as_f64().unwrap() - 1.0).abs() < 1e-6,
        "{last}"
    );
    assert!(
        (last["total_hours"].as_f64().unwrap() - 2.0).abs() < 1e-12,
        "{last}"
    );
}

#[cfg(feature = "faer")]
#[test]
fn capabilities_threading_matches_solve_threads_across_routes() {
    use channel::{SWE_KEY, Scratch, plan, swe, text, wave, write_plan};

    let scratch = Scratch::new("matrix-threading-consistency");

    // 1. 1D FD plan: single-threaded (max_threads: 1) in capabilities --all-solvers.
    let fd_plan = write_synthetic_1d_bundle(&scratch.path("fd1d"));
    let (code, stdout, stderr) = run_cli(&["capabilities", text(&fd_plan), "--all-solvers"], &[]);
    assert_eq!(code, Some(0), "fd1d matrix: {stdout}\n{stderr}");
    let fd_matrix = parse_single_receipt(&stdout, &stderr);
    for idx in 0..2 {
        let row = &fd_matrix["solvers"][idx];
        assert_eq!(row["status"], "supported", "{row}");
        assert_eq!(row["route"], "fd1d", "{row}");
        assert_eq!(row["threading"], "single", "{row}");
        assert_eq!(row["max_threads"], 1, "{row}");
    }
    for idx in 2..5 {
        let row = &fd_matrix["solvers"][idx];
        assert_eq!(row["status"], "refused", "{row}");
        assert!(row["threading"].is_null(), "{row}");
        assert!(row["max_threads"].is_null(), "{row}");
    }

    // 2. 1D FV plan: single-threaded (max_threads: 1), and solve --threads 8 reports threads: 1.
    let fv_plan = fv_channel::write(&scratch.path("fv1d"));
    let (code, stdout, stderr) = run_cli(&["capabilities", text(&fv_plan), "--all-solvers"], &[]);
    assert_eq!(code, Some(0), "fv1d matrix: {stdout}\n{stderr}");
    let fv_matrix = parse_single_receipt(&stdout, &stderr);
    let fv_faer = &fv_matrix["solvers"][1];
    assert_eq!(fv_faer["route"], "fv1d", "{fv_faer}");
    assert_eq!(fv_faer["threading"], "single", "{fv_faer}");
    assert_eq!(fv_faer["max_threads"], 1, "{fv_faer}");
    let fv_out = scratch.path("fv1d_out.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&fv_plan),
            "--out",
            text(&fv_out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            "solver.faer_fv_stage",
            "--threads",
            "8",
        ],
        &[],
    );
    assert!(
        matches!(code, Some(0 | 4)),
        "fv1d solve: {stdout}\n{stderr}"
    );
    let fv_receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(fv_receipt["threads"], 1, "{fv_receipt}");
    assert_eq!(fv_receipt["execution_backend"], "cpu");

    // 3. Coupled 1D+2D DW plan: single-threaded (max_threads: 1), and solve --threads 8 reports 1.
    let coupled_plan = write_synthetic_coupled_1d_2d(&scratch.path("coupled"));
    let (code, stdout, stderr) = run_cli(
        &[
            "capabilities",
            text(&coupled_plan),
            "--all-solvers",
            "--allow-unqualified-feature",
            "geometry.direct_1d_2d_interface",
        ],
        &[],
    );
    assert_eq!(code, Some(0), "coupled matrix: {stdout}\n{stderr}");
    let coupled_matrix = parse_single_receipt(&stdout, &stderr);
    let coupled_faer = &coupled_matrix["solvers"][1];
    assert_eq!(coupled_faer["status"], "supported", "{coupled_faer}");
    assert_eq!(
        coupled_faer["route"], "1d_2d_direct_diffusion_wave",
        "{coupled_faer}"
    );
    assert_eq!(coupled_faer["threading"], "single", "{coupled_faer}");
    assert_eq!(coupled_faer["max_threads"], 1, "{coupled_faer}");
    let coupled_out = scratch.path("coupled_out.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&coupled_plan),
            "--out",
            text(&coupled_out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            "geometry.direct_1d_2d_interface",
            "--threads",
            "8",
        ],
        &[],
    );
    assert!(
        matches!(code, Some(0 | 4)),
        "coupled solve: {stdout}\n{stderr}"
    );
    let coupled_receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(coupled_receipt["threads"], 1, "{coupled_receipt}");
    assert_eq!(coupled_receipt["execution_backend"], "cpu");

    // 4. Standalone 2D DW (20 cells < 10,000): multi-threaded capped at max_threads: 4, and
    //    solve --threads 8 reports threads: 4.
    let dw_plan = write_plan(&scratch.path("dw"), &plan(&wave(500.0)));
    let (code, stdout, stderr) = run_cli(&["capabilities", text(&dw_plan), "--all-solvers"], &[]);
    assert_eq!(code, Some(0), "dw matrix: {stdout}\n{stderr}");
    let dw_matrix = parse_single_receipt(&stdout, &stderr);
    let dw_faer = &dw_matrix["solvers"][1];
    assert_eq!(dw_faer["route"], "2d_diffusion_wave", "{dw_faer}");
    assert_eq!(dw_faer["threading"], "multi", "{dw_faer}");
    assert_eq!(dw_faer["max_threads"], 4, "{dw_faer}");
    let dw_vram = &dw_matrix["solvers"][4];
    assert_eq!(dw_vram["threading"], "device", "{dw_vram}");
    assert!(dw_vram["max_threads"].is_null(), "{dw_vram}");
    let dw_out = scratch.path("dw_out.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&dw_plan),
            "--out",
            text(&dw_out),
            "--solver",
            "faer",
            "--threads",
            "8",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "dw solve: {stdout}\n{stderr}");
    let dw_receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(dw_receipt["threads"], 4, "{dw_receipt}");

    // 5. Standalone 2D SWE-ELM: multi-threaded without route cap (max_threads: null), and
    //    solve --threads 6 reports threads: 6.
    let mut swe_file = plan(&wave(500.0));
    swe(&mut swe_file);
    let swe_plan = write_plan(&scratch.path("swe"), &swe_file);
    let (code, stdout, stderr) = run_cli(&["capabilities", text(&swe_plan), "--all-solvers"], &[]);
    assert_eq!(code, Some(0), "swe matrix: {stdout}\n{stderr}");
    let swe_matrix = parse_single_receipt(&stdout, &stderr);
    let swe_faer = &swe_matrix["solvers"][1];
    assert_eq!(swe_faer["route"], "2d_swe_elm", "{swe_faer}");
    assert_eq!(swe_faer["threading"], "multi", "{swe_faer}");
    assert!(swe_faer["max_threads"].is_null(), "{swe_faer}");
    let swe_out = scratch.path("swe_out.hdf");
    let (code, stdout, stderr) = run_cli(
        &[
            "solve",
            text(&swe_plan),
            "--out",
            text(&swe_out),
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            SWE_KEY,
            "--threads",
            "6",
        ],
        &[],
    );
    assert!(matches!(code, Some(0 | 4)), "swe solve: {stdout}\n{stderr}");
    let swe_receipt = parse_single_receipt(&stdout, &stderr);
    assert_eq!(swe_receipt["threads"], 6, "{swe_receipt}");
}
