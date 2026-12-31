//! Synthetic FV and SWE-ELM solves and their admission and accuracy labels.
#![cfg(feature = "faer")]
#[path = "common/channel.rs"]
mod channel;
mod common;
#[path = "common/fv_channel.rs"]
mod fv_channel;

use channel::{Scratch, wave, write_plan};
use serde_json::Value;
use std::path::Path;

const STAGE: &str = "solver.faer_fv_stage";
const AMG: &str = "solver.amg_swe_elm";

fn run(plan: &Path, output: Option<&Path>, solver: &str, keys: &[&str]) -> (i32, Value) {
    let mut cmd = common::cli();
    cmd.arg(if output.is_some() {
        "solve"
    } else {
        "capabilities"
    })
    .arg(plan)
    .args(["--solver", solver]);
    if let Some(path) = output {
        cmd.arg("--out").arg(path);
    }
    for key in keys {
        cmd.args(["--allow-unqualified-feature", key]);
    }
    let result = cmd.output().unwrap();
    let report = serde_json::from_slice(&result.stdout).unwrap_or_else(|_| panic!("{result:?}"));
    (result.status.code().unwrap(), report)
}

#[test]
fn matrix_offers_each_new_solver_key_and_records_its_use() {
    let scratch = Scratch::new("matrix-solver-grants");
    let mut elm = channel::plan(&wave(500.0));
    channel::swe(&mut elm);
    for (plan, solver, key) in [
        (fv_channel::write(&scratch.path("fv")), "faer", STAGE),
        (write_plan(&scratch.path("elm"), &elm), "amg", AMG),
    ] {
        for granted in [false, true] {
            let mut cmd = common::cli();
            cmd.arg("capabilities").arg(&plan).arg("--all-solvers");
            if granted {
                cmd.args(["--allow-unqualified-feature", key]);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            let report: Value = serde_json::from_slice(&output.stdout).unwrap();
            let row = report["solvers"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["solver"] == solver)
                .unwrap();
            assert_eq!(row["qualified"], false);
            if granted {
                assert_eq!(row["status"], "supported");
                assert_eq!(row["opt_in_keys"], serde_json::json!([]));
                assert!(
                    row["unqualified_keys"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|k| k == key)
                );
            } else {
                assert_eq!(row["status"], "supported_with_opt_in");
                assert_eq!(row["opt_in_keys"], serde_json::json!([key]));
                let reason = row["plain_reason"].as_str().unwrap();
                assert!(!reason.is_empty() && !reason.contains(['_', '/']));
            }
        }
    }
}

#[test]
fn amg_on_standalone_elm_requires_its_own_key_and_reports_unqualified() {
    let scratch = Scratch::new("elm-amg");
    let mut file = channel::plan(&wave(500.0));
    channel::swe(&mut file);
    let plan = write_plan(&scratch.path("plan"), &file);
    let out = scratch.path("elm.hdf");
    for output in [None, Some(out.as_path())] {
        let (code, refusal) = run(&plan, output, "amg", &[channel::SWE_KEY, "solver.gpu_swe"]);
        assert_eq!(code, 3, "{refusal}");
        assert!(
            refusal.to_string().contains("solver.amg_route_unqualified"),
            "{refusal}"
        );
        assert!(!out.exists());
        let (code, report) = run(&plan, output, "amg", &[channel::SWE_KEY, AMG]);
        assert!(matches!(code, 0 | 4), "{report}");
        assert!(
            report["unqualified_features_used"]
                .as_array()
                .unwrap()
                .iter()
                .any(|k| k == AMG),
            "{report}"
        );
        if output.is_some() {
            assert!(out.exists());
            assert_eq!(report["engine_report"]["solver"], "amg", "{report}");
            assert_eq!(report["engine_report"]["accuracy_tier"], "unqualified");
        }
    }
}

/// Only the pool and weir metadata used by FV admission. No wet step should run.
fn add_lateral_pool(file: &mut fast_unsteady_h5::File) {
    use fast_unsteady_h5::H5Type;
    use fast_unsteady_h5::build::{
        F32, compound_strings_dataset, compound_type, contiguous, f32_dataset, i32_dataset,
    };

    let mut fields = Vec::new();
    let mut data = Vec::new();
    for (name, value) in [
        ("Type", "Lateral"),
        ("Mode", "Weir/Gate/Culverts"),
        ("US Type", "XS"),
        ("DS Type", "SA"),
        ("Weir Shape", "Broad Crested"),
    ] {
        fields.push((
            name,
            H5Type::Str {
                len: value.len() as u32,
            },
        ));
        data.extend_from_slice(value.as_bytes());
    }
    for (name, value) in [
        ("Use 2D for Overflow", 0.0_f32),
        ("Gate Groups", 0.0),
        ("Culvert Groups", 0.0),
        ("Culverts Flap Gates", 0.0),
        ("Use Override HW Connectivity", 0.0),
        ("Use Override TW Connectivity", 0.0),
        ("Use WS for Weir Reference", 1.0),
        ("Weir Max Submergence", 0.98),
        ("Hagers Weir Coef", 1.0),
        ("Hagers Height", 1.0),
    ] {
        fields.push((name, F32));
        data.extend_from_slice(&value.to_le_bytes());
    }
    file.datasets.extend([
        contiguous(
            "Geometry/Structures/Attributes",
            compound_type(&fields),
            &[1],
            data,
        ),
        compound_strings_dataset(
            "Geometry/Storage Areas/Attributes",
            &[("Mode", 16)],
            &[vec!["Simple Area".into()]],
        ),
        f32_dataset(
            "Geometry/Structures/Profile Data",
            &[2, 2],
            &[0.0, 3.0, 100.0, 3.0],
            vec![],
        ),
        i32_dataset(
            "Geometry/Structures/Default Weir Connectivity",
            &[3],
            &[1, 2, 3],
            vec![],
        ),
    ]);
}

#[test]
fn faer_stage_opt_in_does_not_admit_a_lateral_pool() {
    let scratch = Scratch::new("fv-stage-pool");
    let plan = fv_channel::write_with(&scratch.path("plan"), add_lateral_pool);
    let out = scratch.path("fv.hdf");
    for output in [None, Some(out.as_path())] {
        let (code, report) = run(&plan, output, "faer", &[STAGE]);
        assert_eq!(code, 3, "{report}");
        assert_eq!(report["verdict"], "refused");
        let entries = if output.is_some() {
            "refusals"
        } else {
            "features"
        };
        let refused: Vec<_> = report[entries]
            .as_array()
            .unwrap()
            .iter()
            .filter(|f| f["support"] == "refused")
            .collect();
        assert_eq!(refused.len(), 1, "{report}");
        assert_eq!(refused[0]["key"], "route.solve_rejected");
        assert!(
            refused[0]["detail"]
                .as_str()
                .unwrap()
                .contains("lateral pool with a prescribed downstream stage")
        );
        assert!(!out.exists());
    }
}

#[test]
fn fv_stage_is_an_explicit_faer_choice() {
    let scratch = Scratch::new("fv-stage-faer");
    let plan = fv_channel::write(&scratch.path("plan"));
    let out = scratch.path("fv.hdf");
    for output in [None, Some(out.as_path())] {
        let (code, refusal) = run(&plan, output, "faer", &[AMG]);
        assert_eq!(code, 3, "{refusal}");
        assert!(refusal.to_string().contains(STAGE), "{refusal}");
        assert!(!out.exists());
    }
    let (code, report) = run(&plan, None, "faer", &[STAGE]);
    assert!(matches!(code, 0 | 4), "{report}");
    assert_eq!(
        report["unqualified_features_used"],
        serde_json::json!([STAGE]),
        "{report}"
    );
    let (code, receipt) = run(&plan, Some(&out), "faer", &[STAGE]);
    assert!(matches!(code, 0 | 4), "{receipt}");
    assert!(out.exists());
    assert_eq!(receipt["engine_report"]["solver"], "faer");
    assert_eq!(receipt["engine_report"]["accuracy_tier"], "unqualified");
    assert_eq!(
        receipt["unqualified_features_used"],
        serde_json::json!([STAGE])
    );
    let cells = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Cross Sections/Cells";
    let rows = |path: &Path| {
        fast_unsteady_bundle::hdf::H5::open(path)
            .unwrap()
            .f32_array(cells)
            .unwrap()
    };
    let (shape, stages) = rows(&out);
    assert_eq!(shape, [5, 4]);
    assert_eq!(*stages.last().unwrap(), 2.2);
    #[cfg(feature = "mkl-link")]
    {
        let reference = scratch.path("mkl.hdf");
        let (code, receipt) = run(&plan, Some(&reference), "mkl", &[]);
        assert!(matches!(code, 0 | 4), "{receipt}");
        assert_eq!(receipt["engine_report"]["solver"], "mkl");
        assert!(receipt["unqualified_features_used"].is_null());
        assert_eq!(rows(&reference), (shape, stages));
    }
}

#[test]
fn legacy_elm_rules_run_on_opted_in_cpu_amg_but_refuse_resident_swe() {
    let scratch = Scratch::new("legacy-resident");
    let mut file = channel::plan(&wave(500.0));
    channel::swe(&mut file);
    let plan = write_plan(&scratch.path("plan"), &file);
    let legacy = |command: &str, solver: &str, key: &str| {
        let mut cmd = common::cli();
        cmd.arg(command).arg(&plan).args([
            "--solver",
            solver,
            "--allow-unqualified-feature",
            key,
            "--allow-unqualified-feature",
            channel::SWE_KEY,
            "--ruleset",
            "6.6",
            "--allow-unqualified-ruleset",
        ]);
        cmd
    };
    let cpu = legacy("solve", "amg", AMG)
        .arg("--out")
        .arg(scratch.path("legacy.hdf"))
        .output()
        .unwrap();
    assert!(matches!(cpu.status.code(), Some(0 | 4)), "{cpu:?}");
    let receipt: Value = serde_json::from_slice(&cpu.stdout).unwrap();
    assert_eq!(receipt["engine_report"]["solver"], "amg");
    assert_eq!(receipt["engine_report"]["accuracy_tier"], "unqualified");

    let out = legacy("capabilities", "gpu-amg-vram", "solver.gpu_swe")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3), "{out:?}");
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(
        report
            .to_string()
            .contains("solver.vram_resident_unavailable"),
        "{report}"
    );
}

/// Compare all binary64 stages and discharges before the HDF writer rounds to binary32.
#[test]
fn prescribed_stage_advances_wet_cells_on_faer() {
    use fast_unsteady_bundle::Bundle;
    use fast_unsteady_fd1d::steady::XGeometry;
    use fast_unsteady_fv1d::{
        boundary,
        continuity::IterationLimits,
        grid::Grid,
        step::{WetStep, WetStepState},
    };
    use fast_unsteady_linalg::LinearSolver;
    let scratch = Scratch::new("fv-stage-wet-steps");
    let plan = fv_channel::write(&scratch.path("plan"));
    let bundle = Bundle::open(&plan, None).unwrap();
    let grid = Grid::read(&bundle.h5).unwrap();
    let geometry = XGeometry::read(&bundle.summary.execution_sidecar.path).unwrap();
    let boundaries = boundary::read(&bundle.h5, &grid).unwrap();
    let engine = WetStep {
        grid: &grid,
        geometry: &geometry,
        boundaries: &boundaries,
        iteration: IterationLimits {
            tolerance_ft: 1e-7,
            max_solves: 40,
        },
        gravity_ft_s2: 32.174,
    };
    let run = |solver: &mut dyn LinearSolver| {
        engine.prepare_solver(solver).unwrap();
        let mut state = WetStepState::starting(vec![2.0; 2], vec![2.0; 3]);
        let mut values = Vec::new();
        for step in 1..=4 {
            let result = engine
                .advance(solver, &state, 2.0, f64::from(step) / 1800.0)
                .unwrap();
            state = result.state;
            values.extend_from_slice(&state.cell_stage_ft);
            values.extend_from_slice(&result.face_discharge_cfs);
        }
        values
    };
    let stages_and_flows = run(&mut fast_unsteady_fv1d::DefaultSolver::default());
    assert!(stages_and_flows.iter().all(|x| x.is_finite()));
    assert!(stages_and_flows[1] > 2.0);
    assert_ne!(stages_and_flows[1], stages_and_flows[16]);
    #[cfg(feature = "mkl-link")]
    {
        let reference = run(&mut fast_unsteady_fv1d::native_parity_solver());
        let mut worst = [0.0_f64; 2];
        for (i, (a, b)) in stages_and_flows.into_iter().zip(reference).enumerate() {
            let metric = usize::from(i % 5 >= 2);
            worst[metric] = worst[metric].max((a - b).abs());
            assert!(
                (a - b).abs() <= 64.0 * f64::EPSILON * b.abs().max(1.0),
                "{a} vs {b}"
            );
        }
        println!(
            "Max absolute difference from MKL: {:e} ft, {:e} cfs",
            worst[0], worst[1]
        );
    }
}
