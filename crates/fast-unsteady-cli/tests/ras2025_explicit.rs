//! `solve --physics ras2025-explicit` from a prepared file to its own output file.

#[allow(dead_code)]
#[path = "../../fast-unsteady-swe-mode2/tests/common/ras2025_case.rs"]
mod case;
mod common;

use std::path::Path;
use std::process::Output;

use case::{Case, Scratch, write};
use fast_unsteady_h5::build::attr_i32;

const KEY: &str = "physics.ras2025_explicit";

fn solve(input: &Path, out: &Path, key: &str) -> Output {
    solve_with(input, out, &["--allow-unqualified-feature", key])
}

fn solve_with(input: &Path, out: &Path, flags: &[&str]) -> Output {
    common::cli()
        .arg("solve")
        .arg(input)
        .args(["--physics", "ras2025-explicit"])
        .args(flags)
        .arg("--out")
        .arg(out)
        .output()
        .unwrap()
}

#[test]
fn it_runs_only_when_named_and_opted_in() {
    let (input, out) = (Scratch::new("cli-in"), Scratch::new("cli-out"));
    write(&input.0, &Case::new(true, true, 3, 0.0));
    let before = std::fs::read(&input.0).unwrap();

    // Another research physics' key does not admit it.
    let refused = solve(&input.0, &out.0, "physics.swe_sx");
    assert_eq!(refused.status.code(), Some(3), "{refused:?}");
    assert!(!out.0.exists());

    let ran = solve(&input.0, &out.0, KEY);
    assert!(ran.status.success(), "{ran:?}");
    let receipt: serde_json::Value = serde_json::from_slice(&ran.stdout).unwrap();
    assert_eq!(receipt["physics"], "ras2025-explicit");
    assert_eq!(receipt["reference_solver_version"], "0.1.0.5048-dev");
    assert_eq!(receipt["regulatory_parity_qualified"], false);
    assert_eq!(receipt["run"]["rows"], 4);
    assert!(receipt["run"]["volume_error"].as_f64().unwrap().abs() < 1e-14);
    let written = std::fs::read(&out.0).unwrap();

    let again = solve(&input.0, &out.0, KEY);
    assert!(!again.status.success(), "{again:?}");
    assert_eq!(std::fs::read(&out.0).unwrap(), written);
    assert_eq!(std::fs::read(&input.0).unwrap(), before);
}

#[test]
fn first_step_dry_rain_needs_both_keys_and_records_the_departure() {
    use case::DRY_RAIN_KEY;
    use fast_unsteady_swe_mode2::output::read_provenance;

    let input = Scratch::new("cli-first-step");
    let native = Scratch::new("cli-native-rain");
    let out = Scratch::new("cli-opted-rain");
    write(&input.0, &case::dry_rain());
    let refused = solve(&input.0, &out.0, DRY_RAIN_KEY);
    assert_eq!(refused.status.code(), Some(3), "{refused:?}");
    assert!(!out.0.exists());

    let wrong_route = common::cli()
        .arg("solve")
        .arg(&input.0)
        .args(["--allow-unqualified-feature", DRY_RAIN_KEY, "--out"])
        .arg(&out.0)
        .output()
        .unwrap();
    assert_eq!(wrong_route.status.code(), Some(3), "{wrong_route:?}");
    assert!(String::from_utf8_lossy(&wrong_route.stdout).contains(DRY_RAIN_KEY));
    assert!(!out.0.exists());

    let ran = solve(&input.0, &native.0, KEY);
    assert!(ran.status.success(), "{ran:?}");
    let receipt: serde_json::Value = serde_json::from_slice(&ran.stdout).unwrap();
    assert!(receipt["run"]["rain_not_taken_ft3"].as_f64().unwrap() > 0.0);
    assert!(!receipt.to_string().contains(DRY_RAIN_KEY));
    assert!(
        !read_provenance(&native.0)
            .unwrap()
            .contains_key("UnqualifiedFeaturesUsed")
    );

    let allow = "--allow-unqualified-feature";
    let ran = solve_with(&input.0, &out.0, &[allow, DRY_RAIN_KEY, allow, KEY]);
    assert!(ran.status.success(), "{ran:?}");
    let receipt: serde_json::Value = serde_json::from_slice(&ran.stdout).unwrap();
    assert_eq!(
        receipt["unqualified_features_used"],
        serde_json::json!([DRY_RAIN_KEY])
    );
    assert_eq!(receipt["regulatory_parity_qualified"], false);
    assert_eq!(receipt["run"]["rain_not_taken_ft3"], 0.0);
    assert_eq!(receipt["run"]["rain_ft3"], 1200.0);
    assert_eq!(receipt["run"]["volume_error"], 0.0);
    assert_eq!(
        read_provenance(&out.0).unwrap()["UnqualifiedFeaturesUsed"],
        DRY_RAIN_KEY
    );
}

#[test]
fn a_setting_it_does_not_model_stops_it_before_any_output() {
    let (input, out) = (Scratch::new("cli-diff"), Scratch::new("cli-diff-out"));
    let case = Case::new(true, true, 3, 0.0).with("Plan Data", attr_i32("Use Diffusion", 1));
    write(&input.0, &case);
    let refused = solve(&input.0, &out.0, KEY);
    assert!(!refused.status.success());
    let said = String::from_utf8_lossy(&refused.stdout);
    assert!(said.contains("Use Diffusion"), "{said}");
    assert!(!out.0.exists());
}

#[test]
fn no_key_a_shared_key_or_a_device_flag_does_not_run_it() {
    let (input, out) = (Scratch::new("cli-keys"), Scratch::new("cli-keys-out"));
    write(&input.0, &Case::new(true, true, 3, 0.0));
    let named = ["--allow-unqualified-feature", KEY];
    for flags in [
        &[][..],
        &["--allow-unqualified-feature", "physics.mode2"],
        &["--allow-unqualified-feature", "physics.swe_hll_tsg"],
        &[&named[..], &["--solver", "gpu-amg-vram"]].concat(),
        &[&named[..], &["--solver", "gpu", "--threads", "2"]].concat(),
    ] {
        let refused = solve_with(&input.0, &out.0, flags);
        assert!(!refused.status.success(), "{flags:?}: {refused:?}");
        assert!(!out.0.exists(), "{flags:?}");
    }
    let bare = solve_with(&input.0, &out.0, &[]);
    assert_eq!(bare.status.code(), Some(3), "{bare:?}");
}

#[test]
fn the_file_is_the_same_on_any_number_of_threads() {
    let input = Scratch::new("cli-threads");
    write(&input.0, &Case::new(true, true, 3, 0.0));
    let files = ["1", "4"].map(|threads| {
        let out = Scratch::new(&format!("cli-threads-{threads}"));
        let flags = ["--allow-unqualified-feature", KEY, "--threads", threads];
        let ran = solve_with(&input.0, &out.0, &flags);
        assert!(ran.status.success(), "{ran:?}");
        let receipt: serde_json::Value = serde_json::from_slice(&ran.stdout).unwrap();
        assert_eq!(receipt["threads"].to_string(), threads);
        assert_eq!(receipt["execution_target"], "cpu");
        std::fs::read(&out.0).unwrap()
    });
    assert_eq!(files[0], files[1]);
}

fn solve_gpu(input: &Path, out: &Path) -> Output {
    common::cli()
        .arg("solve")
        .arg(input)
        .args(["--physics", "ras2025-explicit", "--solver", "gpu"])
        .args(["--allow-unqualified-feature", KEY, "--out"])
        .arg(out)
        .output()
        .unwrap()
}

#[test]
fn the_gpu_solver_without_the_library_refuses_before_any_output() {
    let (input, out) = (
        Scratch::new("cli-gpu-none"),
        Scratch::new("cli-gpu-none-out"),
    );
    write(&input.0, &Case::new(true, true, 3, 0.0));
    let refused = common::cli()
        .arg("solve")
        .arg(&input.0)
        .args(["--physics", "ras2025-explicit", "--solver", "gpu"])
        .args(["--allow-unqualified-feature", KEY, "--out"])
        .arg(&out.0)
        .env(
            "FAST_UNSTEADY_GPU_RAS2025_LIB",
            "no-such-ras2025-gpu-library",
        )
        .output()
        .unwrap();
    assert!(!refused.status.success(), "{refused:?}");
    let said = String::from_utf8_lossy(&refused.stdout);
    assert!(said.contains("cannot load"), "{said}");
    assert!(said.contains("\"output_written\": false"), "{said}");
    assert!(!out.0.exists());
}

#[test]
fn the_gpu_solver_belongs_to_ras2025_explicit_only() {
    let (input, out) = (
        Scratch::new("cli-gpu-route"),
        Scratch::new("cli-gpu-route-out"),
    );
    write(&input.0, &Case::new(true, true, 3, 0.0));
    let refused = common::cli()
        .arg("solve")
        .arg(&input.0)
        .args(["--solver", "gpu", "--out"])
        .arg(&out.0)
        .output()
        .unwrap();
    assert_eq!(refused.status.code(), Some(2), "{refused:?}");
    assert!(!out.0.exists());
}

/// With a library and a card, the GPU run writes the same run the CPU wrote, and says `gpu`.
/// Without either it refuses, which this test accepts after checking nothing was written.
#[test]
fn the_gpu_solver_runs_the_same_run_when_a_device_is_there() {
    let input = Scratch::new("cli-gpu-in");
    write(&input.0, &Case::new(true, true, 3, 0.0));
    let out = Scratch::new("cli-gpu-out");
    let ran = solve_gpu(&input.0, &out.0);
    if !ran.status.success() {
        let said = String::from_utf8_lossy(&ran.stdout);
        assert!(
            said.contains("cannot load") || said.contains("did not start"),
            "{said}"
        );
        assert!(!out.0.exists());
        return;
    }
    let gpu: serde_json::Value = serde_json::from_slice(&ran.stdout).unwrap();
    assert_eq!(gpu["execution_target"], "gpu");
    assert_eq!(gpu["provenance"]["engine"], "gpu");
    assert_eq!(gpu["regulatory_parity_qualified"], false);
    assert_eq!(gpu["provenance"]["FormalProofPacks"], "none");

    let cpu_out = Scratch::new("cli-gpu-cpu-out");
    let cpu = solve(&input.0, &cpu_out.0, KEY);
    assert!(cpu.status.success(), "{cpu:?}");
    let cpu: serde_json::Value = serde_json::from_slice(&cpu.stdout).unwrap();
    for field in [
        "rows",
        "steps",
        "refused_steps",
        "refined_steps",
        "end_volume_ft3",
    ] {
        assert_eq!(gpu["run"][field], cpu["run"][field], "{field}");
    }
}
