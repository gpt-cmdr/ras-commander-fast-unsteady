//! `describe` names only commands the CLI has, and `--progress` belongs to `solve`.

mod common;

#[test]
fn described_commands_exist() {
    let out = common::cli().arg("describe").output().expect("start");
    assert_eq!(out.status.code(), Some(0));
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("JSON");
    assert_eq!(report["schema"], "fast-unsteady-describe/v1");
    assert_eq!(report["version"], env!("CARGO_PKG_VERSION"));
    let commands = report["commands"].as_array().expect("commands");
    assert!(commands.iter().any(|c| c["name"] == "solve"));
    for command in commands {
        let name = command["name"].as_str().expect("name");
        let run = common::cli().arg(name).output().expect("start");
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(!stderr.contains("unknown command"), "{name}: {stderr}");
    }
}

#[test]
fn progress_is_for_one_solve() {
    for command in ["solve-ensemble", "solve-dag", "capabilities", "time"] {
        let out = common::cli()
            .args([command, "missing.hdf", "--progress"])
            .output()
            .expect("start");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{command}: {stderr}");
        assert!(
            stderr.contains("--progress is for solve"),
            "{command}: {stderr}"
        );
    }
}

/// A program can offer the rule sets `describe` lists: `--ruleset` takes each of them.
#[test]
fn described_rulesets_are_taken() {
    let out = common::cli().arg("describe").output().expect("start");
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("JSON");
    let rulesets = report["rulesets"].as_array().expect("rulesets");
    assert_eq!(rulesets.len(), 2);
    for ruleset in rulesets {
        let name = ruleset["name"].as_str().expect("name");
        let run = common::cli()
            .args(["capabilities", "missing.hdf", "--ruleset", name])
            .output()
            .expect("start");
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(!stderr.contains("--ruleset"), "{name}: {stderr}");
    }
}

/// `describe` advertises uniform `fast-unsteady-progress/v1` progress lines across all routes and
/// the benchmark primitives (`--stop-after-hours`, `timings`, `memory`) for GUI feature detection.
#[test]
fn describe_advertises_all_route_progress_and_benchmark_primitives() {
    let out = common::cli().arg("describe").output().expect("start");
    assert_eq!(out.status.code(), Some(0));
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("JSON");
    assert_eq!(report["progress_schema"], "fast-unsteady-progress/v1");
    assert_eq!(
        report["progress_phases"],
        serde_json::json!(["read", "setup", "solve", "write"])
    );
    assert_eq!(report["progress_heartbeat"], true);

    let routes: Vec<&str> = report["progress_routes"]
        .as_array()
        .expect("progress_routes array")
        .iter()
        .map(|v| v.as_str().expect("route name"))
        .collect();
    for expected in [
        "fd1d",
        "fv1d",
        "fv1d_crossings",
        "2d_diffusion_wave",
        "2d_swe_elm",
        "2d_swe_lia",
        "1d_2d_coupled_diffusion_wave",
        "1d_2d_coupled_swe_elm",
        "fv1d_2d_coupled_diffusion_wave",
        "1d_2d_direct_diffusion_wave",
    ] {
        assert!(
            routes.contains(&expected),
            "progress_routes missing {expected}: {routes:?}"
        );
    }

    let bench = &report["benchmark_primitives"];
    assert_eq!(bench["progress_schema"], "fast-unsteady-progress/v1");
    assert_eq!(bench["progress_all_routes"], true);
    assert_eq!(
        bench["progress_phases"],
        serde_json::json!(["read", "setup", "solve", "write"])
    );
    assert_eq!(bench["progress_heartbeat"], true);
    assert_eq!(bench["stop_after_hours_flag"], "--stop-after-hours");
    assert_eq!(bench["stop_after_hours_all_routes"], true);
    assert_eq!(bench["solve_timings"], true);
    assert_eq!(bench["solve_memory"], true);
    assert_eq!(bench["solve_execution_backend"], true);
    assert_eq!(bench["solve_device_note"], true);
    assert_eq!(bench["solve_gpu_delegation"], true);
    assert_eq!(bench["solver_matrix_threading"], true);

    assert_eq!(report["hybrid_gpu_min_n_default"], 4096);
    let threading = report["route_threading"]
        .as_object()
        .expect("route_threading object");
    for single_route in [
        "fd1d",
        "fv1d",
        "fv1d_crossings",
        "1d_2d_coupled_diffusion_wave",
        "fv1d_2d_coupled_diffusion_wave",
        "1d_2d_direct_diffusion_wave",
    ] {
        let entry = &threading[single_route];
        assert_eq!(entry["threading"], "single", "{single_route}: {entry}");
        assert_eq!(entry["max_threads"], 1, "{single_route}: {entry}");
    }
    for multi_route in [
        "2d_diffusion_wave",
        "2d_swe_elm",
        "2d_swe_lia",
        "1d_2d_coupled_swe_elm",
    ] {
        let entry = &threading[multi_route];
        assert_eq!(entry["threading"], "multi", "{multi_route}: {entry}");
        assert!(entry["max_threads"].is_null(), "{multi_route}: {entry}");
    }
    assert_eq!(threading["2d_diffusion_wave"]["small_mesh_max_threads"], 4);
    assert_eq!(
        threading["2d_diffusion_wave"]["small_mesh_cell_limit"],
        10_000
    );
}
