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
