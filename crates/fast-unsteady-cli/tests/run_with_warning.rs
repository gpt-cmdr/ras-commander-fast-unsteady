//! A plan with a feature that was never compared with HEC-RAS runs and says so; one with a feature
//! known to differ stops and says what differs.
//! A build without a 2D solver refuses every 2D plan, so these need one.
#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{SWE_KEY, Scratch, wave, write_plan};
use fast_unsteady_bundle::hdf::H5;
use serde_json::Value;
use std::path::Path;
use std::process::Output;

const ASK: &str = "open a pull request";

fn capabilities(variable: &str, what: &str, flags: &[&str]) -> Option<(Output, Value)> {
    let bundle = common::data_variable(variable, what)?;
    let out = common::cli()
        .arg("capabilities")
        .arg(&bundle)
        .args(flags)
        .output()
        .expect("start fast-unsteady");
    let report = serde_json::from_slice(&out.stdout).expect("JSON report");
    Some((out, report))
}

fn text(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn solve(plan: &Path, out: &Path, flags: &[&str]) -> (Option<i32>, Value, String) {
    let done = common::cli()
        .args(["solve", channel::text(plan), "--out", channel::text(out)])
        .args(["--solver", "faer"])
        .args(flags)
        .output()
        .expect("start fast-unsteady");
    let report = serde_json::from_slice(&done.stdout).expect("one JSON receipt");
    (done.status.code(), report, text(&done))
}

/// A SWE-ELM channel with a normal-depth outlet: it runs as with its key, and tells what is known
/// of the feature. With the flag it stops as before.
#[test]
fn a_solve_takes_the_key_it_needs_and_says_so() {
    let scratch = Scratch::new("run-with-warning");
    let mut file = channel::plan(&wave(500.0));
    channel::swe(&mut file);
    let plan = write_plan(&scratch.path("plan"), &file);
    let [plain, keyed, none] = ["plain.hdf", "keyed.hdf", "none.hdf"].map(|n| scratch.path(n));

    let (code, receipt, said) = solve(&plan, &plain, &[]);
    assert!(matches!(code, Some(0 | 4)), "{receipt} {said}");
    assert_eq!(receipt["run_with_warning"][0]["key"], SWE_KEY);
    assert_eq!(receipt["unqualified_features_used"][0], SWE_KEY);
    assert!(receipt["share_results"].as_str().unwrap().contains(ASK));
    assert!(
        said.contains(&format!("this plan uses {SWE_KEY}: ")),
        "{said}"
    );
    assert_eq!(said.matches(ASK).count(), 1, "{said}");

    let given = ["--allow-unqualified-feature", SWE_KEY];
    let (code, receipt, said) = solve(&plan, &keyed, &given);
    assert!(matches!(code, Some(0 | 4)), "{receipt} {said}");
    assert!(receipt["run_with_warning"].is_null(), "{receipt}");
    assert_eq!(said.matches(ASK).count(), 1, "{said}");
    let [a, b] = [&plain, &keyed].map(|path| H5::open(path).unwrap());
    assert_eq!(a.difference(&b, "Results").unwrap(), None);

    let (code, receipt, _) = solve(&plan, &none, &["--qualified-only"]);
    assert_eq!(code, Some(3), "{receipt}");
    assert!(!none.exists());
}

/// A plan that is qualified takes no key and says nothing.
#[test]
fn a_qualified_plan_is_not_warned_about() {
    let scratch = Scratch::new("no-warning");
    let plan = write_plan(&scratch.path("plan"), &channel::plan(&wave(500.0)));
    let (code, receipt, said) = solve(&plan, &scratch.path("a.hdf"), &[]);
    assert!(matches!(code, Some(0 | 4)), "{receipt} {said}");
    for field in [
        "run_with_warning",
        "share_results",
        "unqualified_features_used",
    ] {
        assert!(receipt[field].is_null(), "{field}: {receipt}");
    }
    assert!(!said.contains(ASK), "{said}");
}

/// The bundle needs one key whose feature no comparison contradicts.
#[test]
#[ignore = "requires a bundle with a feature that was not compared: set FAST_UNSTEADY_WARN_BUNDLE"]
fn a_plan_that_was_not_compared_runs_with_a_warning() {
    let run = |flags: &[&str]| capabilities("FAST_UNSTEADY_WARN_BUNDLE", "the warned plan", flags);
    let Some((out, report)) = run(&[]) else {
        return;
    };
    assert!(matches!(out.status.code(), Some(0 | 4)), "{report}");
    let listed = report["run_with_warning"].as_array().expect("the list");
    let key = listed[0]["key"].as_str().expect("a key");
    let used = report["unqualified_features_used"].as_array().unwrap();
    assert!(used.iter().any(|k| k == key), "{report}");
    let said = text(&out);
    assert!(said.contains(&format!("this plan uses {key}: ")), "{said}");
    assert_eq!(said.matches(ASK).count(), 1, "{said}");
    // The flag stops it, and the key given with the flag runs it.
    let (out, report) = run(&["--qualified-only", "--no-opt-in-hints"]).unwrap();
    assert_eq!(out.status.code(), Some(3), "{report}");
    assert!(report.get("run_with_warning").is_none(), "{report}");
    let mut flags = vec!["--qualified-only"];
    for entry in listed {
        flags.extend([
            "--allow-unqualified-feature",
            entry["key"].as_str().unwrap(),
        ]);
    }
    let (out, report) = run(&flags).unwrap();
    assert!(matches!(out.status.code(), Some(0 | 4)), "{report}");
}

/// The bundle needs a key whose feature a comparison showed to differ from HEC-RAS.
#[test]
#[ignore = "requires a bundle with a feature known to differ: set FAST_UNSTEADY_STOP_BUNDLE"]
fn a_plan_known_to_differ_stops_and_says_why() {
    let Some((out, report)) = capabilities("FAST_UNSTEADY_STOP_BUNDLE", "the plan that stops", &[])
    else {
        return;
    };
    assert_eq!(out.status.code(), Some(3), "{report}");
    assert!(report.get("run_with_warning").is_none(), "{report}");
    let known = report["opt_in"]["known_differences"].as_object().unwrap();
    assert!(!known.is_empty(), "{report}");
    assert!(text(&out).contains("is known to differ from HEC-RAS: "));
}
