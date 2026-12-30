//! A 2D step that does not converge is taken again in smaller pieces, unless the run is asked to
//! follow HEC-RAS exactly. See docs/converged-steps.md.

#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{
    PARAMETERS, SWE_KEY, Scratch, courant, f32_attr, i32_attr, plan, set, swe, terraces, text, wave,
};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::File;
use serde_json::Value;
use std::path::{Path, PathBuf};

const FLAG: &str = "--follow-ras-exactly";
const ENV: &str = "FAST_UNSTEADY_FOLLOW_RAS_EXACTLY";

/// `solve` of `plan` into `out`.
fn command(plan: &Path, out: &Path) -> std::process::Command {
    let mut command = common::cli();
    command
        .args(["solve", text(plan), "--out", text(out), "--solver", "faer"])
        .env_remove(ENV);
    command
}

/// Solve `plan` into `out`; the receipt.
fn solve(plan: &Path, out: &Path, more: &[&str], settings: &[(&str, &str)]) -> Value {
    let done = command(plan, out)
        .args(["--allow-unqualified-feature", SWE_KEY])
        // A diffusion-wave run that follows HEC-RAS exactly otherwise stops at a step that runs
        // out of solves.
        .args(["--allow-unqualified-feature", "native_iteration_cap"])
        .args(more)
        .envs(settings.iter().copied())
        .output()
        .unwrap();
    receipt(done)
}

/// The receipt of a run that wrote its results.
fn receipt(done: std::process::Output) -> Value {
    let stderr = String::from_utf8_lossy(&done.stderr);
    assert!(matches!(done.status.code(), Some(0 | 4)), "{stderr}");
    let last = serde_json::Deserializer::from_slice(&done.stdout)
        .into_iter()
        .last();
    last.unwrap().unwrap()
}

/// The mark of redone steps in a results file.
fn mark(result: &Path) -> Option<String> {
    let attrs = H5::open(result).unwrap().attrs("Results/Unsteady").unwrap();
    let mark = attrs.get("Fast Unsteady Redone Steps");
    mark.map(|v| v.as_text().unwrap().to_owned())
}

/// A `Results/Unsteady` text attribute of a results file.
fn unsteady_attr(result: &Path, name: &str) -> Option<String> {
    let attrs = H5::open(result).unwrap().attrs("Results/Unsteady").unwrap();
    attrs.get(name).map(|v| v.as_text().unwrap().to_owned())
}

/// The text of one `Results/Summary` dataset of a results file.
fn compute_dataset(result: &Path, name: &str) -> String {
    let image = fast_unsteady_h5::image::read_image(result).unwrap();
    let raw = &image
        .datasets
        .iter()
        .find(|d| d.name == name)
        .unwrap_or_else(|| panic!("{name}"))
        .data;
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from_utf8(raw[..end].to_vec()).unwrap()
}

fn same_results(a: &Path, b: &Path) {
    let [a, b] = [a, b].map(|path| H5::open(path).unwrap());
    assert_eq!(a.difference(&b, "Results").unwrap(), None);
}

/// The channel plan with at most `iterations` solves in a step.
fn write(
    scratch: &Scratch,
    name: &str,
    form: fn(&mut File),
    iterations: i32,
    tolerance: f32,
) -> PathBuf {
    let mut file = plan(&wave(500.0));
    form(&mut file);
    let limit = i32_attr("2D Maximum Iterations", &[iterations]);
    set(&mut file, PARAMETERS, limit);
    let tolerance = f32_attr("2D Water Surface Tolerance", &[tolerance]);
    set(&mut file, PARAMETERS, tolerance);
    channel::write_plan(&scratch.path(name), &file)
}

fn check(name: &str, form: fn(&mut File), few: i32, tolerance: f32) {
    let scratch = Scratch::new(&format!("converged-{name}"));
    let path = |file: &str| scratch.path(&format!("{file}.hdf"));

    // Where every step converges the switch changes nothing, and nothing is said.
    let plan = write(&scratch, "enough", form, 100, tolerance);
    let default = solve(&plan, &path("default"), &[], &[]);
    let exact = solve(&plan, &path("exact"), &[FLAG], &[]);
    for (receipt, follows) in [(&default, false), (&exact, true)] {
        let steps = &receipt["engine_report"]["converged_steps"];
        assert_eq!(steps["follow_ras_exactly"], follows, "{name}: {steps}");
        assert_eq!(steps["steps_redone"], 0, "{name}: {steps}");
        assert_eq!(steps["steps_not_converged"], 0, "{name}: {steps}");
    }
    same_results(&path("default"), &path("exact"));
    assert_eq!(mark(&path("default")), None);

    // Too few solves for the full step, enough for its pieces.
    let plan = write(&scratch, "few", form, few, tolerance);
    let default = solve(&plan, &path("default-few"), &[], &[]);
    let exact = solve(&plan, &path("exact-few"), &[FLAG], &[]);
    solve(&plan, &path("exact-env"), &[], &[(ENV, "1")]);
    same_results(&path("exact-few"), &path("exact-env"));
    let count = |receipt: &Value, key: &str| {
        let steps = &receipt["engine_report"]["converged_steps"];
        steps[key].as_u64().unwrap()
    };
    let unconverged = count(&exact, "steps_not_converged");
    assert!(unconverged > 0, "{name}");
    assert_eq!(count(&exact, "steps_redone"), 0, "{name}");
    assert_eq!(mark(&path("exact-few")), None, "{name}");

    let redone = count(&default, "steps_redone");
    assert!(redone > 0, "{name}");
    assert!(count(&default, "pieces") >= 2 * redone, "{name}");
    assert!(
        count(&default, "steps_not_converged") < unconverged,
        "{name}"
    );
    let said = mark(&path("default-few")).unwrap();
    assert!(said.starts_with(&format!("{redone} step(s)")), "{said}");
    // The run is no longer HEC-RAS's, which its tier and a warning say.
    assert_eq!(default["engine_report"]["accuracy_tier"], "unqualified");
    let warned = format!("{redone} computation step(s) did not converge");
    assert!(default["warnings"].to_string().contains(&warned), "{name}");
}

#[test]
fn diffusion_wave_steps() {
    check("dw", |_| (), 1, 1e-5);
}

#[test]
fn diffusion_wave_courant_steps() {
    check("dw-courant", courant, 1, 1e-5);
}

/// A step whose volumes do not balance within its solves stops only a run that follows HEC-RAS
/// exactly. By default it is one more step that did not converge.
#[test]
fn diffusion_wave_steps_that_run_out_of_solves() {
    fn both(file: &mut File) {
        terraces(file);
        courant(file);
    }
    for (name, form) in [("fixed", terraces as fn(&mut File)), ("courant", both)] {
        let scratch = Scratch::new(&format!("converged-unbalanced-{name}"));
        let path = |file: &str| scratch.path(&format!("{file}.hdf"));
        let plan = write(&scratch, "few", form, 1, 1e-5);

        let exact = command(&plan, &path("exact")).arg(FLAG).output().unwrap();
        let said = String::from_utf8_lossy(&exact.stdout);
        assert!(!exact.status.success(), "{name}: {said}");
        assert!(
            said.contains("volume balance did not converge"),
            "{name}: {said}"
        );
        assert!(!path("exact").exists(), "{name}");

        let default = receipt(command(&plan, &path("default")).output().unwrap());
        let steps = &default["engine_report"]["converged_steps"];
        assert!(
            steps["steps_redone"].as_u64().unwrap() > 0,
            "{name}: {steps}"
        );
        assert_eq!(default["engine_report"]["accuracy_tier"], "unqualified");
        assert!(mark(&path("default")).is_some(), "{name}");
    }
}

#[test]
fn full_momentum_steps() {
    check("swe", swe, 3, 1e-3);
}

/// Redone steps mark the permanent HDF record exactly as they mark the receipt: the tier
/// attribute, the provenance JSON and the compute-messages banner (text and RTF) all say
/// `unqualified` / `(EXPERIMENTAL)`, and a run that follows HEC-RAS exactly carries the
/// receipt's non-redone tier and no redone-steps attribute.
#[test]
fn redone_steps_mark_the_hdf_record_unqualified() {
    let scratch = Scratch::new("converged-hdf-tier");
    let path = |file: &str| scratch.path(&format!("{file}.hdf"));
    // Too few solves for the full diffusion-wave step, enough for its pieces.
    let plan = write(&scratch, "few", |_| (), 1, 1e-5);

    let default = solve(&plan, &path("default-few"), &[], &[]);
    let steps = &default["engine_report"]["converged_steps"];
    assert!(steps["steps_redone"].as_u64().unwrap() > 0, "{steps}");
    assert_eq!(default["engine_report"]["accuracy_tier"], "unqualified");
    assert!(mark(&path("default-few")).is_some());
    assert_eq!(
        unsteady_attr(&path("default-few"), "Fast Unsteady Accuracy Tier").as_deref(),
        Some("unqualified"),
        "HDF tier agrees with the receipt on a run with redone steps"
    );
    let provenance: Value = serde_json::from_str(
        &unsteady_attr(&path("default-few"), "Fast Unsteady Provenance").unwrap(),
    )
    .unwrap();
    assert_eq!(provenance["accuracy_tier"], "unqualified");
    assert_eq!(
        provenance["accuracy_tier"],
        default["provenance"]["accuracy_tier"]
    );
    for name in [
        "Results/Summary/Compute Messages (text)",
        "Results/Summary/Compute Messages (rtf)",
    ] {
        let messages = compute_dataset(&path("default-few"), name);
        assert!(
            messages.contains("tier=unqualified (EXPERIMENTAL)"),
            "{name}"
        );
        assert!(messages.contains("(EXPERIMENTAL)"), "{name}");
    }
    // The permanent record is deterministic: a repeat writes the same results.
    solve(&plan, &path("default-repeat"), &[], &[]);
    assert_eq!(
        unsteady_attr(&path("default-repeat"), "Fast Unsteady Provenance"),
        unsteady_attr(&path("default-few"), "Fast Unsteady Provenance")
    );
    same_results(&path("default-few"), &path("default-repeat"));

    let exact = solve(&plan, &path("exact-few"), &[FLAG], &[]);
    let steps = &exact["engine_report"]["converged_steps"];
    assert_eq!(steps["steps_redone"], 0, "{steps}");
    assert_eq!(mark(&path("exact-few")), None);
    let receipt_tier = exact["engine_report"]["accuracy_tier"].as_str().unwrap();
    assert_eq!(
        unsteady_attr(&path("exact-few"), "Fast Unsteady Accuracy Tier").as_deref(),
        Some(receipt_tier),
        "HDF tier agrees with the receipt's non-redone tier"
    );
    let provenance: Value = serde_json::from_str(
        &unsteady_attr(&path("exact-few"), "Fast Unsteady Provenance").unwrap(),
    )
    .unwrap();
    assert_eq!(provenance["accuracy_tier"], receipt_tier);
}

#[test]
fn full_momentum_courant_steps() {
    let both = |file: &mut File| {
        swe(file);
        courant(file);
    };
    check("swe-courant", both, 3, 1e-3);
}
