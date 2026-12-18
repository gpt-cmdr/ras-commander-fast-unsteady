//! `capabilities` and `solve` must give one verdict for one bundle.
//!
//! Two classes were once supported by `capabilities` and refused by `solve`:
//!
//! - an inline gate method the FD model cannot represent (opening-centerline head, or a gate
//!   outside the free-flow broad-crested sluice form; BaldEagle p01 and ContExp p01/p03/p04 were
//!   the retained examples until that form was admitted: `geometry.inline_structure`);
//! - critical-boundary time slicing combined with storage areas, pump stations, lateral or inline
//!   structures, operation rules or a computed-start warm-up (`bc.critical_flow`), which `solve`
//!   refused only when a base step first requested a slice.
//!
//! The checks need retained compiled bundles, so they are opt-in. List the bundles with the
//! platform path-list separator in `FAST_UNSTEADY_CAPS_SOLVE_BUNDLES` (any bundles),
//! `FAST_UNSTEADY_INLINE_GATE_BUNDLES` (the inline gate class) and
//! `FAST_UNSTEADY_CRITICAL_FLOW_BUNDLES` (bundles whose `.b##` critical limit card is finite,
//! at least one of them on a model that carries one of the states above and slices).
//! `FAST_UNSTEADY_ABORT_BUNDLES` lists admitted plans whose solve stops at run time.
//! `FAST_UNSTEADY_OPT_IN_BUNDLES` lists bundles checked with the rule-set and experimental opt-ins
//! on both commands (the plans only an opt-in admits).
//! `FAST_UNSTEADY_IC_FINITE_BUNDLES` lists derived bundles whose `Initial Conditions/2D Flow
//! Areas/<area>` group holds finite per-cell values (the positive control for
//! `ic.2d_initial_conditions`), `FAST_UNSTEADY_IC_NAN_BUNDLES` the same group with every value
//! NaN, and `FAST_UNSTEADY_MINOR_LOSS_BUNDLES` derived bundles of an otherwise admitted plan with
//! one non-zero cross section `Minor Loss` (`FAST_UNSTEADY_MINOR_LOSS_ZERO_BUNDLES`: the same
//! plan with the column zero or NaN, which stays admitted).
//! `FAST_UNSTEADY_SIDECAR_GUARD_BUNDLES` lists bundles that carry a plan input only the boundary
//! sidecar or the internal-boundary types show (`plan.auto_calibration`,
//! `plan.flow_roughness_factors`, `bc.forced_stage_internal`): the retained Manning'snCalibra
//! plans and derived variants of an admitted plan. `FAST_UNSTEADY_SIDECAR_GUARD_ONLY_BUNDLES`
//! lists derived variants whose one change is such an input, so the key is the only refusal;
//! `FAST_UNSTEADY_SIDECAR_GUARD_CLEAN_BUNDLES` the unmodified controls and identity-factor
//! variants, which stay admitted.

mod common;

use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Output;

fn fast_unsteady(args: &[&Path]) -> Output {
    common::cli()
        .args(args)
        .output()
        .expect("start fast-unsteady")
}

fn json(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "JSON on stdout ({e}): {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn keys(refusals: &[Value]) -> BTreeSet<String> {
    refusals
        .iter()
        .map(|r| r["key"].as_str().expect("a refusal key").to_owned())
        .collect()
}

/// The compiled `.tmp.hdf` bundles `variable` lists, or `None` after the `skipping` line when it
/// is unset (see `common::data_variable`).
fn listed(variable: &str) -> Option<Vec<PathBuf>> {
    let list = common::data_variable(variable, "the listed compiled bundles")?;
    let bundles: Vec<_> = std::env::split_paths(&list).collect();
    assert!(!bundles.is_empty(), "{variable} lists no bundle");
    Some(bundles)
}

/// The rule-set opt-in and the four experimental opt-ins, as `capabilities` and `solve` take them.
const LEGACY_OPT_INS: [&str; 9] = [
    "--allow-unqualified-ruleset",
    "--allow-unqualified-feature",
    "event.2d_rainfall",
    "--allow-unqualified-feature",
    "plan.2d_adaptive_time_step",
    "--allow-unqualified-feature",
    "plan.breach",
    "--allow-unqualified-feature",
    "geometry.same_mesh_experimental",
];

/// `args` followed by `flags`, as paths.
fn with_flags<'a>(mut args: Vec<&'a Path>, flags: &'a [&str]) -> Vec<&'a Path> {
    args.extend(flags.iter().map(Path::new));
    args
}

/// Runs `capabilities` and `solve` on one bundle, with the same extra `flags` on both, and
/// asserts that they agree: the same verdict and, for a refusal, the same refusal keys. Returns
/// the verdict and the keys.
fn agree_with(bundle: &Path, index: usize, flags: &[&str]) -> (bool, BTreeSet<String>) {
    let capabilities = fast_unsteady(&with_flags(vec![Path::new("capabilities"), bundle], flags));
    let report = json(&capabilities);
    let capability_refusals: Vec<Value> = report["features"]
        .as_array()
        .expect("capability features")
        .iter()
        .filter(|f| f["support"] == "refused")
        .cloned()
        .collect();
    // Exit 4 is a supported plan that completes with omitted outputs (a restart file, DSS
    // output, ...): a supported verdict, as exit 0 is.
    let supported = matches!(capabilities.status.code(), Some(0 | 4));
    assert_eq!(report["verdict"] == "supported", supported, "{bundle:?}");
    assert_eq!(supported, capability_refusals.is_empty(), "{bundle:?}");

    let out = std::env::temp_dir().join(format!(
        "fast-unsteady-caps-solve-{}-{index}.hdf",
        std::process::id()
    ));
    assert!(!out.exists());
    let solve = fast_unsteady(&with_flags(
        vec![Path::new("solve"), bundle, Path::new("--out"), &out],
        flags,
    ));
    let written = out.exists();
    if written {
        std::fs::remove_file(&out).expect("remove the solve output this test created");
    }
    let mut record_name = out.file_name().expect("an output file name").to_owned();
    record_name.push(".omitted_outputs.json");
    let record = out.with_file_name(record_name);
    if record.exists() {
        std::fs::remove_file(&record).expect("remove the omitted-outputs record this test created");
    }
    match solve.status.code() {
        Some(code @ (0 | 4)) => {
            assert!(supported, "{bundle:?}: solved, but capabilities refused it");
            assert!(written, "{bundle:?}: solve exit {code} wrote no output");
            assert_eq!(
                Some(code),
                capabilities.status.code(),
                "{bundle:?}: the two commands exit differently on a completed plan"
            );
        }
        Some(3) => {
            let solved = json(&solve);
            assert_eq!(solved["output_written"], false, "{bundle:?}");
            assert!(
                !supported,
                "{bundle:?}: capabilities supported it, solve refused it: {}",
                String::from_utf8_lossy(&solve.stdout)
            );
            let refusals = solved["refusals"].as_array().expect("solve refusals");
            assert_eq!(
                keys(refusals),
                keys(&capability_refusals),
                "{bundle:?}: refusal keys differ between capabilities and solve"
            );
        }
        other => panic!(
            "{bundle:?}: solve exit {other:?}: {}{}",
            String::from_utf8_lossy(&solve.stdout),
            String::from_utf8_lossy(&solve.stderr)
        ),
    }
    (supported, keys(&capability_refusals))
}

/// Checks every listed bundle and fails at the end, naming each bundle on which the two commands
/// disagree, so one run gives the whole list rather than the first mismatch. `None` when the
/// variable is unset (the test then skips).
fn agree_on_all(variable: &str) -> Option<Vec<(PathBuf, bool, BTreeSet<String>)>> {
    agree_on_all_with(variable, &[])
}

/// [`agree_on_all`] with the same extra flags on both commands.
fn agree_on_all_with(
    variable: &str,
    flags: &[&str],
) -> Option<Vec<(PathBuf, bool, BTreeSet<String>)>> {
    let mut agreed = Vec::new();
    let mut disagreed = Vec::new();
    for (index, bundle) in listed(variable)?.into_iter().enumerate() {
        match std::panic::catch_unwind(|| agree_with(&bundle, index, flags)) {
            Ok((supported, refused)) => {
                println!("{bundle:?}: supported={supported} refusal keys={refused:?}");
                agreed.push((bundle, supported, refused));
            }
            Err(_) => disagreed.push(bundle),
        }
    }
    assert!(
        disagreed.is_empty(),
        "capabilities and solve disagree on {} of {} bundles: {disagreed:#?}",
        disagreed.len(),
        disagreed.len() + agreed.len()
    );
    Some(agreed)
}

#[test]
#[ignore = "requires retained compiled bundles: set FAST_UNSTEADY_CAPS_SOLVE_BUNDLES to a path list"]
fn capabilities_and_solve_agree_on_every_listed_bundle() {
    agree_on_all("FAST_UNSTEADY_CAPS_SOLVE_BUNDLES");
}

#[test]
#[ignore = "requires retained compiled bundles: set FAST_UNSTEADY_INLINE_GATE_BUNDLES to a path list"]
fn inline_gate_class_capabilities_equal_solve() {
    agree_on_all("FAST_UNSTEADY_INLINE_GATE_BUNDLES");
}

/// The experimental opt-ins admit plans the default flags refuse. A plan they admit must be a
/// plan `solve` accepts under the same flags: a verdict `capabilities` gives and `solve` then
/// rejects is a promise broken after the user chose to take the risk. List the plans the opt-ins
/// are used on (BaldEagle p06 and p18c are the two that exercise rain, Courant stepping and
/// connections together).
#[test]
#[ignore = "requires bundles: set FAST_UNSTEADY_OPT_IN_BUNDLES to a path list"]
fn capabilities_and_solve_agree_on_every_listed_bundle_under_the_opt_ins() {
    agree_on_all_with("FAST_UNSTEADY_OPT_IN_BUNDLES", &LEGACY_OPT_INS);
}

/// An admitted plan whose solve stops at run time (`engine.abort`: a stage change beyond the plan's
/// abort tolerance) cannot be refused by `capabilities`, which reads no hydraulics. The stop must
/// still reach the receipt as a typed entry, not as a bare exit 3.
#[test]
#[ignore = "requires plans whose solve aborts: set FAST_UNSTEADY_ABORT_BUNDLES to a path list"]
fn a_run_time_abort_is_a_keyed_receipt() {
    let Some(bundles) = listed("FAST_UNSTEADY_ABORT_BUNDLES") else {
        return;
    };
    for (index, bundle) in bundles.into_iter().enumerate() {
        let capabilities = fast_unsteady(&[Path::new("capabilities"), &bundle]);
        assert!(
            matches!(capabilities.status.code(), Some(0 | 4)),
            "{bundle:?}: a run-time abort is only expected on an admitted plan (exit {:?})",
            capabilities.status.code()
        );
        let out = std::env::temp_dir().join(format!(
            "fast-unsteady-abort-{}-{index}.hdf",
            std::process::id()
        ));
        assert!(!out.exists());
        let solve = fast_unsteady(&[Path::new("solve"), &bundle, Path::new("--out"), &out]);
        assert!(!out.exists(), "{bundle:?}: an aborted solve wrote output");
        assert_eq!(solve.status.code(), Some(3), "{bundle:?}");
        let solved = json(&solve);
        assert_eq!(solved["verdict"], "failed", "{bundle:?}");
        assert_eq!(solved["output_written"], false, "{bundle:?}");
        let entries = solved["refusals"]
            .as_array()
            .unwrap_or_else(|| panic!("{bundle:?}: a failed solve carries a typed refusals list"));
        assert_eq!(entries.len(), 1, "{bundle:?}");
        assert_eq!(entries[0]["feature"], "engine.abort", "{bundle:?}");
        assert_eq!(entries[0], solved["error"], "{bundle:?}");
        let detail = entries[0]["detail"].as_str().expect("an abort detail");
        assert!(
            detail.contains("abort tolerance") && detail.contains("simulation hour"),
            "{bundle:?}: the abort says what stopped and when: {detail}"
        );
        println!("{bundle:?}: {detail}");
    }
}

#[test]
#[ignore = "requires derived bundles: set FAST_UNSTEADY_CRITICAL_FLOW_BUNDLES to a path list"]
fn critical_flow_class_capabilities_equal_solve() {
    let Some(results) = agree_on_all("FAST_UNSTEADY_CRITICAL_FLOW_BUNDLES") else {
        return;
    };
    // The class is not vacuous: at least one listed bundle is refused for slicing with state.
    assert!(
        results
            .iter()
            .any(|(_, _, refused)| refused.contains("bc.critical_flow")),
        "no listed bundle carries the bc.critical_flow refusal"
    );
}

/// Per-cell initial water surface is applied by no route. A `2D Flow Areas` group with finite
/// values is refused by both commands under `ic.2d_initial_conditions`, on 2D-only and coupled
/// plans alike. The group with every value NaN is the form HEC-RAS writes when none is set: the
/// 2D model read refuses it too, so the same key names it.
#[test]
#[ignore = "requires derived bundles: set FAST_UNSTEADY_IC_FINITE_BUNDLES to a path list"]
fn per_cell_initial_conditions_are_refused_by_key_in_both_commands() {
    let Some(finite) = agree_on_all("FAST_UNSTEADY_IC_FINITE_BUNDLES") else {
        return;
    };
    for (bundle, supported, refused) in &finite {
        assert!(
            !supported,
            "{bundle:?}: finite per-cell values were admitted"
        );
        assert!(
            refused.contains("ic.2d_initial_conditions"),
            "{bundle:?}: refusal keys {refused:?} lack ic.2d_initial_conditions"
        );
        assert!(
            !refused.contains("route.model_rejected"),
            "{bundle:?}: the model rejection must not hide the typed key: {refused:?}"
        );
    }
    if std::env::var_os("FAST_UNSTEADY_IC_NAN_BUNDLES").is_some() {
        for (bundle, supported, refused) in agree_on_all("FAST_UNSTEADY_IC_NAN_BUNDLES")
            .into_iter()
            .flatten()
        {
            assert!(
                !supported,
                "{bundle:?}: a 2D plan with the per-cell group was admitted"
            );
            assert!(
                refused.contains("ic.2d_initial_conditions"),
                "{bundle:?}: {refused:?}"
            );
        }
    }
}

/// A non-zero cross section `Minor Loss` is applied by no engine. On a plan that is otherwise
/// admitted it is the only refusal, in both commands; a zero or NaN column changes nothing.
#[test]
#[ignore = "requires derived bundles: set FAST_UNSTEADY_MINOR_LOSS_BUNDLES to a path list"]
fn xs_minor_loss_is_the_only_refusal_in_both_commands() {
    for (bundle, supported, refused) in agree_on_all("FAST_UNSTEADY_MINOR_LOSS_BUNDLES")
        .into_iter()
        .flatten()
    {
        assert!(!supported, "{bundle:?}: a non-zero Minor Loss was admitted");
        assert_eq!(
            refused,
            BTreeSet::from(["geometry.xs_minor_loss".to_owned()]),
            "{bundle:?}: the minor loss must be the only refusal"
        );
    }
    if std::env::var_os("FAST_UNSTEADY_MINOR_LOSS_ZERO_BUNDLES").is_some() {
        for (bundle, supported, refused) in agree_on_all("FAST_UNSTEADY_MINOR_LOSS_ZERO_BUNDLES")
            .into_iter()
            .flatten()
        {
            assert!(
                supported,
                "{bundle:?}: a zero or NaN Minor Loss was refused: {refused:?}"
            );
        }
    }
}

/// The three plan inputs the solver does not model and only the boundary sidecar or the internal
/// boundary types reveal are refused by key in both commands, on every route. A plan with one of
/// them as its only change reports that key alone; the unmodified plan stays admitted.
const SIDECAR_GUARD_KEYS: [&str; 3] = [
    "plan.auto_calibration",
    "plan.flow_roughness_factors",
    "bc.forced_stage_internal",
];

#[test]
#[ignore = "requires bundles: set FAST_UNSTEADY_SIDECAR_GUARD_BUNDLES to a path list"]
fn sidecar_only_plan_inputs_are_refused_by_key_in_both_commands() {
    for (bundle, supported, refused) in agree_on_all("FAST_UNSTEADY_SIDECAR_GUARD_BUNDLES")
        .into_iter()
        .flatten()
    {
        assert!(!supported, "{bundle:?}: a sidecar-only input was admitted");
        assert!(
            SIDECAR_GUARD_KEYS.iter().any(|key| refused.contains(*key)),
            "{bundle:?}: refusal keys {refused:?} name none of {SIDECAR_GUARD_KEYS:?}"
        );
    }
    if std::env::var_os("FAST_UNSTEADY_SIDECAR_GUARD_ONLY_BUNDLES").is_some() {
        for (bundle, supported, refused) in agree_on_all("FAST_UNSTEADY_SIDECAR_GUARD_ONLY_BUNDLES")
            .into_iter()
            .flatten()
        {
            assert!(!supported, "{bundle:?}: a sidecar-only input was admitted");
            assert!(
                refused.len() == 1 && SIDECAR_GUARD_KEYS.iter().any(|key| refused.contains(*key)),
                "{bundle:?}: the guard key must be the only refusal: {refused:?}"
            );
        }
    }
    if std::env::var_os("FAST_UNSTEADY_SIDECAR_GUARD_CLEAN_BUNDLES").is_some() {
        for (bundle, supported, refused) in
            agree_on_all("FAST_UNSTEADY_SIDECAR_GUARD_CLEAN_BUNDLES")
                .into_iter()
                .flatten()
        {
            assert!(supported, "{bundle:?}: refused: {refused:?}");
        }
    }
}
