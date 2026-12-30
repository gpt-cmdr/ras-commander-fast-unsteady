//! The corrections of native defects (docs/native-defects.md) on real runs: a correction that
//! changes a result is recorded, and one that the route does not have is refused.

#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{ROWS, Scratch, courant, plan, swe, text, wave, write_plan};
use fast_unsteady_bundle::hdf::{H5, Value as Attribute};
use fast_unsteady_h5::{
    File,
    build::{attr_i32, compound_strings_dataset},
};
use serde_json::{Value, json};
use std::path::Path;

const FACE_COURANT: &str = "--correct-face-courant-record";
const WITHDRAWAL: &str = "--correct-bc-withdrawal-volume";
const SI_GRAVITY: &str = "--correct-si-swe-gravity";
const DRYING: &str = "--correct-drying-cell-mass";
const NODE_INDEX: &str = "--correct-bc-node-index";

/// The exit code and the report of a solve.
fn solve(plan: &Path, out: &Path, more: &[&str]) -> (Option<i32>, Value) {
    let args = ["solve", text(plan), "--out", text(out), "--solver", "faer"];
    let done = common::cli().args(args).args(more).output().unwrap();
    let report = serde_json::from_slice(&done.stdout).unwrap_or_default();
    (done.status.code(), report)
}

/// The exit code and the report of `capabilities`.
fn capabilities(plan: &Path, more: &[&str]) -> (Option<i32>, Value) {
    let args = ["capabilities", text(plan), "--solver", "faer"];
    let done = common::cli().args(args).args(more).output().unwrap();
    (
        done.status.code(),
        serde_json::from_slice(&done.stdout).unwrap(),
    )
}

/// The refused features of a capability report.
fn refused(report: &Value) -> Vec<&Value> {
    let features = report["features"].as_array().unwrap();
    let refused = features.iter().filter(|f| f["support"] == "refused");
    refused.collect()
}

fn written(code: Option<i32>) -> bool {
    matches!(code, Some(0 | 4))
}

/// The corrections a result names, and its booked outflow in acre-feet.
fn recorded(out: &Path) -> (Option<String>, f64) {
    let h5 = H5::open(out).unwrap();
    let unsteady = h5.attrs("Results/Unsteady").unwrap();
    let names = unsteady.get("Fast Unsteady Corrections");
    let volumes = "Results/Unsteady/Summary/Volume Accounting/Volume Accounting 2D/Mesh";
    let outflow = h5.attrs(volumes).unwrap()["Cum Outflow"].as_f64().unwrap();
    let names = names.and_then(Attribute::as_text).map(str::to_owned);
    (names, outflow)
}

/// ND-2 acts on every step, whatever chooses its length, so both kinds of run record it.
#[test]
fn a_booked_withdrawal_is_recorded_on_fixed_and_courant_steps() {
    let scratch = Scratch::new("withdrawal");
    // Water is taken out of the area after the first intervals.
    let mut flow = vec![100.0; 8];
    flow.resize(ROWS, -50.0);
    for stepping in ["fixed", "courant"] {
        let mut file = plan(&flow);
        if stepping == "courant" {
            courant(&mut file);
        }
        let plan = write_plan(&scratch.path(stepping), &file);
        let [native, corrected] =
            ["native", "corrected"].map(|name| scratch.path(&format!("{stepping}-{name}.hdf")));

        let (code, report) = solve(&plan, &native, &[]);
        assert!(written(code), "{stepping}: {report}");
        assert_eq!(report["corrections"], json!([]), "{stepping}");
        let (names, native_outflow) = recorded(&native);
        assert_eq!(names, None, "{stepping}");

        let (code, report) = solve(&plan, &corrected, &[WITHDRAWAL]);
        assert!(written(code), "{stepping}: {report}");
        let (names, outflow) = recorded(&corrected);
        assert!(
            outflow > native_outflow,
            "{stepping}: {outflow} acre-ft, native {native_outflow}"
        );
        let nd2 = "ND-2 flow-hydrograph withdrawals booked as outflow";
        assert_eq!(report["corrections"], json!([nd2]), "{stepping}");
        // It differs from HEC-RAS on purpose, so it has no parity tier.
        let engine = &report["engine_report"];
        assert_eq!(engine["accuracy_tier"], "unqualified", "{stepping}");
        assert_eq!(engine["accuracy_tier_cap"]["feature"], "corrections");
        assert_eq!(engine["accuracy_tier_evidence"], json!([]));
        assert_eq!(names.as_deref(), Some(nd2), "{stepping}");
    }
}

/// Nothing says that a run is corrected when it is not: the engine that does not have a
/// correction refuses it before it writes anything.
#[test]
fn a_correction_is_refused_where_the_route_does_not_have_it() {
    let scratch = Scratch::new("refused-corrections");
    let diffusion = write_plan(&scratch.path("dw"), &plan(&wave(500.0)));
    let mut waves = plan(&wave(500.0));
    swe(&mut waves);
    let waves = write_plan(&scratch.path("swe"), &waves);
    let opt_in = ["--allow-unqualified-feature", channel::SWE_KEY];
    let cases = [
        (&waves, FACE_COURANT, "correction.face_courant_record"),
        (&waves, WITHDRAWAL, "correction.bc_withdrawal_volume"),
        (&waves, DRYING, "correction.drying_cell_mass"),
        (&diffusion, SI_GRAVITY, "correction.si_swe_gravity"),
    ];
    for (k, (plan, flag, key)) in cases.into_iter().enumerate() {
        let out = scratch.path(&format!("{k}.hdf"));
        let (code, report) = solve(plan, &out, &[&opt_in[..], &[flag]].concat());
        let refusal = &report["refusals"][0];
        assert_eq!((code, &refusal["key"]), (Some(3), &json!(key)), "{report}");
        assert!(refusal["detail"].as_str().unwrap().contains(flag));
        assert_eq!(report["output_written"], false);
        assert!(!out.exists(), "{flag}");

        // `capabilities` gives the same verdict, refusal and exit code.
        let (code, told) = capabilities(plan, &[&opt_in[..], &[flag]].concat());
        assert_eq!((code, &told["verdict"]), (Some(3), &json!("refused")));
        assert_eq!(refused(&told), [refusal], "{flag}");
        assert_eq!(told.get("opt_in_hints"), None, "no key admits {flag}");
        let (code, told) = capabilities(plan, &opt_in);
        assert!(written(code) && told["verdict"] == "supported", "{told}");
    }
}

/// The two commands agree on every correction and both equation sets, refused or not.
#[test]
fn capabilities_and_solve_agree_on_every_correction() {
    let scratch = Scratch::new("agreed-corrections");
    let mut waves = plan(&wave(500.0));
    swe(&mut waves);
    let opt_in = ["--allow-unqualified-feature", channel::SWE_KEY];
    for (name, file) in [("dw", plan(&wave(500.0))), ("swe", waves)] {
        let plan = write_plan(&scratch.path(name), &file);
        for flag in [FACE_COURANT, WITHDRAWAL, SI_GRAVITY, DRYING, NODE_INDEX] {
            let more = [&opt_in[..], &[flag]].concat();
            let out = scratch.path(&format!("{name}{flag}.hdf"));
            let (solved, _) = solve(&plan, &out, &more);
            let (told, report) = capabilities(&plan, &more);
            assert_eq!(solved, told, "{name} {flag}: {report}");
            // ND-5 covers every standalone 2D plan.
            let runs = flag == NODE_INDEX || (name == "swe") == (flag == SI_GRAVITY);
            assert_eq!(written(told), runs, "{name} {flag}");
        }
    }
}

/// ND-4 also depends on the plan: it books no flow of an internal boundary line. Both commands
/// refuse such a plan, `solve` before the result file is begun.
#[test]
fn a_plan_that_a_correction_does_not_cover_is_refused_by_both_commands() {
    let scratch = Scratch::new("uncovered-plan");
    let mut file = plan(&wave(500.0));
    channel::internal_line(&mut file);
    let plan = write_plan(&scratch.path("dw"), &file);
    let opt_in = ["--allow-unqualified-feature", channel::INTERNAL_LINE_KEY];
    let more = [&opt_in[..], &[DRYING]].concat();
    let out = scratch.path("out.hdf");
    let (code, report) = solve(&plan, &out, &more);
    let refusal = &report["refusals"][0];
    let key = json!("correction.drying_cell_mass");
    assert_eq!((code, &refusal["key"]), (Some(3), &key), "{report}");
    let detail = refusal["detail"].as_str().unwrap();
    assert!(detail.ends_with("internal boundary line"), "{detail}");
    assert!(!out.exists());
    let (code, told) = capabilities(&plan, &more);
    assert_eq!((code, refused(&told)), (Some(3), vec![refusal]), "{told}");
    let (code, told) = capabilities(&plan, &opt_in);
    assert!(written(code), "{told}");
}

/// Where the route has the correction but the plan cannot show the defect, the run goes on and
/// says that nothing was corrected: fixed steps keep no face Courant record, and a plan in US
/// Customary units has the right gravity.
#[test]
fn a_correction_without_effect_is_not_recorded() {
    let scratch = Scratch::new("idle-corrections");
    let diffusion = write_plan(&scratch.path("dw"), &plan(&wave(500.0)));
    let mut waves = plan(&wave(500.0));
    swe(&mut waves);
    let waves = write_plan(&scratch.path("swe"), &waves);
    let opt_in = ["--allow-unqualified-feature", channel::SWE_KEY];
    for (name, plan, flag) in [
        ("dw", &diffusion, FACE_COURANT),
        ("swe", &waves, SI_GRAVITY),
    ] {
        let out = scratch.path(&format!("{name}.hdf"));
        let (code, report) = solve(plan, &out, &[&opt_in[..], &[flag]].concat());
        assert!(written(code), "{name}: {report}");
        assert_eq!(recorded(&out).0, None, "{name}");
        let corrections = report["corrections"].as_array().unwrap();
        let corrected = |c: &Value| c.as_str().unwrap().starts_with("ND-");
        assert!(
            !corrections.iter().any(corrected),
            "{name}: {corrections:?}"
        );
    }
}

/// A plan with `nodes` in its node table, and `number` as the node index of the outlet.
fn numbered(nodes: &[[&str; 2]], number: i32) -> File {
    let mut file = plan(&wave(500.0));
    let rows: Vec<_> = nodes
        .iter()
        .map(|row| row.map(str::to_owned).to_vec())
        .collect();
    file.datasets.push(compound_strings_dataset(
        "Geometry/GeomPreprocess/Node Info/Node Attributes",
        &[("Type", 16), ("Name", 16)],
        &rows,
    ));
    for (line, number) in [("In", 1), ("Out", number)] {
        let path = format!("BCLine: {line}");
        let found = file.datasets.iter_mut().find(|d| d.name.ends_with(&path));
        let attrs = &mut found.unwrap().attrs;
        attrs.push(attr_i32("Node Index", number));
    }
    file
}

/// ND-5: HEC-RAS leaves out a line whose number is that of no 2D flow area, and so does a run
/// without the flag. With the flag the run equals that of the rightly numbered plan.
#[test]
fn a_misnumbered_line_is_left_out_until_it_is_corrected() {
    let scratch = Scratch::new("node-index");
    let mesh = [["2D Area", "Mesh"]];
    let [right, wrong] = [("right", 1), ("wrong", 7)]
        .map(|(name, number)| write_plan(&scratch.path(name), &numbered(&mesh, number)));
    let run = |plan: &Path, name: &str, more: &[&str]| {
        let out = scratch.path(&format!("{name}.hdf"));
        let (code, report) = solve(plan, &out, more);
        assert!(written(code), "{name}: {report}");
        let (names, outflow) = recorded(&out);
        (report, names, outflow)
    };
    let line =
        json!(["Event Conditions/Unsteady/Boundary Conditions/Normal Depths/2D: Mesh BCLine: Out"]);
    let told = |report: &Value| {
        let warnings = report["warnings"].as_array();
        warnings.is_some_and(|all| {
            all.iter()
                .any(|w| w.as_str().unwrap().contains("Node Index"))
        })
    };

    let (report, names, open) = run(&right, "right", &[NODE_INDEX]);
    assert!(open > 0.0);
    assert_eq!((names, told(&report)), (None, false));
    assert!(report["misnumbered_boundary_lines"].is_null());

    let (report, names, shut) = run(&wrong, "wrong", &[]);
    assert_eq!((names, shut, told(&report)), (None, 0.0, true));
    assert_eq!(report["corrections"], json!([]));
    assert_eq!(report["misnumbered_boundary_lines"], line);

    let (report, names, outflow) = run(&wrong, "corrected", &[NODE_INDEX]);
    let nd5 = "ND-5 boundary-condition lines applied whatever their Node Index";
    assert_eq!((names.as_deref(), outflow), (Some(nd5), open));
    assert_eq!(report["corrections"], json!([nd5]));
    assert_eq!(report["provenance"]["corrections"], json!([nd5]));
    assert!(told(&report));
    assert_eq!(report["misnumbered_boundary_lines"], line);

    // The number of another 2D area: HEC-RAS moves the line there or stops.
    let two = numbered(&[["2D Area", "Mesh"], ["2D Area", "Other"]], 2);
    let two = write_plan(&scratch.path("two"), &two);
    let out = scratch.path("two.hdf");
    let (code, report) = solve(&two, &out, &[]);
    assert_eq!(code, Some(3), "{report}");
    assert!(report.to_string().contains("bc.2d_node_index"), "{report}");
    assert!(!out.exists());
}

/// The summary of a batch names the corrections of its solves, whose own receipts are not printed.
#[test]
fn a_batch_names_the_corrections_of_its_solves() {
    let scratch = Scratch::new("batch-corrections");
    let mut flow = vec![100.0; 8];
    flow.resize(ROWS, -50.0);
    let plan = write_plan(&scratch.path("plan"), &plan(&flow));
    let two = format!("{0},{0}", text(&plan));
    let out = scratch.path("out");
    let batch = ["solve-ensemble", "--bundles", &two, "--out-dir", text(&out)];
    let mut command = common::cli();
    let done = command.args(batch).args(["--solver", "faer", WITHDRAWAL]);
    let done = done.output().unwrap();
    let reports = serde_json::Deserializer::from_slice(&done.stdout).into_iter::<Value>();
    let report = reports.last().unwrap().unwrap();
    let storms = report["solve_ensemble"]["per_storm"].as_array().unwrap();
    assert_eq!(storms.len(), 2, "{report}");
    for storm in storms {
        let nd2 = "ND-2 flow-hydrograph withdrawals booked as outflow";
        assert_eq!(storm["corrections"], json!([nd2]), "{storm}");
    }
}

/// The two settings that accept a diffusion-wave step sooner can change its results, so a run
/// with one of them is unqualified and says why.
#[test]
fn a_shortcut_of_the_step_test_marks_the_run() {
    let scratch = Scratch::new("step-shortcuts");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let settings = ["FAST_UNSTEADY_DW_ASPIN", "FAST_UNSTEADY_DW_OUTER2_SKIP"];
    for (value, marked) in [("1", true), ("0", false)] {
        for name in settings {
            let out = scratch.path(&format!("{name}-{value}.hdf"));
            let args = ["solve", text(&plan), "--out", text(&out), "--solver"];
            let mut command = common::cli();
            let done = command.args(args).arg("faer").env(name, value);
            let done = done.output().unwrap();
            let report: Value = serde_json::from_slice(&done.stdout).unwrap();
            let expected = if marked { json!([name]) } else { Value::Null };
            assert_eq!(report["assumption_switches"], expected, "{name}={value}");
            let tier = &report["engine_report"]["accuracy_tier"];
            assert!(!marked || tier == "unqualified", "{name}={value}: {tier}");
        }
    }
}
