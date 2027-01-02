//! Settings of the environment change no result unseen and mix up no record. The probe settings of
//! an earlier build are refused, the volume test that counts dry cells needs its opt-in and stands
//! in the receipt, and so is a record file that solves at once would share. Every run is a process
//! of its own, with settings of its own.

#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{ROWS, Scratch, courant, plan, text, wave, write_plan};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::Attr;
use fast_unsteady_h5::build::{F32, compound_strings_dataset};
use serde_json::{Value, json};
use std::path::Path;

const FORCING_START: &str = "FAST_UNSTEADY_PROBE_FORCING_START";
const STOP_AFTER_STEPS: &str = "FAST_UNSTEADY_STOP_AFTER_STEPS";
const STEP_STATS: &str = "FAST_UNSTEADY_STEP_STATS";
const STRICT_VOLUME: &str = "FAST_UNSTEADY_STRICT_VOLUME";
const VOLUME_BALANCE: &str = "FAST_UNSTEADY_VOLUME_BALANCE";
/// The two-hour window in steps of 30 seconds.
const STEPS: usize = 240;

/// Variables and their values.
type Settings<'a> = &'a [(&'a str, &'a str)];

/// The exit code of a run, the last report it printed and what it said.
struct Ended {
    code: Option<i32>,
    report: Value,
    stderr: String,
}

impl Ended {
    /// A result was written, with or without outputs left out of it.
    fn written(&self) -> bool {
        matches!(self.code, Some(0 | 4))
    }

    fn refused_features(&self) -> Vec<&Value> {
        self.report["features"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|f| f["support"] == "refused")
            .collect()
    }

    /// The key it was refused with, `null` for none.
    fn refusal(&self) -> &Value {
        let batch = &self.report["solve_ensemble"];
        let report = if batch.is_null() { &self.report } else { batch };
        &report["refusals"][0]["key"]
    }
}

fn run(args: &[&str], settings: Settings) -> Ended {
    let mut command = common::cli();
    let done = command.args(args).envs(settings.iter().copied());
    let done = done.output().unwrap();
    let reports = serde_json::Deserializer::from_slice(&done.stdout);
    let last = reports.into_iter().last();
    Ended {
        code: done.status.code(),
        report: last.and_then(Result::ok).unwrap_or_default(),
        stderr: String::from_utf8(done.stderr).unwrap(),
    }
}

/// The files under `dir`, however deep.
fn files(dir: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(dir).into_iter().flatten();
    let paths = entries.map(|entry| entry.unwrap().path());
    let nested = paths.flat_map(|path| match path.is_dir() {
        true => files(&path),
        false => vec![text(&path).to_owned()],
    });
    nested.collect()
}

fn solve(plan: &Path, out: &Path, more: &[&str], settings: Settings) -> Ended {
    let args = ["solve", text(plan), "--out", text(out), "--solver", "faer"];
    run(&[&args, more].concat(), settings)
}

/// The first dataset or attribute of the results that differs.
fn difference(a: &Path, b: &Path) -> Option<String> {
    let (a, b) = (H5::open(a).unwrap(), H5::open(b).unwrap());
    a.difference(&b, "Results").unwrap()
}

#[test]
fn a_rejected_2d_model_reports_the_missing_dataset_once() {
    let scratch = Scratch::new("rejected-bridge");
    let mut file = plan(&wave(500.0));
    channel::bridge_without_samples(&mut file);
    file.datasets.push(compound_strings_dataset(
        "Geometry/Land Cover (Manning's n)/Attributes",
        &[("Name", 16)],
        &[vec!["Region".into()]],
    ));
    let hdf = write_plan(&scratch.path("plan"), &file);
    let flags = ["--allow-unqualified-feature", "geometry.2d_bridges"];
    let args = ["capabilities", text(&hdf), "--solver", "faer"];
    // A probe can reach the reader by admitting the bridge. It cannot establish
    // that the missing model would handle the other features.
    let before = run(&[&args[..], &["--qualified-only"]].concat(), &[]);
    assert_eq!(before.code, Some(3));
    assert_eq!(
        before.report["opt_in"]["admits"],
        json!({"geometry.2d_bridges": ["geometry.2d_bridges"]})
    );

    let caps = run(&[&args[..], &flags].concat(), &[]);
    assert_eq!(caps.code, Some(3), "{}", caps.report);
    assert_eq!(caps.report["verdict"], "refused");
    let refused = caps.refused_features();
    assert_eq!(refused.len(), 1, "{refused:?}");
    assert_eq!(refused[0]["key"], "route.model_rejected");
    // Missing 2DBR tables now trigger layout derivation. Its first missing
    // input on this deliberately incomplete mesh is the face perimeter table.
    assert_eq!(
        refused[0]["detail"],
        "2d_diffusion_wave: Crossing: missing dataset Geometry/2D Flow Areas/Mesh/Faces Perimeter Info"
    );
    for extra in [&[][..], &flags[..]] {
        let matrix = run(
            &[&["capabilities", text(&hdf), "--all-solvers"][..], extra].concat(),
            &[],
        );
        assert_eq!(matrix.code, Some(3));
        let row = &matrix.report["solvers"][1];
        assert_eq!(row["solver"], "faer");
        assert_eq!(row["status"], "refused");
        assert_eq!(row["reason_key"], "route.model_rejected");
        assert_eq!(row["refusals"], json!([refused[0]]));
        assert_eq!(row["opt_in_keys"], json!([]));
        assert!(!row.to_string().contains("this route was not built"));
        assert!(!row["plain_reason"].as_str().unwrap().contains("Geometry/"));
        let single = run(&[&args[..], extra].concat(), &[]);
        assert_eq!(single.refused_features(), refused);
    }
    assert!(!caps.report.to_string().contains("this route was not built"));

    let out = scratch.path("out.hdf");
    let solved = solve(&hdf, &out, &flags, &[]);
    assert_eq!(solved.code, Some(3));
    assert_eq!(solved.report["verdict"], "refused");
    assert_eq!(solved.report["output_written"], false);
    assert!(!out.exists());
    let refusals = solved.report["refusals"].as_array().unwrap();
    assert_eq!(refusals.len(), 1);
    assert_eq!(refusals[0]["key"], refused[0]["key"]);
    assert_eq!(refusals[0]["detail"], refused[0]["detail"]);
}

#[test]
fn an_unsupported_equation_set_still_refuses_the_plan_before_building() {
    let scratch = Scratch::new("unsupported-equation");
    let mut file = plan(&wave(500.0));
    channel::set(
        &mut file,
        channel::PARAMETERS,
        channel::text_attr("2D Equation Set", "Unknown"),
    );
    let hdf = write_plan(&scratch.path("plan"), &file);
    let caps = run(&["capabilities", text(&hdf), "--solver", "faer"], &[]);
    assert_eq!(caps.code, Some(3));
    let keys: Vec<_> = caps
        .refused_features()
        .into_iter()
        .map(|f| f["key"].as_str().unwrap())
        .collect();
    assert!(keys.contains(&"plan.2d_equation_set"), "{keys:?}");
    assert!(!keys.contains(&"route.model_rejected"));
}

/// A run that starts inside its storm or leaves out warm-up steps is none of the plan. The probes
/// of `advise` alone do either, and no variable makes a result of one: not when the plan ends
/// before the step limit does, not when the limit ends it, and not as a saved state.
#[test]
fn no_run_takes_the_settings_of_a_probe() {
    let scratch = Scratch::new("probe-settings");
    let short = write_plan(&scratch.path("short"), &plan(&wave(500.0)));
    let mut stepping = plan(&wave(500.0));
    courant(&mut stepping);
    let stepping = write_plan(&scratch.path("stepping"), &stepping);
    let graph = scratch.path("graph.toml");
    std::fs::write(&graph, format!("[nodes.a]\nplan = {:?}\n", text(&short))).unwrap();

    let out = scratch.path("out");
    let [result, states, results] = ["a.hdf", "states", "results"].map(|name| out.join(name));
    let two = format!("{0},{0}", text(&short));
    let solve = |plan| ["solve", text(plan), "--out", text(&result)];
    let batch = ["solve-ensemble", "--bundles", &two, "--out-dir"];
    let batch = |mode| [&batch[..], &[text(&results), "--ensemble-mode", mode]].concat();
    let graph = ["solve-dag", "--graph", text(&graph), "--out-dir"];
    let state = [
        ("FAST_UNSTEADY_STATE_DUMP_DIR", text(&states)),
        ("FAST_UNSTEADY_STATE_DUMP_HOURS", "0.5"),
    ];
    let runs: [(&str, Vec<&str>, Settings); 5] = [
        ("solve", solve(&short).into(), &[]),
        ("saved state", solve(&stepping).into(), &state),
        ("batch in turn", batch("sequential"), &[]),
        ("batch at once", batch("concurrent"), &[]),
        ("graph", [&graph[..], &[text(&results)]].concat(), &[]),
    ];
    let mut wrong = Vec::new();
    for (name, command, more) in &runs {
        let command = [&command[..], &["--solver", "faer"]].concat();
        for limit in ["1000", "3"] {
            std::fs::create_dir_all(&states).unwrap();
            let probe = [(FORCING_START, "1800"), (STOP_AFTER_STEPS, limit)];
            let ended = run(&command, &[&probe[..], more].concat());
            let (code, key, left) = (ended.code, ended.refusal(), files(&out));
            if code != Some(3) || key != "run.probe_setting" || !left.is_empty() {
                wrong.push(format!(
                    "{name}, {limit} steps: exit {code:?}, refused {key}, {left:?}"
                ));
            }
            std::fs::remove_dir_all(&out).unwrap();
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Windows takes a name in any case for the same variable, so a probe setting is refused there in
/// any case. Elsewhere this is another variable, and the plan is solved.
#[test]
fn a_probe_setting_has_no_case_on_windows() {
    let scratch = Scratch::new("probe-setting-case");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let out = scratch.path("a.hdf");
    let name = FORCING_START.to_lowercase();
    let ended = solve(&plan, &out, &[], &[(&name, "1800")]);
    let refused = ended.code == Some(3) && ended.refusal() == "run.probe_setting";
    let came = (refused, ended.written(), out.exists());
    let expected = (cfg!(windows), !cfg!(windows), !cfg!(windows));
    assert_eq!(came, expected, "exit {:?}: {}", ended.code, ended.stderr);
}

/// A step limit alone changes no step: a plan that ends first gives its own result, with a record
/// of its steps, and one that is stopped gives none.
#[test]
fn a_step_limit_gives_the_result_of_the_plan_or_none() {
    let scratch = Scratch::new("step-limit");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let [plain, limited, stopped, record] =
        ["plain.hdf", "limited.hdf", "stopped.hdf", "steps.csv"].map(|name| scratch.path(name));
    assert!(solve(&plan, &plain, &[], &[]).written());
    let settings = [(STOP_AFTER_STEPS, "1000"), (STEP_STATS, text(&record))];
    let ended = solve(&plan, &limited, &[], &settings);
    assert!(ended.written(), "{}", ended.stderr);
    assert_eq!(difference(&plain, &limited), None);
    let rows = std::fs::read_to_string(&record).unwrap();
    assert_eq!(rows.lines().count(), 1 + STEPS);

    let ended = solve(&plan, &stopped, &[], &[(STOP_AFTER_STEPS, "3")]);
    assert_eq!(ended.code, Some(3));
    let why = ended.report["refusals"][0]["detail"].as_str().unwrap();
    assert!(why.contains("run.probe_complete: 3 steps"), "{why}");
    assert!(!stopped.exists());
}

/// Dry cells in the volume test change when a step has converged, and so the results. The variable
/// alone is refused; with the opt-in the receipt names the test, and the result is unqualified.
#[test]
fn the_volume_test_of_dry_cells_needs_its_opt_in_and_stands_in_the_receipt() {
    let scratch = Scratch::new("strict-volume");
    // Water is taken out until cells run dry.
    let mut flow = vec![100.0; 8];
    flow.resize(ROWS, -50.0);
    let plan = write_plan(&scratch.path("plan"), &plan(&flow));
    let [plain, refused, strict, allowed] =
        ["plain", "refused", "strict", "allowed"].map(|name| scratch.path(name).join("a.hdf"));
    for out in [&plain, &refused, &strict, &allowed] {
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    }
    let key = "solver.strict_volume";
    let on = [(STRICT_VOLUME, "1")];
    let opt_in = ["--allow-unqualified-feature", key];

    let ended = solve(&plan, &plain, &[], &[]);
    assert!(ended.written(), "{}", ended.stderr);
    let tested = |ended: &Ended| ended.report["engine_report"]["volume_test"].clone();
    let default = tested(&ended);

    let ended = solve(&plan, &refused, &[], &on);
    let marked = &ended.report["unqualified_features_used"];
    let written = refused.exists().then(|| difference(&plain, &refused));
    assert_eq!(
        ended.code,
        Some(3),
        "marked {marked}, first difference {written:?}"
    );
    assert_eq!(ended.refusal(), key);
    assert_eq!(files(refused.parent().unwrap()), Vec::<String>::new());

    let ended = solve(&plan, &strict, &opt_in, &on);
    assert!(ended.written(), "{}", ended.stderr);
    assert!(
        difference(&plain, &strict).is_some(),
        "the test changes this plan"
    );
    assert_eq!(
        (default, tested(&ended)),
        (json!("wet_cells"), json!("all_cells"))
    );
    assert_eq!(
        ended.report["engine_report"]["accuracy_tier"],
        "unqualified"
    );
    assert_eq!(ended.report["unqualified_features_used"], json!([key]));

    // The opt-in asks for nothing.
    let ended = solve(&plan, &allowed, &opt_in, &[]);
    assert_eq!(difference(&plain, &allowed), None);
    assert_eq!(tested(&ended), "wet_cells");
    assert!(ended.report["unqualified_features_used"].is_null());

    // Other loops do not have the test.
    let mut waves = channel::plan(&flow);
    channel::swe(&mut waves);
    let waves = write_plan(&scratch.path("swe"), &waves);
    let more = [
        &opt_in[..],
        &["--allow-unqualified-feature", channel::SWE_KEY],
    ]
    .concat();
    let ended = solve(&waves, &refused, &more, &on);
    assert_eq!((ended.code, ended.refusal()), (Some(3), &json!(key)));
    assert!(!refused.exists());
}

/// The error percent of the volume accounting in a result, as HEC-RAS defines it.
fn volume_error_percent(out: &Path) -> f64 {
    let path = "Results/Unsteady/Summary/Volume Accounting/Volume Accounting 2D/Mesh";
    let h5 = H5::open(out).unwrap();
    h5.attrs(path).unwrap()["Error Percent"].as_f64().unwrap()
}

/// The water surface of every cell at the end of a run.
fn final_stages(out: &Path) -> Vec<f32> {
    let rows = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let path = format!("{rows}/2D Flow Areas/Mesh/Water Surface");
    let (shape, values) = H5::open(out).unwrap().f32_array(&path).unwrap();
    values[values.len() - shape[1] as usize..].to_vec()
}

/// Correction ND-4. Cells that drain below their bed make water in HEC-RAS and in the default run,
/// which says so; with the flag the balance closes, and the run names the correction.
#[test]
fn drained_cells_make_water_only_without_the_correction() {
    let scratch = Scratch::new("drying-mass");
    // The inflow stops, and a steep outlet asks its cells for more water than they hold.
    let mut flow = vec![300.0; 8];
    flow.resize(ROWS, 0.0);
    let flag = "--correct-drying-cell-mass";
    for theta in [0.6_f32, 1.0] {
        for by_courant in [false, true] {
            let name = format!("{theta}-{by_courant}");
            let mut file = plan(&flow);
            let values = Attr::numbers("2D Theta", F32, 1, theta.to_le_bytes().to_vec());
            channel::set(&mut file, channel::PARAMETERS, values);
            let mut datasets = file.datasets.iter_mut();
            let outlet = datasets.find(|d| d.name.contains("Normal Depths")).unwrap();
            outlet.data = 1.0_f32.to_le_bytes().to_vec();
            if by_courant {
                courant(&mut file);
            }
            let plan = write_plan(&scratch.path(&name), &file);
            let [native, kept] =
                ["native", "kept"].map(|kind| scratch.path(&format!("{name}-{kind}.hdf")));

            let ended = solve(&plan, &native, &[], &[]);
            assert!(ended.written(), "{name}: {}", ended.stderr);
            let error = volume_error_percent(&native);
            let warned = ended.stderr.contains("the water balance is off by");
            assert_eq!(warned, error >= 0.1, "{name}: {error} %, {}", ended.stderr);
            if theta < 1.0 && !by_courant {
                assert!(warned, "{name}: {error} %");
                assert!(ended.stderr.contains(flag));
            }

            let ended = solve(&plan, &kept, &[flag], &[]);
            assert!(ended.written(), "{name}: {}", ended.stderr);
            assert_eq!(final_stages(&kept), final_stages(&native), "{name}");
            let error = volume_error_percent(&kept);
            assert!(error < 1e-5, "{name}: {error} % with the correction");
            assert!(
                !ended.stderr.contains("the water balance is off by"),
                "{}",
                ended.stderr
            );
            let listed = ended.report["corrections"].as_array().unwrap();
            assert!(
                listed
                    .iter()
                    .any(|c| c.as_str().unwrap().starts_with("ND-4")),
                "{name}: {listed:?}"
            );
        }
    }

    // SWE-ELM steps are not corrected.
    let mut waves = plan(&flow);
    channel::swe(&mut waves);
    let waves = write_plan(&scratch.path("swe"), &waves);
    let out = scratch.path("swe.hdf");
    let opt_in = ["--allow-unqualified-feature", channel::SWE_KEY, flag];
    let ended = solve(&waves, &out, &opt_in, &[]);
    let key = json!("correction.drying_cell_mass");
    assert_eq!((ended.code, ended.refusal()), (Some(3), &key));
    assert!(!out.exists());
}

/// The opt-in of an SWE-ELM normal-depth line is named, so that a run records it, on an area with a
/// connection as on one without.
#[test]
fn a_connection_does_not_hide_the_normal_depth_opt_in() {
    let scratch = Scratch::new("normal-depth-key");
    for connection in [false, true] {
        let mut file = channel::plan(&wave(500.0));
        channel::swe(&mut file);
        if connection {
            let (fields, row): (Vec<_>, Vec<_>) = [
                ("Type", "Connection"),
                ("Mode", "Weir/Gate"),
                ("Connection", "Weir"),
                ("US Type", "2D"),
                ("US SA/2D", "Mesh"),
                ("DS Type", "2D"),
                ("DS SA/2D", "Mesh"),
                ("Weir Shape", "Broad Crested"),
            ]
            .map(|(name, value)| ((name, 16), value.to_owned()))
            .into_iter()
            .unzip();
            let table = "Geometry/Structures/Attributes";
            file.datasets
                .push(compound_strings_dataset(table, &fields, &[row]));
        }
        let plan = write_plan(&scratch.path(&format!("plan-{connection}")), &file);
        let done = common::cli()
            .args(["capabilities", text(&plan), "--qualified-only"])
            .output()
            .unwrap();
        let told = String::from_utf8_lossy(&[done.stdout, done.stderr].concat()).into_owned();
        assert_eq!(done.status.code(), Some(3), "{told}");
        assert!(told.contains(channel::SWE_KEY), "{connection}: {told}");
    }
}

/// Every solve opens a record file for itself: at once they would write into each other's rows.
/// One after another they give the rows of runs on their own.
#[test]
fn solves_at_once_do_not_share_a_record() {
    let scratch = Scratch::new("shared-record");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let rows = |path: &Path| {
        let text = std::fs::read_to_string(path).unwrap();
        let mut rows: Vec<String> = text.lines().map(str::to_owned).collect();
        rows.sort();
        rows
    };
    let alone = scratch.path("alone.csv");
    let result = scratch.path("alone.hdf");
    assert!(solve(&plan, &result, &[], &[(VOLUME_BALANCE, text(&alone))]).written());
    let alone = rows(&alone);
    assert_eq!(alone.len(), 1 + STEPS);
    // The header once, and every row of either run.
    let header = alone.iter().position(|row| row.starts_with("area,"));
    let mut of_both = [&alone[..], &alone[..]].concat();
    of_both.remove(header.unwrap());
    of_both.sort();

    let out = scratch.path("out");
    let record = scratch.path("record.csv");
    let two = format!("{0},{0}", text(&plan));
    let batch = ["solve-ensemble", "--bundles", &two, "--out-dir", text(&out)];
    let threads = ["--threads", "1", "--solver", "faer", "--ensemble-mode"];
    let batch = [batch, threads].concat();
    let graph = scratch.path("graph.toml");
    let node = |name| format!("[nodes.{name}]\nplan = {:?}\n", text(&plan));
    std::fs::write(&graph, node("a") + &node("b")).unwrap();
    let graph = [
        "solve-dag",
        "--graph",
        text(&graph),
        "--out-dir",
        text(&out),
    ];
    let graph = [&graph[..], &["--solver", "faer", "--dag-mode"]].concat();
    for (name, key) in [
        (VOLUME_BALANCE, "output.volume_balance"),
        (STEP_STATS, "output.step_stats"),
    ] {
        for (command, at_once) in [(&batch, "concurrent"), (&graph, "wave"), (&graph, "stream")] {
            let command = [&command[..], &[at_once]].concat();
            let ended = run(&command, &[(name, text(&record))]);
            let kept = record.exists().then(|| {
                let mut left = of_both.clone();
                rows(&record).iter().for_each(|row| {
                    if let Some(at) = left.iter().position(|other| other == row) {
                        left.remove(at);
                    }
                });
                of_both.len() - left.len()
            });
            let of = of_both.len();
            assert_eq!(
                ended.code,
                Some(3),
                "{at_once}: {kept:?} of {of} rows whole"
            );
            assert_eq!(ended.refusal(), key);
            assert!(
                !record.exists() && !out.exists(),
                "{at_once}: {:?}",
                files(&out)
            );
        }
    }
    // The line of `1` needs no file.
    let at_once = [&batch[..], &["concurrent"]].concat();
    let ended = run(&at_once, &[(VOLUME_BALANCE, "1")]);
    assert!(ended.written(), "{}", ended.stderr);
    assert_eq!(ended.stderr.matches("[volume-balance]").count(), 2);
    std::fs::remove_dir_all(&out).unwrap();

    let in_turn = [&batch[..], &["sequential"]].concat();
    let ended = run(&in_turn, &[(VOLUME_BALANCE, text(&record))]);
    assert!(ended.written(), "{}", ended.stderr);
    assert_eq!(rows(&record), of_both);
}

fn check_substep_balance(engine: &serde_json::Value, output: &Path) {
    let stats = &engine["dw_local_substep"];
    let hazards = &stats["cut_hazard_counts"];
    let kept = stats["cut_hazard_accepted_parts"].as_u64().unwrap();
    assert!(kept <= stats["cut_hazard_accepted_clusters"].as_u64().unwrap());
    if stats["cut_action"] == "drop" || stats["cut_guard"] == "off" {
        assert_eq!(kept, 0);
        assert_eq!(stats["cut_hazard_accepted_clusters"], 0);
    }
    for key in [
        "cell_wet_dry",
        "face_open_close",
        "opposing_start_head",
        "opposing_end_head",
    ] {
        assert!(hazards[key].is_u64(), "{key}");
    }
    assert!(
        stats["part_widened_recovered"].as_u64().unwrap()
            <= stats["part_widened_retries"].as_u64().unwrap()
    );
    let reasons = &stats["dropped_clusters_by_reason"];
    let dropped: u64 = [
        "budget",
        "unsafe_border",
        "failed_solve",
        "front_at_cut",
        "closure",
    ]
    .iter()
    .map(|&key| reasons[key].as_u64().unwrap())
    .sum();
    assert_eq!(stats["dropped_clusters"], dropped);
    assert_eq!(engine["dropped_clusters"], dropped);
    assert_eq!(
        stats["mass_closure_ft3"],
        engine["substep_mass_closure_ft3"]
    );
    for kind in ["outer", "inner"] {
        let count = |suffix| stats[format!("coarse_{kind}_{suffix}")].as_u64().unwrap();
        assert_eq!(
            count("iterations"),
            count("on_unrefined") + count("on_refined")
        );
    }
    assert!(stats["coarse_steps"].as_u64().unwrap() > 0);
    for key in [
        "fine_substep_solves",
        "fine_substep_solves_discarded",
        "max_local_residual_ft",
        "unrefined_coarse_balance_error_ft3",
        "unrefined_coarse_balance_abs_ft3",
    ] {
        assert!(stats[key].is_number(), "{key}");
    }
    let attrs = H5::open(output)
        .unwrap()
        .attrs("Results/Unsteady/Summary/Volume Accounting/Volume Accounting 2D/Mesh")
        .unwrap();
    let error = stats["run_volume_error_ft3"].as_f64().unwrap() / 43560.0;
    // The receipt keeps f64 cubic feet. HDF stores f32 acre-feet.
    assert_eq!(error as f32, attrs["Error"].as_f64().unwrap() as f32);
    assert_eq!(
        stats["run_volume_error_acft"].as_f64().unwrap() as f32,
        error as f32
    );
    assert_eq!(
        stats["run_volume_error_percent"].as_f64().unwrap() as f32,
        attrs["Error Percent"].as_f64().unwrap() as f32
    );
}

#[test]
fn dw_local_substep_is_explicit_reported_and_fail_closed() {
    let scratch = Scratch::new("dw-local");
    let key = "solver.dw_local_substep";
    let grant = ["--allow-unqualified-feature", key];
    let file = plan(&wave(500.0));
    let input = write_plan(&scratch.path("plan"), &file);
    let describe = run(&["describe"], &[]).report;
    assert_eq!(describe["dw_local_substep"]["key"], key);
    assert_eq!(describe["dw_local_substep"]["default"], false);
    let caps = run(&["capabilities", text(&input), grant[0], key], &[]);
    assert_eq!(
        caps.report["unqualified_features_used"],
        json!([key]),
        "{}",
        caps.stderr
    );
    assert!(
        caps.report["known_differences"][key]
            .as_str()
            .unwrap()
            .contains("NOT HEC-RAS parity")
    );
    let plain = scratch.path("plain.hdf");
    let quiet = scratch.path("quiet.hdf");
    let refined = scratch.path("refined.hdf");
    let env = [("FAST_UNSTEADY_DW_LOCAL_TOL_FT", "1000000")];
    let fraction = "FAST_UNSTEADY_DW_LOCAL_MAX_FRACTION";
    let estimator = "FAST_UNSTEADY_DW_LOCAL_ESTIMATOR";
    let full_closure = "FAST_UNSTEADY_DW_LOCAL_FULL_CLOSURE";
    let convergence = "FAST_UNSTEADY_DW_LOCAL_CONVERGENCE";
    let cut_guard = "FAST_UNSTEADY_DW_LOCAL_CUT_GUARD";
    let cut_action = "FAST_UNSTEADY_DW_LOCAL_CUT_ACTION";
    let described = &describe["dw_local_substep"];
    for name in [cut_guard, cut_action] {
        assert!(
            described["settings"]
                .as_array()
                .unwrap()
                .contains(&json!(name))
        );
    }
    assert_eq!(
        described["cut_guard"],
        json!({"default":"full","values":["full","wet_dry","off"]})
    );
    assert_eq!(
        described["cut_action"],
        json!({"default":"drop","values":["drop","keep"]})
    );
    let malformed = [
        ("FAST_UNSTEADY_DW_LOCAL_M", "bad"),
        ("FAST_UNSTEADY_DW_LOCAL_TOL_FT", "bad"),
        ("FAST_UNSTEADY_DW_LOCAL_RINGS", "bad"),
        (fraction, "NaN"),
        (estimator, "unknown"),
        (full_closure, "2"),
        (convergence, "bad"),
        (cut_guard, "no"),
        (cut_action, "ignore"),
    ];
    let off_caps = run(&["capabilities", text(&input)], &malformed);
    assert_eq!(off_caps.code, Some(0), "{}", off_caps.stderr);
    let off = solve(&input, &plain, &[], &malformed);
    assert_eq!(off.code, Some(0), "{}", off.stderr);
    assert!(off.report["engine_report"]["substep_steps"].is_null());
    let on = solve(&input, &quiet, &grant, &env);
    assert!(on.written(), "{}", on.stderr);
    let settings = &on.report["engine_report"]["dw_local_substep"];
    assert_eq!(settings["max_fraction"], 0.05);
    assert_eq!(settings["estimator"], "stage");
    assert_eq!(settings["full_closure"], true);
    assert_eq!(settings["convergence"], "roundoff");
    assert_eq!(settings["cut_guard"], "full");
    assert_eq!(settings["cut_action"], "drop");
    for (guard, action) in [("full", "drop"), ("wet_dry", "keep"), ("off", "keep")] {
        let path = scratch.path(&format!("diagnostic-{guard}.hdf"));
        let result = solve(
            &input,
            &path,
            &grant,
            &[(cut_guard, guard), (cut_action, action), (fraction, "1")],
        );
        assert!(result.written(), "{}", result.stderr);
        let report = &result.report["engine_report"];
        assert_eq!(report["dw_local_substep"]["cut_guard"], guard);
        assert_eq!(report["dw_local_substep"]["cut_action"], action);
        check_substep_balance(report, &path);
    }
    assert_eq!(on.report["engine_report"]["substep_steps"], 0);
    assert_eq!(on.report["engine_report"]["substep_seconds"], 0.0);
    assert_eq!(final_stages(&plain), final_stages(&quiet));
    let dropped = scratch.path("dropped.hdf");
    // A one-cell budget cannot fit a buffered cluster. Keep every
    // converged coarse step, even though the hydrograph has error marks.
    let limited = solve(&input, &dropped, &grant, &[(fraction, "0.00001")]);
    assert!(limited.written(), "{}", limited.stderr);
    let stats = &limited.report["engine_report"];
    check_substep_balance(stats, &dropped);
    assert!(stats["dropped_clusters"].as_u64().unwrap() > 0);
    assert_eq!(stats["substep_steps"], 0);
    assert_eq!(stats["full_mesh_fallbacks"], 0);
    assert_eq!(final_stages(&plain), final_stages(&dropped));
    let result = solve(
        &input,
        &refined,
        &grant,
        &[
            ("FAST_UNSTEADY_DW_LOCAL_M", "4"),
            (fraction, "1"),
            (estimator, "hydraulic"),
            (full_closure, "0"),
            (convergence, "roundoff"),
        ],
    );
    assert!(result.written(), "{} {}", result.stderr, result.report);
    assert_eq!(result.report["unqualified_features_used"], json!([key]));
    assert_eq!(
        result.report["known_differences"][key],
        caps.report["known_differences"][key]
    );
    let engine = &result.report["engine_report"];
    assert_eq!(engine["accuracy_tier"], "unqualified");
    let detail = &engine["dw_local_substep"];
    assert_eq!(detail["full_closure"], false);
    check_substep_balance(engine, &refined);
    let phases = [
        "substep_forcing_seconds",
        "substep_assembly_seconds",
        "substep_solve_seconds",
        "substep_closure_copy_seconds",
    ]
    .map(|field| detail[field].as_f64().unwrap());
    assert!(phases.iter().all(|&v| v >= 0.0));
    assert_eq!(detail["substep_seconds"], engine["substep_seconds"]);
    assert!(phases.iter().sum::<f64>() <= detail["substep_seconds"].as_f64().unwrap());
    assert_eq!(engine["dw_local_substep"]["M"], 4);
    assert_eq!(engine["dw_local_substep"]["m"], 4);
    assert_eq!(engine["dw_local_substep"]["rings"], 2);
    assert_eq!(engine["dw_local_substep"]["estimator"], "hydraulic");
    assert_eq!(engine["dw_local_substep"]["max_fraction"], 1.0);
    assert!(engine["substep_steps"].as_u64().unwrap() > 0);
    for field in [
        "substep_full_fallbacks",
        "substep_marked_cell_fraction_mean",
        "substep_marked_cell_fraction_max",
        "substep_mass_closure_ft3",
        "dropped_clusters",
        "fraction_mean",
        "fraction_max",
    ] {
        assert!(engine[field].is_number(), "{field}");
    }
    let mut adaptive = plan(&wave(500.0));
    courant(&mut adaptive);
    let adaptive = write_plan(&scratch.path("adaptive"), &adaptive);
    let result = solve(
        &adaptive,
        &scratch.path("adaptive.hdf"),
        &grant,
        &[
            (fraction, "1"),
            (full_closure, "1"),
            (convergence, "volume"),
        ],
    );
    assert!(result.written(), "{} {}", result.stderr, result.report);
    let engine = &result.report["engine_report"];
    assert_eq!(engine["dw_local_substep"]["tol_ft"], 0.003);
    assert_eq!(engine["dw_local_substep"]["convergence"], "volume");
    assert_eq!(engine["dw_local_substep"]["full_closure"], true);
    check_substep_balance(engine, &scratch.path("adaptive.hdf"));
    assert!(engine["substep_steps"].as_u64().unwrap() > 0);
    assert!(engine["substep_seconds"].as_f64().unwrap() > 0.0);
    assert!(engine["widened_steps"].is_u64());
    assert!(engine["full_mesh_fallbacks"].is_u64());
    assert_eq!(
        engine["full_mesh_fallbacks"],
        engine["substep_full_fallbacks"]
    );
    let mean = engine["marked_cell_fraction_mean"].as_f64().unwrap();
    let max = engine["marked_cell_fraction_max"].as_f64().unwrap();
    assert!(mean > 0.0 && mean <= max && max <= 1.0);
    let out = scratch.path("refused.hdf");
    for setting in [
        ("FAST_UNSTEADY_DW_LOCAL_M", "bad"),
        ("FAST_UNSTEADY_DW_LOCAL_TOL_FT", "bad"),
        ("FAST_UNSTEADY_DW_LOCAL_RINGS", "1"),
        (fraction, "0"),
        (fraction, "1.1"),
        (fraction, "NaN"),
        (estimator, "unknown"),
        (full_closure, "2"),
        (convergence, "bad"),
        (cut_guard, "no"),
        (cut_action, "ignore"),
    ] {
        let caps = run(&["capabilities", text(&input), grant[0], key], &[setting]);
        let bad = solve(&input, &out, &grant, &[setting]);
        for result in [caps, bad] {
            assert_eq!(result.code, Some(2), "{setting:?} {}", result.stderr);
            assert!(result.stderr.contains(setting.0), "{}", result.stderr);
        }
        assert!(!out.exists());
    }
    let mut internal = file;
    channel::internal_line(&mut internal);
    let input = write_plan(&scratch.path("internal"), &internal);
    let refused = solve(
        &input,
        &out,
        &[grant[0], key, grant[0], "bc.2d_internal_line"],
        &[],
    );
    assert_eq!(refused.code, Some(3), "{}", refused.stderr);
    assert!(refused.report.to_string().contains(key));
    assert!(!out.exists());
}
