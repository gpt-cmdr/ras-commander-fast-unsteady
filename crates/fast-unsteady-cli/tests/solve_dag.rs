//! `solve-dag` on synthetic linked plans, against the same chain run through files.
//!
//! Every plan is the small channel of `common/channel.rs`: an inflow line `In`, a normal-depth
//! outlet `Out` and a reference line `Mid`. The baseline solves the upstream plan, reads the outlet
//! flow from its result file, builds the downstream plan with that flow as its table, and solves
//! it: the hand-off HEC-RAS makes through a DSS file. Its `Results` and those of `solve-dag` must
//! be identical, dataset by dataset and attribute by attribute.

#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{ROWS, SWE_KEY, Scratch, courant, plan, swe, text, wave, write_plan};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::attr_str;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Output;

const HYDROGRAPHS: &str = "Results/Unsteady/Output/Output Blocks/DSS Hydrograph Output/Unsteady Time Series/2D Flow Areas/Mesh";

fn command(args: &[&str]) -> Output {
    common::cli().args(args).output().unwrap()
}

fn solve(plan: &Path, out: &Path) {
    solve_with(plan, out, &[]);
}

fn solve_with(plan: &Path, out: &Path, more: &[&str]) {
    let args = ["solve", text(plan), "--out", text(out), "--solver", "faer"];
    let done = command(&[&args, more].concat());
    let code = done.status.code();
    assert!(
        matches!(code, Some(0 | 4)),
        "{code:?}\n{}\n{}",
        String::from_utf8_lossy(&done.stdout),
        String::from_utf8_lossy(&done.stderr)
    );
}

/// Runs a graph and returns its exit code and the last JSON document it printed.
fn dag(graph: &Path, out: &Path, more: &[&str]) -> (Option<i32>, Value) {
    let mut args = vec!["solve-dag", "--graph", text(graph), "--out-dir", text(out)];
    args.extend(["--solver", "faer"]);
    args.extend(more);
    let done = command(&args);
    let stdout = String::from_utf8(done.stdout).unwrap();
    let report = serde_json::Deserializer::from_str(&stdout)
        .into_iter::<Value>()
        .last();
    let Some(Ok(report)) = report else {
        panic!("{stdout}\n{}", String::from_utf8_lossy(&done.stderr));
    };
    (done.status.code(), report)
}

/// The flow of a line in the hydrograph block of a result file.
fn flow(result: &Path, dataset: &str, columns: usize, column: usize) -> Vec<f32> {
    let h5 = H5::open(result).unwrap();
    let (shape, values) = h5.f32_array(&format!("{HYDROGRAPHS}/{dataset}")).unwrap();
    assert_eq!(shape, [ROWS as u64, columns as u64]);
    values.into_iter().skip(column).step_by(columns).collect()
}

fn outlet(result: &Path) -> Vec<f32> {
    flow(result, "Boundary Conditions/Out", 2, 1)
}

/// The two results hold the same results, bit for bit, and document the same inflow.
fn assert_same(a: &Path, b: &Path) {
    let (x, y) = (H5::open(a).unwrap(), H5::open(b).unwrap());
    for group in ["Results", "Event Conditions"] {
        let difference = x.difference(&y, group).unwrap();
        assert_eq!(difference, None, "{} {}", a.display(), b.display());
    }
}

/// The result of the plan with `inflow` as its table, solved on its own.
fn from_file(scratch: &Scratch, name: &str, inflow: &[f32]) -> PathBuf {
    let plan = write_plan(&scratch.path(&format!("file-{name}")), &plan(inflow));
    let out = scratch.path(&format!("file-{name}.hdf"));
    solve(&plan, &out);
    out
}

fn graph(scratch: &Scratch, name: &str, text: &str) -> PathBuf {
    let path = scratch.path(name);
    std::fs::write(&path, text).unwrap();
    path
}

fn node(name: &str) -> String {
    format!("[nodes.{name}]\nplan = \"{name}/Channel.p01.tmp.hdf\"\n")
}

fn edge(from: &str, to: &str, more: &str) -> String {
    format!(
        "[[edges]]\nfrom = \"{from}\"\nline = \"Out\"\nto = \"{to}\"\nto_line = \"In\"\n{more}\n"
    )
}

const MODES: [&str; 3] = ["wave", "stream", "sequential"];

/// Two and three plans in a row. The plans' own tables downstream are never read.
#[test]
fn a_chain_gives_the_results_of_a_chain_through_files() {
    let scratch = Scratch::new("chain");
    let own = wave(1.0);
    write_plan(&scratch.path("a"), &plan(&wave(900.0)));
    write_plan(&scratch.path("b"), &plan(&own));
    write_plan(&scratch.path("c"), &plan(&own));
    let first = from_file(&scratch, "a", &wave(900.0));
    let second = from_file(&scratch, "b", &outlet(&first));
    let third = from_file(&scratch, "c", &outlet(&second));
    let peak = |q: &[f32]| q.iter().copied().fold(0.0, f32::max);
    assert!(peak(&outlet(&third)) > 300.0, "the wave runs through");

    let nodes = [node("a"), node("b"), node("c")].concat();
    let two = [&nodes, &*edge("a", "b", "")].concat();
    let three = [two.clone(), edge("b", "c", "")].concat();
    let two = graph(&scratch, "two.toml", &two);
    let three = graph(&scratch, "three.toml", &three);
    for mode in MODES {
        let out = scratch.path(&format!("three-{mode}"));
        let (code, report) = dag(&three, &out, &["--dag-mode", mode]);
        let report = &report["solve_dag"];
        assert_eq!(code, Some(0), "{report:#}");
        assert_eq!(report["order"], serde_json::json!(["a", "b", "c"]));
        for hand_off in report["hand_offs"].as_array().unwrap() {
            assert_eq!(hand_off["checked"], true);
            assert_eq!(hand_off["rows_handed_on"], ROWS);
        }
        assert_same(&out.join("a/storm-0.hdf"), &first);
        assert_same(&out.join("b/storm-0.hdf"), &second);
        assert_same(&out.join("c/storm-0.hdf"), &third);
    }
    // One job is enough for either mode, and an unlinked node keeps its own table.
    let out = scratch.path("two-stream");
    let more = ["--dag-mode", "stream", "--jobs", "1"];
    assert_eq!(dag(&two, &out, &more).0, Some(0));
    assert_same(&out.join("b/storm-0.hdf"), &second);
    let unlinked = from_file(&scratch, "own", &own);
    assert_same(&out.join("c/storm-0.hdf"), &unlinked);
    assert_ne!(outlet(&unlinked), outlet(&second));
}

/// Diffusion wave and SWE-ELM, on a fixed and on a Courant step, hand on the same rows while they
/// run as after they are done.
#[test]
fn every_time_loop_hands_on_its_flows() {
    let scratch = Scratch::new("loops");
    let allow = ["--allow-unqualified-feature", SWE_KEY];
    for (equation, by_courant) in [("dw", true), ("swe", false), ("swe", true)] {
        let name = format!("{equation}-{by_courant}");
        let variant = |flow: &[f32]| {
            let mut file = plan(flow);
            if equation == "swe" {
                swe(&mut file);
            }
            if by_courant {
                courant(&mut file);
            }
            file
        };
        let alone = |label: &str, flow: &[f32]| {
            let plan = write_plan(&scratch.path(&format!("{name}-{label}")), &variant(flow));
            let out = scratch.path(&format!("{name}-{label}.hdf"));
            solve_with(&plan, &out, &allow);
            out
        };
        let first = alone("a", &wave(300.0));
        let second = alone("file", &outlet(&first));
        write_plan(&scratch.path(&format!("{name}-b")), &variant(&wave(1.0)));
        let (a, b) = (format!("{name}-a"), format!("{name}-b"));
        let text = [node(&a), node(&b), edge(&a, &b, "")].concat();
        let file = graph(&scratch, &format!("{name}.toml"), &text);
        for mode in ["wave", "stream"] {
            let out = scratch.path(&format!("{name}-{mode}"));
            let more = [["--dag-mode", mode], allow].concat();
            let (code, report) = dag(&file, &out, &more);
            assert_eq!(code, Some(0), "{name}: {report:#}");
            let hand_off = &report["solve_dag"]["hand_offs"][0];
            let at = |key: &str| hand_off[key].as_f64().unwrap();
            assert!(at("first_row_seconds") < at("complete_seconds"));
            assert_same(&out.join(format!("{a}/storm-0.hdf")), &first);
            assert_same(&out.join(format!("{b}/storm-0.hdf")), &second);
        }
    }
}

/// Two plans feed one line: their flows are added in float64 and stored in float32, one scaled
/// and shifted by two rows.
#[test]
fn a_fan_in_adds_the_upstream_flows() {
    let scratch = Scratch::new("fan-in");
    for (name, peak) in [("a", 900.0), ("b", 500.0), ("c", 1.0)] {
        write_plan(&scratch.path(name), &plan(&wave(peak)));
    }
    let qa = outlet(&from_file(&scratch, "a", &wave(900.0)));
    let qb = outlet(&from_file(&scratch, "b", &wave(500.0)));
    let sum: Vec<f32> = (0..ROWS)
        .map(|k| (f64::from(qa[k]) + 0.5 * f64::from(qb[k.saturating_sub(2)])) as f32)
        .collect();
    let expected = from_file(&scratch, "c", &sum);
    let text = [
        node("a"),
        node("b"),
        node("c"),
        edge("a", "c", "aggregate = \"sum\""),
        edge(
            "b",
            "c",
            "aggregate = \"sum\"\nscale = 0.5\ntime_shift_seconds = 600",
        ),
    ]
    .concat();
    let tree = graph(&scratch, "tree.toml", &text);
    for mode in MODES {
        let out = scratch.path(mode);
        let (code, report) = dag(&tree, &out, &["--dag-mode", mode]);
        assert_eq!(code, Some(0), "{report:#}");
        assert_same(&out.join("c/storm-0.hdf"), &expected);
    }
    // The float64 mode routes nearly the same flow; its file documents it in float32.
    let native = text.replace("aggregate", "transfer = \"f64_native\"\naggregate");
    let native = graph(&scratch, "native.toml", &native);
    let out = scratch.path("native");
    assert_eq!(dag(&native, &out, &[]).0, Some(0));
    let (got, want) = (outlet(&out.join("c/storm-0.hdf")), outlet(&expected));
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-3 * w.abs().max(1.0), "{g} {w}");
    }
    // Without the word "sum" the second edge is refused.
    let unmarked = text.replace("aggregate = \"sum\"", "");
    let unmarked = graph(&scratch, "unmarked.toml", &unmarked);
    let (code, report) = dag(&unmarked, &scratch.path("unmarked"), &[]);
    assert_eq!(code, Some(3));
    assert_eq!(report["refusals"][0]["key"], "dag.duplicate_target");
}

/// Two and four storms, each with its own hydrograph, go through the whole chain at once.
#[test]
fn storms_keep_their_own_flows_through_the_graph() {
    let scratch = Scratch::new("storms");
    let peaks = [300.0, 600.0, 900.0, 1200.0];
    write_plan(&scratch.path("b"), &plan(&wave(1.0)));
    let mut expected = Vec::new();
    for (k, &peak) in peaks.iter().enumerate() {
        write_plan(&scratch.path(&format!("a{k}")), &plan(&wave(peak)));
        let up = from_file(&scratch, &format!("up{k}"), &wave(peak));
        expected.push(from_file(&scratch, &format!("down{k}"), &outlet(&up)));
    }
    for storms in [2, 4] {
        let mut nodes = serde_json::json!({
            "a": {"plans": {}},
            "b": {"plan": "b/Channel.p01.tmp.hdf"},
        });
        let mut listed = Vec::new();
        for k in 0..storms {
            nodes["a"]["plans"][format!("s{k}")] = format!("a{k}/Channel.p01.tmp.hdf").into();
            listed.push(serde_json::json!({"name": format!("s{k}")}));
        }
        let json = serde_json::json!({
            "storms": listed,
            "nodes": nodes,
            "edges": [{"from": "a", "line": "Out", "to": "b", "to_line": "In"}],
        });
        let file = graph(&scratch, &format!("s{storms}.json"), &json.to_string());
        for mode in ["wave", "stream"] {
            let out = scratch.path(&format!("{mode}{storms}"));
            let (code, report) = dag(&file, &out, &["--dag-mode", mode]);
            assert_eq!(code, Some(0), "{report:#}");
            assert_eq!(report["solve_dag"]["solves"], 2 * storms);
            for (k, expected) in expected.iter().take(storms).enumerate() {
                assert_same(&out.join(format!("b/s{k}.hdf")), expected);
            }
        }
    }
}

/// The flow of a reference line inside the upstream area feeds the downstream plan.
#[test]
fn a_reference_line_can_feed_a_plan() {
    let scratch = Scratch::new("reference");
    write_plan(&scratch.path("a"), &plan(&wave(900.0)));
    write_plan(&scratch.path("b"), &plan(&wave(1.0)));
    let edge = edge("a", "b", "from_kind = \"reference\"").replace("\"Out\"", "\"Mid\"");
    let file = graph(&scratch, "g.toml", &[node("a"), node("b"), edge].concat());
    for mode in ["wave", "stream"] {
        let out = scratch.path(mode);
        let (code, report) = dag(&file, &out, &["--dag-mode", mode]);
        assert_eq!(code, Some(0), "{report:#}");
        let mid = flow(&out.join("a/storm-0.hdf"), "Reference Lines/Flow", 1, 0);
        assert!(mid.iter().copied().fold(0.0, f32::max) > 300.0, "{mid:?}");
        let expected = from_file(&scratch, mode, &mid);
        assert_same(&out.join("b/storm-0.hdf"), &expected);
    }
    let vram = ["--solver", "gpu-amg-vram", "--check"];
    let (code, report) = dag(&file, &scratch.path("vram"), &vram);
    assert_eq!(code, Some(0), "{report:#}");
    assert_eq!(report["hand_offs"][0]["rows"], ROWS);
}

/// Two models that feed each other are refused before anything runs.
#[test]
fn a_cycle_is_refused_and_nothing_is_written() {
    let scratch = Scratch::new("cycle");
    // The plans do not exist: the graph is refused before they are opened.
    let text = [
        node("east"),
        node("west"),
        edge("east", "west", ""),
        edge("west", "east", ""),
    ]
    .concat();
    let file = graph(&scratch, "loop.toml", &text);
    let out = scratch.path("out");
    let (code, report) = dag(&file, &out, &[]);
    assert_eq!(code, Some(3));
    assert_eq!(report["verdict"], "refused");
    assert_eq!(report["output_written"], false);
    let refusal = &report["refusals"][0];
    assert_eq!(refusal["key"], "dag.cycle_unsupported");
    assert_eq!(refusal["edges"].as_array().unwrap().len(), 2);
    let detail = refusal["detail"].as_str().unwrap();
    assert!(detail.contains("east (Out) -> west (In)"), "{detail}");
    assert!(detail.contains("west (Out) -> east (In)"), "{detail}");
    assert!(!out.exists());
}

/// Lines and windows are checked before any solve, and `--check` solves nothing.
#[test]
fn a_graph_is_checked_against_its_plans() {
    let scratch = Scratch::new("check");
    write_plan(&scratch.path("a"), &plan(&wave(900.0)));
    write_plan(&scratch.path("b"), &plan(&wave(1.0)));
    let mut long = plan(&wave(1.0));
    let info = &mut long.group_attrs[0].1;
    info.retain(|a| a.name != "Simulation End Time");
    info.push(attr_str("Simulation End Time", "01Jan2020 03:00:00"));
    write_plan(&scratch.path("late"), &long);
    let nodes = [node("a"), node("b"), node("late")].concat();
    let out = scratch.path("out");
    let refused = |name: &str, edge: String| {
        let file = graph(&scratch, name, &[&nodes, &*edge].concat());
        let (code, report) = dag(&file, &out, &[]);
        assert_eq!(code, Some(3), "{report:#}");
        assert!(!out.exists());
        report["refusals"][0].clone()
    };
    let missing = refused(
        "1.toml",
        edge("a", "b", "").replace("\"Out\"", "\"Outlet\""),
    );
    assert_eq!(missing["key"], "dag.unknown_outflow_line");
    assert!(missing["detail"].as_str().unwrap().contains("Out"));
    let not_a_flow = refused("2.toml", edge("a", "b", "").replace("\"In\"", "\"Out\""));
    assert_eq!(not_a_flow["key"], "dag.unknown_inflow_line");
    let window = refused("3.toml", edge("a", "late", ""));
    assert_eq!(window["key"], "dag.window_not_covered");

    let good = graph(
        &scratch,
        "good.toml",
        &[&nodes, &*edge("a", "b", "")].concat(),
    );
    let (code, report) = dag(&good, &out, &["--check"]);
    assert_eq!((code, &report["verdict"]), (Some(0), &"accepted".into()));
    assert_eq!(report["hand_offs"][0]["rows"], ROWS);
    assert!(!out.exists());
}

/// A plan the solver refuses takes the plans downstream of it with it; the others are solved.
#[test]
fn a_failed_node_stops_its_branch_only() {
    let scratch = Scratch::new("failure");
    let mut refused = plan(&wave(900.0));
    for (path, attrs) in &mut refused.group_attrs {
        if path.ends_with("Initial Conditions") {
            *attrs = vec![attr_str("Startup Mode", "Restart File")];
        }
    }
    write_plan(&scratch.path("a"), &refused);
    write_plan(&scratch.path("b"), &plan(&wave(1.0)));
    write_plan(&scratch.path("c"), &plan(&wave(1.0)));
    let text = [node("a"), node("b"), node("c"), edge("a", "b", "")].concat();
    let file = graph(&scratch, "g.toml", &text);
    for mode in ["wave", "stream"] {
        let out = scratch.path(mode);
        let (code, report) = dag(&file, &out, &["--dag-mode", mode]);
        assert_eq!(code, Some(1), "{report:#}");
        let status: Vec<&str> = report["solve_dag"]["per_solve"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["status"].as_str().unwrap())
            .collect();
        // In flow order: the two sources, then b.
        assert_eq!(status, ["failed", "solved", "skipped"], "{report:#}");
        assert!(!out.join("b/storm-0.hdf").exists());
        assert!(out.join("c/storm-0.hdf").exists());
    }
}

/// Solves on lanes with threads of their own hand on and store the flows of solves without them.
#[test]
fn packed_lanes_change_no_result() {
    let scratch = Scratch::new("lanes");
    let up = write_plan(&scratch.path("up"), &plan(&wave(40.0)));
    let down = write_plan(&scratch.path("down"), &plan(&wave(1.0)));
    let graph = scratch.path("chain.toml");
    std::fs::write(
        &graph,
        format!(
            "[nodes.up]\nplan = {:?}\n[nodes.down]\nplan = {:?}\n\
             [[edges]]\nfrom = \"up\"\nline = \"Out\"\nto = \"down\"\nto_line = \"In\"\n",
            text(&up),
            text(&down)
        ),
    )
    .unwrap();
    let plain = scratch.path("plain");
    let (code, _) = dag(&graph, &plain, &["--dag-mode", "sequential"]);
    assert!(matches!(code, Some(0 | 4)), "{code:?}");
    for mode in ["wave", "stream"] {
        let packed = scratch.path(mode);
        let flags = ["--dag-mode", mode, "--cpu-pin", "auto"];
        let lanes = ["--cpu-workers", "2", "--cpu-threads-per-worker", "1"];
        let (code, report) = dag(&graph, &packed, &[flags, lanes].concat());
        assert!(matches!(code, Some(0 | 4)), "{mode}: {code:?}\n{report}");
        let report = &report["solve_dag"];
        assert_eq!(report["jobs"], 2, "{mode}");
        assert_eq!(report["cpu_packing"]["threads_per_worker"], 1, "{mode}");
        for node in ["up", "down"] {
            let result = Path::new(node).join("storm-0.hdf");
            assert_same(&plain.join(&result), &packed.join(&result));
        }
    }
    // The lanes decide how many solves run at once.
    let refused = |more: &[&str]| {
        let out = scratch.path("refused");
        let args = [
            "solve-dag",
            "--graph",
            text(&graph),
            "--out-dir",
            text(&out),
        ];
        let done = command(&[&args, more].concat());
        assert_eq!(done.status.code(), Some(2), "{more:?}");
        String::from_utf8(done.stderr).unwrap()
    };
    assert!(refused(&["--cpu-workers", "2", "--jobs", "2"]).contains("drop --jobs"));
    assert!(refused(&["--cpu-pin", "none"]).contains("needs --cpu-workers"));
}
