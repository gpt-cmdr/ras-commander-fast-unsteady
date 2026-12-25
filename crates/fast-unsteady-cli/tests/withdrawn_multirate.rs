//! The multirate mode was withdrawn. Every way to ask for it ends with exit 3 and one short message,
//! before anything is read or written: no plan named here exists.

mod common;

use serde_json::Value;
use std::path::PathBuf;
use std::process::Output;

const KEY: &str = "solver.multirate_screening";
const SWITCHES: [&str; 2] = [
    "FAST_UNSTEADY_SCREENING_MULTIRATE",
    "FAST_UNSTEADY_2D_FLUXREG_IMR",
];
const PLAN: &str = "no-such-plan.p01.tmp.hdf";

/// Every old form on its own: arguments, or a variable set to `1`.
const FORMS: [(&[&str], Option<&str>); 5] = [
    (&["--allow-unqualified-feature", KEY], None),
    (&["--screening-ratio", "4"], None),
    (&["--screening-macro-dt", "120"], None),
    (&[], Some(SWITCHES[0])),
    (&[], Some(SWITCHES[1])),
];

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("fu-withdrawn-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().expect("UTF-8 path").to_owned()
    }

    /// The names of the files and folders in it.
    fn names(&self) -> Vec<String> {
        std::fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(args: &[&str], variable: Option<(&str, &str)>) -> Output {
    let mut cli = common::cli();
    for switch in SWITCHES {
        cli.env_remove(switch);
    }
    if let Some((name, value)) = variable {
        cli.env(name, value);
    }
    cli.args(args).output().expect("start fast-unsteady")
}

/// Checks the exit code and the message, which is one line and names `asked`.
fn assert_refused(done: &Output, asked: &str) {
    let stderr = String::from_utf8_lossy(&done.stderr);
    assert_eq!(done.status.code(), Some(3), "{asked}: {stderr}");
    assert_eq!(stderr.lines().count(), 1, "{asked}: {stderr}");
    for part in [
        KEY,
        "was withdrawn because it could return wrong results without a message",
        "nothing was run or written",
        asked,
        "run the plan unchanged",
        "the default solver keeps the plan's own time step",
        "experimental/multirate-not-for-project-use",
    ] {
        assert!(stderr.contains(part), "{asked}: no {part:?} in {stderr}");
    }
}

fn json(done: &Output) -> Value {
    serde_json::from_slice(&done.stdout).expect("a JSON report on stdout")
}

#[test]
fn every_old_form_is_refused_and_no_output_is_touched() {
    for (index, (more, switch)) in FORMS.into_iter().enumerate() {
        let scratch = Scratch::new(&format!("solve-{index}"));
        let out = scratch.path("out.hdf");
        let args = [&["solve", PLAN, "--out", &out][..], more].concat();
        let asked = more.first().copied().or(switch).unwrap();
        let refuse = || {
            let done = run(&args, switch.map(|name| (name, "1")));
            assert_refused(&done, asked);
            let report = json(&done);
            assert_eq!(report["verdict"], "refused", "{asked}");
            assert_eq!(report["output_written"], false, "{asked}");
            assert_eq!(report["refusals"][0]["key"], KEY, "{asked}");
        };
        refuse();
        assert!(scratch.names().is_empty(), "{asked}: {:?}", scratch.names());

        std::fs::write(&out, b"an earlier result").unwrap();
        refuse();
        assert_eq!(std::fs::read(&out).unwrap(), b"an earlier result");
        assert_eq!(scratch.names(), ["out.hdf"], "{asked}");
    }
}

#[test]
fn all_forms_are_named_in_one_message() {
    let done = run(
        &[
            "solve",
            PLAN,
            "--screening-ratio",
            "8",
            "--allow-unqualified-feature",
            KEY,
            "--out",
            "unused.hdf",
        ],
        Some((SWITCHES[0], "1")),
    );
    assert_refused(
        &done,
        "Remove --allow-unqualified-feature solver.multirate_screening, --screening-ratio, \
         FAST_UNSTEADY_SCREENING_MULTIRATE, and run",
    );
}

#[test]
fn every_command_that_solves_or_checks_a_plan_refuses() {
    let scratch = Scratch::new("commands");
    let out = scratch.path("results");
    let graph = scratch.path("graph.json");
    std::fs::write(&graph, r#"{"nodes": {"west": {"plan": "west.hdf"}}}"#).unwrap();
    let commands: [&[&str]; 4] = [
        &["capabilities", PLAN],
        &["time", PLAN],
        &["solve-ensemble", "--bundles", PLAN, "--out-dir", &out],
        &["solve-dag", "--graph", &graph, "--out-dir", &out],
    ];
    for command in commands {
        for (more, switch) in FORMS {
            let done = run(&[command, more].concat(), switch.map(|name| (name, "1")));
            assert_refused(&done, more.first().copied().or(switch).unwrap());
            if matches!(command[0], "capabilities" | "solve-dag") {
                assert_eq!(json(&done)["refusals"][0]["key"], KEY, "{}", command[0]);
            }
        }
    }
    assert_eq!(scratch.names(), ["graph.json"]);
}

/// The keys of a graph file reach the solves without passing the command line.
#[test]
fn a_graph_node_that_asks_for_the_mode_is_refused() {
    let scratch = Scratch::new("graph");
    let (graph, out) = (scratch.path("graph.json"), scratch.path("results"));
    std::fs::write(
        &graph,
        r#"{"nodes": {"east": {"plan": "east.hdf", "allow": ["event.2d_rainfall"]},
                      "west": {"plan": "west.hdf", "allow": ["solver.multirate_screening"]}}}"#,
    )
    .unwrap();
    let done = run(&["solve-dag", "--graph", &graph, "--out-dir", &out], None);
    assert_refused(&done, "the key solver.multirate_screening of node \"west\"");
    let report = json(&done);
    assert_eq!(report["output_written"], false);
    assert_eq!(report["refusals"][0]["key"], KEY);
    assert_eq!(scratch.names(), ["graph.json"]);
}

/// `--out --screening-ratio` names a file. The command goes on to the plan, which does not exist.
/// The option itself is still refused after such a name.
#[test]
fn a_file_named_like_an_old_option_is_no_request() {
    let plain = run(&["solve", PLAN, "--out", "unused.hdf"], None);
    assert_ne!(plain.status.code(), Some(3));
    for name in [
        "--screening-ratio",
        "--screening-macro-dt",
        "--allow-unqualified-feature",
    ] {
        let args = ["solve", PLAN, "--out", name];
        let done = run(&args, None);
        assert_eq!(done.status.code(), plain.status.code(), "{name}");
        assert_eq!(done.stderr, plain.stderr, "{name}");
        let both = run(&[&args[..], &["--screening-ratio", "4"]].concat(), None);
        assert_refused(&both, "Remove --screening-ratio, and run");
    }
}

/// A switch that is off, and a variable that only tuned the mode, never turned it on: the command
/// goes on to the plan, which does not exist.
#[test]
fn a_switch_that_is_off_changes_nothing() {
    let off = SWITCHES
        .iter()
        .flat_map(|name| [(*name, "0"), (*name, "")])
        .chain([("FAST_UNSTEADY_SCREENING_RATIO", "8")]);
    let args = ["solve", PLAN, "--out", "unused.hdf"];
    let plain = run(&args, None);
    assert_ne!(plain.status.code(), Some(3));
    for (name, value) in off {
        let done = run(&args, Some((name, value)));
        assert_eq!(done.status.code(), plain.status.code(), "{name}={value}");
        assert_eq!(done.stderr, plain.stderr, "{name}={value}");
    }
}
