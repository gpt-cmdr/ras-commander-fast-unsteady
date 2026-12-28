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

/// The check looks at every word, whatever stands before it. An exception for the values of options
/// could hide a request behind a value that looks like an option. So a file that is named like an
/// old option is refused as well.
#[test]
fn an_old_option_is_refused_wherever_it_stands() {
    let scratch = Scratch::new("anywhere");
    let (graph, out) = (scratch.path("graph.json"), scratch.path("results"));
    std::fs::write(&graph, r#"{"nodes": {"west": {"plan": "west.hdf"}}}"#).unwrap();
    let solve = ["solve", PLAN, "--out", "unused.hdf"];
    let check = ["solve-dag", "--graph", &graph, "--out-dir", &out, "--check"];
    let [allow, ratio, step] = [FORMS[0], FORMS[1], FORMS[2]].map(|(form, _)| form[0]);
    let key = format!("{allow} {KEY}");
    let devices = ["--gpu-devices", "--x", allow, KEY, "--gpu-devices", "0"];
    for (command, more, asked) in [
        (&check[..], &devices[..], key.as_str()),
        (&solve, &["--solver", "--x", allow, KEY], &key),
        (&solve, &["--out", step], step),
        (&solve[..2], &["--out", ratio], ratio),
    ] {
        let done = run(&[command, more].concat(), None);
        assert_refused(&done, &format!("Remove {asked}, and run"));
    }
    assert_eq!(scratch.names(), ["graph.json"]);
}

#[test]
fn every_command_that_solves_or_checks_a_plan_refuses() {
    let scratch = Scratch::new("commands");
    let out = scratch.path("results");
    let graph = scratch.path("graph.json");
    let record = scratch.path("steps.csv");
    std::fs::write(&graph, r#"{"nodes": {"west": {"plan": "west.hdf"}}}"#).unwrap();
    let commands: [&[&str]; 6] = [
        &["capabilities", PLAN],
        &["time", PLAN],
        &["advise", PLAN],
        // The process that `advise` starts for a probe.
        &["advise-probe", &record, "1", "1", "0", "1", PLAN],
        &["solve-ensemble", "--bundles", PLAN, "--out-dir", &out],
        &["solve-dag", "--graph", &graph, "--out-dir", &out],
    ];
    for command in commands {
        for (more, switch) in FORMS {
            let done = run(&[command, more].concat(), switch.map(|name| (name, "1")));
            assert_refused(&done, more.first().copied().or(switch).unwrap());
            if matches!(command[0], "capabilities" | "advise-probe" | "solve-dag") {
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

/// A variable whose value is not Unicode is set, so it is a request.
#[test]
fn a_switch_that_is_not_unicode_is_refused() {
    #[cfg(windows)]
    let value = std::os::windows::ffi::OsStringExt::from_wide(&[0xD800]);
    #[cfg(unix)]
    let value = std::os::unix::ffi::OsStringExt::from_vec(vec![0xFF]);
    let value: std::ffi::OsString = value;
    for switch in SWITCHES {
        let mut cli = common::cli();
        for other in SWITCHES {
            cli.env_remove(other);
        }
        let done = cli
            .env(switch, &value)
            .args(["solve", PLAN, "--out", "out.hdf"])
            .output()
            .expect("start fast-unsteady");
        assert_refused(&done, switch);
    }
}

/// Windows takes a name in any case for the same variable, so there it is a request in any case.
#[test]
fn a_switch_has_no_case_on_windows() {
    for switch in SWITCHES {
        // Not with `run`: a name that a command has removed keeps that spelling when it is set.
        let done = common::cli()
            .env(switch.to_lowercase(), "1")
            .args(["solve", PLAN, "--out", "unused.hdf"])
            .output()
            .expect("start fast-unsteady");
        if cfg!(windows) {
            assert_refused(&done, switch);
        } else {
            assert_ne!(done.status.code(), Some(3), "{switch}");
        }
    }
}
