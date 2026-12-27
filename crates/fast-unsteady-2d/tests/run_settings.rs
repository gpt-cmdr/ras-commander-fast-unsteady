//! Diagnostic settings of the environment and the runs of the library. A probe setting of an
//! earlier build is refused before a step is taken, the volume test that counts dry cells needs
//! its opt-in, and every way to run a plan balances its water alike. The variables are those of a
//! process, so each case runs in a copy of this program.

#![cfg(feature = "faer")]

#[path = "../../fast-unsteady-cli/tests/common/channel.rs"]
mod channel;

use channel::{ROWS, Scratch, plan, text, wave, write_plan};
use fast_unsteady_2d::dw::faer_solver;
use fast_unsteady_2d::model::{Model, Output};
use fast_unsteady_2d::route::{self, Backend, Engine};
use fast_unsteady_bundle::Bundle;
use std::path::Path;
use std::process::Command;

/// The plan that [`the_ways_of_the_library`] runs, in a copy of this program.
const PLAN: &str = "FAST_UNSTEADY_TEST_PLAN";
/// The two-hour window in steps of 30 seconds.
const STEPS: usize = 240;

/// The stages of a run, folded into one number.
fn stages(output: &Output) -> u64 {
    let stages = output.areas.iter().flat_map(|area| &area.water_surface);
    stages.fold(0, |sum: u64, stage| {
        sum.rotate_left(7) ^ u64::from(stage.to_bits())
    })
}

/// Runs the plan of [`PLAN`] in every way the library has, and says of each what came of it.
#[test]
fn the_ways_of_the_library() {
    let Some(plan) = std::env::var_os(PLAN) else {
        return;
    };
    let bundle = Bundle::open(Path::new(&plan), None).unwrap();
    let say = |way: &str, came: Result<String, String>| match came {
        Ok(stages) => println!("\n{way}: ran, {stages}"),
        Err(e) => println!("\n{way}: refused, {e}"),
    };
    let model = Model::read(&bundle);
    say(
        "read",
        model.as_ref().map(|_| "read".into()).map_err(Clone::clone),
    );
    if let Ok(model) = model {
        let told = |output: Output| format!("stages {:016x}", stages(&output));
        say("run", model.run(faer_solver).map(told));
        let outputs = model.run_fixed_step_outputs(faer_solver, 300);
        say("run_fixed_step_outputs", outputs.map(told));
    }
    let engine = Engine::DiffusionWave;
    let (corrections, opt_ins) = Default::default();
    let solved = route::solve(&bundle, engine, Backend::Faer, 1, corrections, opt_ins);
    say(
        "route",
        solved.map(|solved| format!("marked {:?}", solved.unqualified_used)),
    );
}

/// What a copy of this program with `settings` says of each way, by name.
fn ways(plan: &Path, settings: &[(&str, &str)]) -> Vec<(String, String)> {
    let mut copy = Command::new(std::env::current_exe().unwrap());
    copy.args(["the_ways_of_the_library", "--exact", "--nocapture"]);
    copy.env(PLAN, plan).envs(settings.iter().copied());
    let done = copy.output().unwrap();
    let said = String::from_utf8(done.stdout).unwrap();
    assert!(
        done.status.success(),
        "{said}\n{}",
        String::from_utf8_lossy(&done.stderr)
    );
    let told = said.lines().filter_map(|line| line.split_once(": "));
    let told = told.filter(|(way, came)| {
        !way.contains(' ') && (came.starts_with("ran, ") || came.starts_with("refused, "))
    });
    told.map(|(way, came)| (way.to_owned(), came.to_owned()))
        .collect()
}

/// The ways that did not end in an error that opens with `key`.
fn not_refused(ways: &[(String, String)], key: &str) -> Vec<String> {
    let refused = format!("refused, {key}: ");
    let others = ways.iter().filter(|(_, came)| !came.starts_with(&refused));
    others.map(|(way, came)| format!("{way}: {came}")).collect()
}

/// No call of the library starts a plan inside its storm because a variable says so, whether the
/// plan ends before the step limit or the limit ends it.
#[test]
fn no_call_takes_the_settings_of_a_probe() {
    let scratch = Scratch::new("library-probe");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let plain = ways(&plan, &[]);
    assert_eq!(plain.len(), 4, "{plain:?}");
    assert!(
        plain.iter().all(|(_, came)| came.starts_with("ran, ")),
        "{plain:?}"
    );
    for limit in ["1000", "3"] {
        let settings = [
            ("FAST_UNSTEADY_PROBE_FORCING_START", "1800"),
            ("FAST_UNSTEADY_STOP_AFTER_STEPS", limit),
        ];
        let shifted = ways(&plan, &settings);
        let wrong = not_refused(&shifted, "run.probe_setting");
        assert!(
            wrong.is_empty(),
            "{limit} steps: {wrong:#?}\nwithout the setting: {plain:#?}"
        );
        assert!(shifted.iter().any(|(way, _)| way == "read") && shifted.len() == 2);
    }
    // The limit alone changes no step.
    let limited = ways(&plan, &[("FAST_UNSTEADY_STOP_AFTER_STEPS", "1000")]);
    assert_eq!(limited, plain);
    let stopped = ways(&plan, &[("FAST_UNSTEADY_STOP_AFTER_STEPS", "3")]);
    let wrong = not_refused(&stopped, "run.probe_complete");
    assert_eq!(wrong, ["read: ran, read"]);
}

/// Without its opt-in no call tests dry cells for convergence: a caller of [`Model::run`] would
/// have no way to tell.
#[test]
fn no_call_takes_the_strict_volume_test_from_the_environment() {
    let scratch = Scratch::new("library-strict");
    let mut flow = vec![100.0; 8];
    flow.resize(ROWS, -50.0);
    let plan = write_plan(&scratch.path("plan"), &plan(&flow));
    let plain = ways(&plan, &[]);
    let strict = ways(&plan, &[("FAST_UNSTEADY_STRICT_VOLUME", "1")]);
    let wrong = not_refused(&strict, "solver.strict_volume");
    assert_eq!(
        wrong,
        ["read: ran, read"],
        "without the setting: {plain:#?}"
    );
}

/// The steps of a balance: the net water in, the error of the step and that since the start, ft³.
fn balance(rows: &[&str]) -> Vec<[f64; 3]> {
    let columns = |row: &&str| {
        let values: Vec<f64> = row.split(',').skip(4).map(|v| v.parse().unwrap()).collect();
        values.try_into().unwrap()
    };
    rows.iter().map(columns).collect()
}

/// A run without a summary books its water as one with a summary does. The storm goes into the
/// books, not into the error.
#[test]
fn every_call_balances_the_water_of_the_storm() {
    let scratch = Scratch::new("library-balance");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let record = scratch.path("balance.csv");
    let ran = ways(&plan, &[("FAST_UNSTEADY_VOLUME_BALANCE", text(&record))]);
    assert_eq!(ran.len(), 4, "{ran:?}");
    let record = std::fs::read_to_string(record).unwrap();
    // One after another they add to one file: `run`, `run_fixed_step_outputs` and the route.
    let rows: Vec<&str> = record.lines().skip(1).collect();
    assert_eq!(rows.len(), 3 * STEPS);
    let calls: Vec<&[&str]> = rows.chunks(STEPS).collect();
    for (rows, call) in calls.iter().zip(["run", "run_fixed_step_outputs", "route"]) {
        let steps = balance(rows);
        let entered: f64 = steps.iter().map(|[net_in, ..]| net_in).sum();
        let [_, _, error] = steps[STEPS - 1];
        assert!(entered > 1e4, "{call}: {entered} ft3 in, {error} ft3 off");
        assert!(
            error.abs() < 1e-6,
            "{call}: {entered} ft3 in, {error} ft3 off"
        );
        let worst = steps
            .iter()
            .map(|[_, step, _]| step.abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-6, "{call}: a step is {worst} ft3 off");
    }
    assert_eq!(calls[0], calls[1]);
    assert_eq!(calls[0], calls[2]);
}
