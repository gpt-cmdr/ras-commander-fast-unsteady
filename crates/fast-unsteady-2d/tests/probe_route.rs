//! `route::probe`: it takes steps of a plan, leaves their record and hands back no result, however
//! its loop ends.

#![cfg(feature = "faer")]

#[path = "../../fast-unsteady-cli/tests/common/channel.rs"]
mod channel;

use channel::{ROWS, Scratch, courant, plan, plan_on, swe, text, wave, write_plan};
use fast_unsteady_2d::dw::{DwOptIns, faer_solver};
use fast_unsteady_2d::hydro::{self, Clock, Handoff, HandoffAborted, HydroChannel, InflowSeries};
use fast_unsteady_2d::hydro::{LineKind, Location, Member, Transfer};
use fast_unsteady_2d::model::Model;
use fast_unsteady_2d::route::admission::{Gate, GateSet};
use fast_unsteady_2d::route::{self, Backend, Engine, Switches};
use fast_unsteady_2d::step_stats::{HEADER, PROBE_COMPLETE, Probe};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_results::ResultsTree;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, mpsc};
use std::time::Duration;

/// The plan [`the_diagnostics_of_a_copy`] is asked about, in a copy of this program.
const PLAN: &str = "FAST_UNSTEADY_TEST_PLAN";
/// The engines of plans with a 1D reach.
const COUPLED: [Engine; 4] = [
    Engine::CoupledDiffusionWave,
    Engine::CoupledSweElm,
    Engine::CoupledFv1dDiffusionWave,
    Engine::DirectCoupledDiffusionWave,
];

fn settings(record: &Path, steps: u64, forcing_start_s: f64) -> Probe {
    Probe {
        record: record.to_owned(),
        steps,
        limit: Duration::from_secs(600),
        forcing_start_s,
        sample_every: 100,
    }
}

fn probe(bundle: &Bundle, engine: Engine, probe: Probe) -> Result<String, String> {
    // The channel's outlet, under the full equations.
    let switches = Switches {
        swe_gates: GateSet::default().with(Gate::SweNormalDepth),
        ..Switches::default()
    };
    let opt_ins = DwOptIns::default();
    route::probe(bundle, engine, Backend::Faer, 1, opt_ins, switches, probe)
}

/// The columns of a record, one row per step.
fn rows(record: &Path) -> Vec<Vec<f64>> {
    let text = std::fs::read_to_string(record).unwrap();
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some(HEADER));
    let row = |line: &str| line.split(',').map(|v| v.parse().unwrap()).collect();
    lines.map(row).collect()
}

/// Every time loop that records its steps ends a probe without a result, at a limit and at the end
/// of the plan alike, and leaves nothing of it to the runs that follow on the same thread.
#[test]
fn every_loop_ends_a_probe_without_a_result() {
    let scratch = Scratch::new("probe-loops");
    for (name, equation, by_courant) in [
        ("dw", Engine::DiffusionWave, false),
        ("dw-courant", Engine::DiffusionWave, true),
        ("swe", Engine::SweElm, false),
        ("swe-courant", Engine::SweElm, true),
    ] {
        let mut file = plan(&wave(500.0));
        if equation == Engine::SweElm {
            swe(&mut file);
        }
        if by_courant {
            courant(&mut file);
        }
        let plan = write_plan(&scratch.path(name), &file);
        let bundle = Bundle::open(&plan, None).unwrap();
        let record = scratch.path(&format!("{name}.csv"));

        let stopped = probe(&bundle, equation, settings(&record, 5, 0.0)).unwrap();
        assert!(stopped.starts_with(PROBE_COMPLETE), "{name}: {stopped}");
        assert!(stopped.contains(", 5 with a solve"), "{name}: {stopped}");
        let start = rows(&record);

        // Half an hour in the inflow is larger. 100 steps for each asked for are not in the plan.
        let ended = probe(&bundle, equation, settings(&record, 5000, 1800.0)).unwrap();
        assert!(ended.ends_with("at the end of the plan"), "{name}: {ended}");
        let shifted = rows(&record);
        assert!(shifted.len() >= 240, "{name}: {} steps", shifted.len());
        assert!((shifted.last().unwrap()[1] - 2.0).abs() < 1e-6, "{name}");
        assert_ne!(
            start[0][5..8],
            shifted[4][5..8],
            "{name}: the start is that of the plan"
        );
        // The first solving step and every hundredth were solved with multigrid too.
        let solving = shifted.iter().filter(|row| row[7] > 0.0);
        let sampled = solving.clone().enumerate().filter(|(_, row)| row[10] > 0.0);
        let every = (0..solving.count()).filter(|at| *at == 0 || (at + 1) % 100 == 0);
        assert!(sampled.map(|(at, _)| at).eq(every), "{name}");
        let files = std::fs::read_dir(plan.parent().unwrap()).unwrap().count();
        assert_eq!(files, 3, "{name}: the plan and its two text files");

        if name == "dw" {
            let stages = || {
                let model = Model::read(&bundle).unwrap();
                let output = model.run_fixed_step_outputs(faer_solver, 300).unwrap();
                output.areas[0].water_surface.clone()
            };
            let after = stages();
            let fresh = std::thread::scope(|scope| scope.spawn(stages).join().unwrap());
            assert_eq!(after, fresh);
        }
    }
}

/// Multigrid iterations are counted on a mesh of more than one level.
#[test]
fn a_probe_counts_multigrid_iterations() {
    let scratch = Scratch::new("probe-counts");
    let plan = write_plan(&scratch.path("plan"), &plan_on(100, 4, &wave(500.0)));
    let bundle = Bundle::open(&plan, None).unwrap();
    let record = scratch.path("steps.csv");
    probe(&bundle, Engine::DiffusionWave, settings(&record, 5, 0.0)).unwrap();
    let rows = rows(&record);
    let [iterations, solves, failed] = rows[0][9..] else {
        panic!("{:?}", rows[0]);
    };
    assert!(
        iterations >= solves && solves == rows[0][7] && failed == 0.0,
        "{:?}",
        rows[0]
    );
    assert!(rows[1..].iter().all(|row| row[9..] == [0.0; 3]));
}

/// The loops of plans with a 1D reach neither record their steps nor stop early, so nothing is
/// started. Nor does a probe start with a time limit no clock can hold.
#[test]
fn a_probe_is_refused_where_it_could_not_end() {
    let scratch = Scratch::new("probe-refused");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let bundle = Bundle::open(&plan, None).unwrap();
    let record = scratch.path("steps.csv");
    for engine in COUPLED {
        assert!(!engine.standalone());
        let e = probe(&bundle, engine, settings(&record, 5, 0.0)).unwrap_err();
        assert!(e.starts_with("run.probe_unsupported: "), "{e}");
    }
    let mut endless = settings(&record, 5, 0.0);
    endless.limit = Duration::from_secs(u64::MAX);
    let e = probe(&bundle, Engine::DiffusionWave, endless).unwrap_err();
    assert!(e.contains("beyond the clock"), "{e}");
    assert!(!record.exists());
}

/// The channel plan with `flow` as its inflow, on fixed steps or on Courant ones.
fn on_clock(dir: PathBuf, flow: &[f32], by_courant: bool) -> (PathBuf, Bundle) {
    let mut file = plan(flow);
    if by_courant {
        courant(&mut file);
    }
    let plan = write_plan(&dir, &file);
    let bundle = Bundle::open(&plan, None).unwrap();
    (plan, bundle)
}

/// A hydrograph for the outlet of the plan, still without rows.
fn outflow(bundle: &Bundle) -> Arc<HydroChannel> {
    let outlet = Location {
        kind: LineKind::Boundary,
        area: "Mesh".into(),
        line: "Out".into(),
    };
    HydroChannel::new(outlet, Clock::of_output(bundle).unwrap())
}

/// The outlet hands its flow to `to`.
fn gives(to: &Arc<HydroChannel>) -> Handoff {
    Handoff {
        outflows: vec![to.clone()],
        ..Handoff::default()
    }
}

/// The inflow line takes the flow of `from`.
fn takes(bundle: &Bundle, from: &Arc<HydroChannel>) -> Handoff {
    let window = hydro::window(bundle).unwrap();
    let from = Member {
        channel: from.clone(),
        scale: 1.0,
        shift_seconds: 0,
    };
    let inflow = InflowSeries::new("Mesh", "In", window, vec![from], Transfer::ExactF32Dss);
    Handoff {
        inflows: vec![inflow.unwrap()],
        ..Handoff::default()
    }
}

/// An ordinary solve in a handoff.
fn linked(bundle: &Bundle, handoff: Handoff) -> Result<ResultsTree, String> {
    let _entered = Arc::new(handoff).enter();
    let (corrections, opt_ins) = Default::default();
    let engine = Engine::DiffusionWave;
    let solved = route::solve(bundle, engine, Backend::Faer, 1, corrections, opt_ins)?;
    hydro::finish(&solved.tree)?;
    Ok(solved.tree)
}

/// Starts a solve that takes the flow of `from`, row by row as it comes. Its results are sent, or
/// why it was given up.
fn downstream(
    plan: &Path,
    from: &Arc<HydroChannel>,
) -> mpsc::Receiver<Result<ResultsTree, String>> {
    let bundle = Bundle::open(plan, None).unwrap();
    let handoff = takes(&bundle, from);
    let (tell, told) = mpsc::channel();
    std::thread::spawn(move || {
        let ended = catch_unwind(AssertUnwindSafe(|| linked(&bundle, handoff)));
        tell.send(ended.unwrap_or_else(|why| {
            let HandoffAborted(why) = *why.downcast().unwrap();
            Err(why)
        }))
    });
    told
}

/// A probe is refused in a handoff before its first step, on either clock, whether its limit would
/// have ended it or the plan. It hands on no row, and a solve that waits for one is told why.
#[test]
fn a_probe_hands_no_flow_to_a_linked_solve_and_takes_none() {
    let scratch = Scratch::new("probe-linked");
    let record = scratch.path("steps.csv");
    let refused = |came: &Result<String, String>| {
        let e = came.as_ref().err();
        e.is_some_and(|e| e.starts_with("run.probe_unsupported: "))
    };
    let mut wrong = Vec::new();
    for by_courant in [false, true] {
        let clock = if by_courant { "Courant" } else { "fixed" };
        let (plan, bundle) = on_clock(scratch.path(clock), &wave(500.0), by_courant);
        let probe = |handoff: Handoff, steps| {
            let _entered = Arc::new(handoff).enter();
            let settings = settings(&record, steps, 1800.0);
            probe(&bundle, Engine::DiffusionWave, settings)
        };
        for steps in [30, 1000] {
            let outflow = outflow(&bundle);
            let waits = downstream(&plan, &outflow);
            let came = probe(gives(&outflow), steps);
            let (rows, closed) = (outflow.recorded(), outflow.closed());
            let told = match waits.recv_timeout(Duration::from_secs(30)) {
                Ok(told) => told.map(|_| "has a result"),
                Err(_) => Ok("still waits"),
            };
            let why = came.clone().map(drop);
            if !refused(&came)
                || (rows, closed.as_ref()) != (0, Some(&why))
                || told.clone().map(drop) != why
            {
                wrong.push(format!(
                    "{clock} steps, {steps} of them: the probe {came:?}, {rows} of {ROWS} rows \
                     handed on, then {closed:?}; the solve downstream {told:?}"
                ));
            }
        }

        // The flow of another solve is not for a probe either, and stays good for others.
        let upstream = outflow(&bundle);
        linked(&bundle, gives(&upstream)).unwrap();
        let between = outflow(&bundle);
        let both = Handoff {
            inflows: takes(&bundle, &upstream).inflows,
            ..gives(&between)
        };
        for (what, handoff) in [("takes", takes(&bundle, &upstream)), ("does both", both)] {
            let came = probe(handoff, 30);
            if !refused(&came) {
                wrong.push(format!("{clock} steps, a probe that {what}: {came:?}"));
            }
        }
        assert_eq!(upstream.closed(), Some(Ok(())));
        let (rows, closed) = (between.recorded(), between.closed());
        if rows > 0 || !matches!(closed, Some(Err(_))) {
            wrong.push(format!(
                "{clock} steps, in between: {rows} rows, {closed:?}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(!record.exists());
}

/// Ordinary solves in the same handoffs: every row goes over, and the solve downstream gives the
/// results of a plan with these flows in its own table.
#[test]
fn a_linked_solve_takes_the_flow_of_the_plan_upstream() {
    let scratch = Scratch::new("probe-control");
    let values = |tree: ResultsTree| -> Vec<(String, Vec<u8>)> {
        let series = tree.datasets.into_iter();
        let series = series.filter(|dataset| dataset.name.contains("/Output Blocks/"));
        series.map(|dataset| (dataset.name, dataset.data)).collect()
    };
    for by_courant in [false, true] {
        let dir = |name: &str| scratch.path(&format!("{name}-{by_courant}"));
        let (plan, bundle) = on_clock(dir("linked"), &wave(500.0), by_courant);
        let outflow = outflow(&bundle);
        let takes = downstream(&plan, &outflow);
        linked(&bundle, gives(&outflow)).unwrap();
        assert_eq!(outflow.closed(), Some(Ok(())));
        let flows = outflow.flows();
        assert_eq!(flows.len(), ROWS);
        let took = takes.recv_timeout(Duration::from_secs(120)).unwrap();
        let (_, alone) = on_clock(dir("alone"), &flows, by_courant);
        let alone = linked(&alone, Handoff::default()).unwrap();
        let (took, alone) = (values(took.unwrap()), values(alone));
        assert!(
            took.len() > 20 && took == alone,
            "Courant steps: {by_courant}"
        );
    }
}

/// Says what a probe and the diagnostics of each engine come to in a copy of this program.
#[test]
fn the_diagnostics_of_a_copy() {
    let Some(plan) = std::env::var_os(PLAN) else {
        return;
    };
    let bundle = Bundle::open(Path::new(&plan), None).unwrap();
    let record = Path::new(&plan).with_extension("steps.csv");
    let came = probe(&bundle, Engine::DiffusionWave, settings(&record, 5, 0.0));
    println!("\nprobe: {came:?} {}", record.exists());
    for engine in [Engine::DiffusionWave, Engine::SweElm]
        .into_iter()
        .chain(COUPLED)
    {
        for strict_volume in [false, true] {
            let switches = Switches {
                strict_volume,
                ..Switches::default()
            };
            let came = route::refuse_diagnostics(engine, Backend::Faer, &switches);
            println!("\n{engine:?} {strict_volume}: {came:?}");
        }
    }
}

/// A balance, a saved state or a volume test that a run could not give is refused before it
/// starts, with the name of the setting.
#[test]
fn a_diagnostic_the_run_cannot_give_is_refused() {
    let scratch = Scratch::new("probe-diagnostics");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let said = |settings: &[(&str, &str)]| {
        let mut copy = Command::new(std::env::current_exe().unwrap());
        copy.args(["the_diagnostics_of_a_copy", "--exact", "--nocapture"]);
        copy.env(PLAN, &plan).envs(settings.iter().copied());
        let done = copy.output().unwrap();
        assert!(
            done.status.success(),
            "{}",
            String::from_utf8_lossy(&done.stderr)
        );
        let said = String::from_utf8(done.stdout).unwrap();
        move |what: &str| {
            let opening = format!("{what}: ");
            let line = said.lines().find_map(|line| line.strip_prefix(&opening));
            line.unwrap_or_else(|| panic!("{what}: {said}")).to_owned()
        }
    };
    let refused = |came: &str, key: &str| came.starts_with(&format!("Err(\"{key}: "));

    let plain = said(&[]);
    assert!(plain("probe").starts_with("Ok(\"run.probe_complete: "));
    for engine in ["DiffusionWave", "SweElm", "CoupledSweElm"] {
        assert_eq!(plain(&format!("{engine} false")), "Ok(())");
    }
    // Only the standalone diffusion wave has the volume test.
    assert_eq!(plain("DiffusionWave true"), "Ok(())");
    for engine in [
        "SweElm",
        "CoupledDiffusionWave",
        "DirectCoupledDiffusionWave",
    ] {
        let came = plain(&format!("{engine} true"));
        assert!(refused(&came, "solver.strict_volume"), "{came}");
    }
    std::fs::remove_file(plan.with_extension("steps.csv")).unwrap();

    let balance = scratch.path("balance.csv");
    let balance = said(&[("FAST_UNSTEADY_VOLUME_BALANCE", text(&balance))]);
    let came = balance("probe");
    assert!(
        refused(&came, "output.volume_balance") && came.ends_with(" false"),
        "{came}"
    );
    assert_eq!(balance("DiffusionWave false"), "Ok(())");
    for engine in COUPLED {
        let came = balance(&format!("{engine:?} false"));
        assert!(refused(&came, "output.volume_balance"), "{came}");
    }
    assert!(!scratch.path("balance.csv").exists());

    let states = scratch.path("states");
    let saved = said(&[
        ("FAST_UNSTEADY_STATE_DUMP_DIR", text(&states)),
        ("FAST_UNSTEADY_STATE_DUMP_HOURS", "0.5"),
    ]);
    let came = saved("probe");
    assert!(
        refused(&came, "run.probe_unsupported") && came.ends_with(" false"),
        "{came}"
    );
    let strict = said(&[("FAST_UNSTEADY_STRICT_VOLUME", "1")]);
    for case in ["probe", "DiffusionWave false", "SweElm false"] {
        assert!(
            refused(&strict(case), "solver.strict_volume"),
            "{}",
            strict(case)
        );
    }
    let shifted = said(&[("FAST_UNSTEADY_PROBE_FORCING_START", "1800")]);
    for case in ["probe", "DiffusionWave false", "CoupledSweElm false"] {
        assert!(
            refused(&shifted(case), "run.probe_setting"),
            "{}",
            shifted(case)
        );
    }
}
