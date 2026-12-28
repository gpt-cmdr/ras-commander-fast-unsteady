//! `advise` on the small channel of `common/channel.rs`: what its probes measure reaches the
//! report, what they do not measure is marked as assumed, and every probe ends.

#![cfg(any(feature = "faer", feature = "mkl-link"))]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{PARAMETERS, Scratch, plan, set, text, wave, write_plan};
use fast_unsteady_h5::build::attr_str;
use serde_json::Value;
use std::path::Path;

/// The exit code of a run, its report and what it said.
struct Advice {
    code: Option<i32>,
    report: Value,
    stderr: String,
}

impl Advice {
    /// A field of the probe from the start of the window.
    fn onset(&self, field: &str) -> &Value {
        &self.report["probe"]["onset"][field]
    }
}

fn advise(plan: &Path, more: &[&str], settings: &[(&str, &str)]) -> Advice {
    let mut command = common::cli();
    command.args(["advise", text(plan)]).args(more);
    let done = command.envs(settings.iter().copied()).output().unwrap();
    Advice {
        code: done.status.code(),
        report: serde_json::from_slice(&done.stdout).unwrap_or_default(),
        stderr: String::from_utf8(done.stderr).unwrap(),
    }
}

/// A probe of the host alone, on one thread and with one machine to report on.
const HOST: [&str; 6] = [
    "--threads",
    "1",
    "--hardware",
    "e5-32c",
    "--gpu-probe",
    "off",
];

#[cfg(feature = "faer")]
mod with_faer {
    use super::*;
    use channel::{INFORMATION, LONG, ROWS, WIDE, plan_on};

    fn probe(plan: &Path, steps: &str, more: &[&str]) -> Advice {
        let args = [&["--probe-steps", steps], &HOST[..], more].concat();
        advise(plan, &args, &[])
    }

    /// `advise` reads the mesh without a step, and with a probe counts the steps of the engine.
    #[test]
    fn advise_reads_the_plan_and_probes_it() {
        let scratch = Scratch::new("advise");
        let plan = write_plan(&scratch.path("plan"), &plan(&wave(40.0)));
        let Advice {
            code,
            report,
            stderr: table,
        } = advise(&plan, &[], &[]);
        assert_eq!(code, Some(0), "{table}");
        let features = &report["features"];
        assert_eq!(features["cells"], (LONG * WIDE) as u64);
        let area = &features["areas"][0];
        let cholesky = &area["cholesky"];
        // Every coupling is in the factor, with the diagonal.
        let couplings = (LONG - 1) * WIDE + LONG * (WIDE - 1);
        assert_eq!(area["couplings"], couplings as u64);
        assert!(cholesky["nnz_l_exact"].as_f64().unwrap() >= (LONG * WIDE + couplings) as f64);
        assert_eq!(report["probe"], Value::Null);
        for goal in ["lowest_cost", "lowest_latency"] {
            assert!(
                report["advice"][goal]["seconds"].as_f64().unwrap() > 0.0,
                "{goal}"
            );
            assert!(report["advice"][goal]["command"].is_string(), "{goal}");
        }
        assert!(table.contains("$/100"), "{table}");

        let before = std::fs::read_dir(scratch.path("plan")).unwrap().count();
        let got = advise(&plan, &["--probe-steps", "3"], &[]);
        assert_eq!(got.code, Some(0), "{}", got.stderr);
        let probe = &got.report["probe"]["onset"];
        assert_eq!(probe["solving_steps"], 3, "{probe}");
        assert!(probe["solves_per_step"].as_f64().unwrap() >= 1.0);
        let wet = probe["wet_fraction"].as_f64().unwrap();
        assert!(wet > 0.0 && wet <= 1.0, "{wet}");
        // Its start leaves most cells dry, so the peak of the inflow is probed too.
        let peak = &got.report["probe"]["peak"];
        assert!(peak["forcing_start_seconds"].as_f64().unwrap() > 0.0);
        assert_eq!(peak["solving_steps"], 3, "{peak}");
        // The probe leaves nothing beside the plan.
        assert_eq!(
            std::fs::read_dir(scratch.path("plan")).unwrap().count(),
            before
        );

        let bad = advise(&plan, &["--no-such-flag"], &[]);
        let none = (Some(2), Value::Null);
        assert_eq!((bad.code, bad.report), none, "{}", bad.stderr);
        let bad = advise(&plan, &["--hardware", "abacus"], &[]);
        assert_eq!(bad.code, Some(2));
        assert!(bad.stderr.contains("abacus"), "{}", bad.stderr);
    }

    /// A probe has its settings from `advise` alone: one of an earlier build, a step limit or a
    /// record in the shell moves neither its start nor its end.
    #[test]
    fn a_probe_ignores_the_settings_of_the_shell() {
        let scratch = Scratch::new("shell");
        // Half an hour without water: a start inside the storm would show.
        let mut storm = [500.0; ROWS];
        storm[..7].fill(0.0);
        let plan = write_plan(&scratch.path("plan"), &plan(&storm));
        let args = [&["--probe-steps", "3"], &HOST[..]].concat();
        let clean = advise(&plan, &args, &[]);
        let record = scratch.path("steps.csv");
        let settings = [
            ("FAST_UNSTEADY_PROBE_FORCING_START", "1800"),
            ("fast_unsteady_probe_warmup", "1"),
            ("FAST_UNSTEADY_STOP_AFTER_STEPS", "1"),
            ("FAST_UNSTEADY_STEP_STATS", text(&record)),
            ("FAST_UNSTEADY_VOLUME_BALANCE", "1"),
        ];
        let shell = advise(&plan, &args, &settings);
        assert_eq!(shell.code, Some(0), "{}", shell.stderr);
        for part in ["onset", "peak"] {
            for field in [
                "forcing_start_seconds",
                "steps",
                "solving_steps",
                "simulated_seconds",
                "solves_per_step",
                "iterations_per_solve",
                "wet_fraction",
                "coupled_fraction",
            ] {
                let of = |advice: &Advice| advice.report["probe"][part][field].clone();
                assert_eq!(of(&shell), of(&clean), "{part} {field}");
            }
        }
        assert_eq!(clean.onset("steps"), 63);
        assert_eq!(
            (
                &clean.report["probe"]["solver"],
                &clean.report["probe"]["threads"]
            ),
            (&"faer".into(), &1.into())
        );
        assert!(!record.exists());
        assert!(
            !shell.stderr.contains("[volume-balance]"),
            "{}",
            shell.stderr
        );
    }

    /// The time of a probe is up when it is up. While the storm has not come no step solves
    /// anything, and each takes its time all the same.
    #[test]
    fn a_probe_ends_by_the_clock_before_the_storm_comes() {
        let scratch = Scratch::new("clock");
        // 28 hours in steps of a second over 2,000 dry cells.
        let mut dry = plan_on(200, 10, &[0.0; 337]);
        let second = attr_str("Computation Time Step Base", "1SEC");
        set(&mut dry, INFORMATION, second);
        let plan = write_plan(&scratch.path("plan"), &dry);
        let got = probe(&plan, "1000", &["--probe-seconds", "1"]);
        assert_eq!(got.code, Some(0), "{}", got.stderr);
        let steps = got.onset("steps").as_u64().unwrap();
        assert_eq!(got.onset("solving_steps"), 0);
        // Nothing else would have ended it before the hundredth dry step for each one asked for.
        assert!((1..100_000).contains(&steps), "{steps} steps");
        // It measured that the start is dry, and nothing of what a wet step costs.
        assert_eq!(got.report["dry_onset"], true);
        assert_eq!(got.report["counts_from"], "prior");
        assert_eq!(got.report["typical_error"]["cpu"], Value::Null);
    }

    /// The largest number of seconds is a usage error, not a panic of the probe.
    #[test]
    fn a_time_limit_beyond_a_day_is_a_usage_error() {
        let scratch = Scratch::new("limit");
        let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
        for seconds in ["18446744073709551615", "86401", "0"] {
            let got = probe(&plan, "3", &["--probe-seconds", seconds]);
            assert_eq!(got.code, Some(2), "{seconds}: {}", got.stderr);
            assert!(got.stderr.contains("from 1 to 86400"), "{}", got.stderr);
        }
        let got = probe(&plan, "3", &["--probe-seconds", "86400"]);
        assert_eq!(got.code, Some(0), "{}", got.stderr);
        assert_eq!(got.onset("solving_steps"), 3);
    }

    /// A graphics driver that does not answer holds nothing up: the report says so and goes on.
    #[cfg(unix)]
    #[test]
    fn a_silent_graphics_driver_does_not_hold_the_report_up() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Stdio;
        use std::time::{Duration, Instant};
        let scratch = Scratch::new("driver");
        let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
        let bin = scratch.path("bin");
        std::fs::create_dir(&bin).unwrap();
        let driver = bin.join("nvidia-smi");
        std::fs::write(&driver, "#!/bin/sh\nexec sleep 120\n").unwrap();
        std::fs::set_permissions(&driver, PermissionsExt::from_mode(0o755)).unwrap();
        let path = format!("{}:{}", text(&bin), std::env::var("PATH").unwrap());
        let mut command = common::cli();
        command.args(["advise", text(&plan), "--hardware", "local"]);
        command.env("PATH", path).stdin(Stdio::null());
        let command = command.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        // It gives the driver 15 seconds.
        let patience = Instant::now() + Duration::from_secs(60);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() > patience {
                child.kill().unwrap();
                panic!("advise still waits for nvidia-smi");
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let done = child.wait_with_output().unwrap();
        assert_eq!(done.status.code(), Some(0));
        let report: Value = serde_json::from_slice(&done.stdout).unwrap();
        let why = report["local_gpu"].as_str().unwrap();
        assert!(why.contains("no answer within 15 s"), "{why}");
    }

    /// The time loop of a plan with a 1D reach records no steps and stops for nothing. The report
    /// says so, and no probe is started that would run the whole plan.
    #[test]
    fn a_plan_with_a_reach_is_not_probed() {
        let scratch = Scratch::new("reach");
        let mut coupled = plan(&wave(500.0));
        set(&mut coupled, PARAMETERS, attr_str("2D Only", "False"));
        let plan = write_plan(&scratch.path("plan"), &coupled);
        let got = probe(&plan, "3", &[]);
        assert_eq!(got.code, Some(1), "{}", got.stderr);
        let why = got.report["probe"]["error"].as_str().unwrap();
        assert!(why.contains("only 2D-only plans can be probed"), "{why}");
        assert!(got.stderr.contains(why), "{}", got.stderr);
        assert_eq!(got.report["counts_from"], "prior");
        assert_eq!(got.report["typical_error"]["cpu"], Value::Null);
    }

    /// The cause of a refused probe reaches the report.
    #[test]
    fn a_refused_probe_says_why() {
        let scratch = Scratch::new("cause");
        let mut turning = plan(&wave(500.0));
        let restart = attr_str("Startup Mode", "Restart File");
        set(&mut turning, channel::STARTUP, restart);
        let plan = write_plan(&scratch.path("plan"), &turning);
        let got = probe(&plan, "3", &[]);
        assert_eq!(got.code, Some(1), "{}", got.stderr);
        let why = got.report["probe"]["error"].as_str().unwrap();
        assert!(why.contains("ic.2d_startup_mode: "), "{why}");
        assert_eq!(got.report["counts_from"], "prior");
    }

    /// A storm that comes late leaves the start dry. The times rest on the wet steps measured at
    /// its peak, not on the priors, and a GPU probe that was asked for is not dropped in silence.
    #[test]
    fn a_dry_start_keeps_the_steps_measured_at_the_peak() {
        let scratch = Scratch::new("late");
        let mut late = [0.0; ROWS];
        late[22] = 500.0;
        let plan = write_plan(&scratch.path("plan"), &plan(&late));
        let got = probe(&plan, "1", &[]);
        assert_eq!(got.code, Some(0), "{}", got.stderr);
        assert_eq!(got.onset("solving_steps"), 0);
        let peak = &got.report["probe"]["peak"];
        assert_eq!(peak["solving_steps"], 1, "{peak}");
        assert_eq!(got.report["counts_from"], "probe");
        assert_eq!(got.report["dry_onset"], true);
        assert!(
            got.stderr.contains("from a probe at its peak"),
            "{}",
            got.stderr
        );
        // The storm takes 240 steps, and no more than those of its last half hour solve.
        let load = &got.report["workload"];
        let number = |field: &str| load[field].as_f64().unwrap();
        assert!(number("dry_steps") > 180.0, "{load}");
        let per_step = number("solves") / number("steps");
        let measured = peak["solves_per_step"].as_f64().unwrap();
        assert!((per_step - measured).abs() < 1e-9, "{per_step} {measured}");

        let last = HOST.len() - 1;
        let args = [&["--probe-steps", "1"], &HOST[..last], &["on"]].concat();
        let got = advise(&plan, &args, &[]);
        let device = &got.report["device_probe"];
        match got.code {
            Some(0) => assert!(device["onset"].is_object(), "{device}"),
            Some(1) => {
                let why = device["error"].as_str().expect("the cause");
                assert!(got.stderr.contains(why), "{}", got.stderr);
            }
            code => panic!("{code:?}: {}", got.stderr),
        }
    }

    /// A storm shorter than the stride of the samples has a count of iterations too, that of its
    /// first solving step: solves nobody counted do not pass for solves without an iteration. The
    /// published error is not for such a count.
    #[test]
    fn a_storm_of_few_solving_steps_has_a_count_of_iterations() {
        let scratch = Scratch::new("last");
        let mut last = [0.0; ROWS];
        last[ROWS - 1] = 500.0;
        let large = write_plan(&scratch.path("large"), &plan_on(100, 4, &last));
        let got = probe(&large, "1000", &[]);
        assert_eq!(got.code, Some(0), "{}", got.stderr);
        // Fewer than the 125 between two samples.
        let solving = got.onset("solving_steps").as_u64().unwrap();
        assert!((1..125).contains(&solving), "{solving}");
        assert_eq!(got.report["counts_from"], "probe");
        let taken = &got.report["workload"]["iterations_per_solve"];
        assert!(taken.as_f64().unwrap() >= 1.0, "{taken}");
        assert_eq!(got.report["iterations_from"], "first_solving_step");
        assert!(got.onset("sampled_solves").as_f64().unwrap() >= 1.0);
        assert_eq!(got.onset("failed_samples"), 0.0);
        assert_eq!(got.report["typical_error"]["gpu"], Value::Null);
        assert!(
            got.stderr.contains("first solving step alone"),
            "{}",
            got.stderr
        );

        // A longer storm is sampled along the way.
        let long = write_plan(&scratch.path("long"), &plan_on(100, 4, &wave(500.0)));
        let got = probe(&long, "80", &[]);
        assert_eq!(got.report["iterations_from"], "probe");
        assert!(got.onset("sampled_solves").as_f64().unwrap() >= 8.0);
        assert_eq!(got.report["typical_error"]["gpu"], 0.34);

        // The coarsest level of multigrid holds this whole mesh and is solved directly.
        let small = write_plan(&scratch.path("small"), &plan(&last));
        let got = probe(&small, "1000", &[]);
        assert!(got.onset("sampled_solves").as_f64().unwrap() >= 1.0);
        assert_eq!(got.report["workload"]["iterations_per_solve"], 0.0);
        assert!(
            got.stderr.contains("directly: 0 iterations"),
            "{}",
            got.stderr
        );
    }

    /// The program says of its commands which of them it cannot run, and what they take.
    #[test]
    fn a_command_of_another_build_is_marked() {
        let scratch = Scratch::new("marked");
        let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
        let got = advise(&plan, &["--hardware", "local,e5-32c,a10"], &[]);
        assert_eq!(got.code, Some(0), "{}", got.stderr);
        let rows = got.report["advice"]["configurations"].as_array().unwrap();
        let mut seen = [false; 2];
        for row in rows {
            let device = row["solver"] == "gpu-amg-vram";
            seen[usize::from(device)] = true;
            let needs = row["build_features"].as_array().unwrap();
            let has = |feature: &Value| match feature.as_str().unwrap() {
                "faer" => true,
                "faer-parallel" => cfg!(feature = "faer-parallel"),
                "gpu-amg" => cfg!(feature = "gpu-amg"),
                other => panic!("{other}"),
            };
            assert_eq!(row["in_this_build"], needs.iter().all(has), "{row}");
            assert_eq!(needs.contains(&"gpu-amg".into()), device, "{row}");
            let opted_in = row["command"]
                .as_str()
                .unwrap()
                .contains("solver.gpu_dw_vram");
            assert_eq!(opted_in, device, "{row}");
        }
        assert_eq!(seen, [true; 2]);
        // The note under the table stands there when a row needs another build, and only then.
        let foreign = rows.iter().any(|row| row["in_this_build"] == false);
        assert_eq!(
            got.stderr.contains("takes a build with"),
            foreign,
            "{}",
            got.stderr
        );
        // The memory of this machine, which bounds its workers, is known.
        let machines = got.report["advice"]["hardware"].as_array().unwrap();
        let local = |machine: &&Value| machine["name"].as_str().unwrap().starts_with("local");
        assert_eq!(
            machines.iter().find(local).unwrap()["host_memory_known"],
            true
        );
    }
}

/// A build with MKL alone probes with MKL. That is no time of faer, and without faer nobody has
/// analysed the factor, most of a CPU run: there are no CPU rows, and no pick between the machines.
#[cfg(not(feature = "faer"))]
#[test]
fn a_probe_with_mkl_is_no_time_of_faer() {
    let scratch = Scratch::new("mkl");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let machines = ["--hardware", "local,e5-32c,a10", "--gpu-probe", "off"];
    let args = [&["--probe-steps", "3", "--threads", "1"], &machines[..]].concat();
    let got = advise(&plan, &args, &[]);
    assert_eq!(got.code, Some(0), "{}", got.stderr);
    let rows = got.report["advice"]["configurations"].as_array().unwrap();
    let faer: Vec<_> = rows.iter().filter(|row| row["solver"] == "faer").collect();
    assert!(faer.is_empty(), "{:#?}", faer[0]);
    assert_eq!(got.onset("solving_steps"), 3);
    assert_eq!(got.report["probe"]["solver"], "mkl");
    assert_eq!(got.report["counts_from"], "probe");
    assert!(got.report["features"]["areas"][0]["cholesky"].is_null());
    let advice = &got.report["advice"];
    let why = advice["no_cpu_rows"].as_str().unwrap();
    assert!(
        why.contains("faer") && got.stderr.contains(why),
        "{}",
        got.stderr
    );
    assert!(advice["lowest_cost"].is_null() && advice["lowest_latency"].is_null());
    assert!(got.report["typical_error"]["cpu"].is_null());
    // The GPU's rows do not rest on the factor.
    assert!(rows.iter().any(|row| row["hardware"] == "a10"));
    for row in rows {
        assert_eq!(row["in_this_build"], cfg!(feature = "gpu-amg"), "{row}");
    }

    let mut coupled = channel::plan(&wave(500.0));
    set(&mut coupled, PARAMETERS, attr_str("2D Only", "False"));
    let coupled = write_plan(&scratch.path("coupled"), &coupled);
    let args = [&["--probe-steps", "3"], &HOST[..]].concat();
    assert_eq!(advise(&coupled, &args, &[]).code, Some(1));
}
