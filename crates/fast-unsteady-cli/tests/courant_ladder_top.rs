//! A Courant run that reaches the extra rung of the assumed ladder.
//!
//! Where the base output interval P is not a whole multiple of the base step times
//! 2^(maximum doublings), the assumed ladder climbs one level more, to P / trunc(P / (b·2^d)).
//! A HEC-RAS 7.0.2 run takes that step (Chippewa CH-lt r2: 60 s steps against b·2^d = 40 s), so under
//! `FAST_UNSTEADY_COURANT_ACCEPT_NATIVE=1` `solve` takes it with no stop, no opt-in key and no
//! unqualified feature recorded. This test sets the switch.
//!
//! The check needs retained compiled bundles, so it is opt-in.
//! `FAST_UNSTEADY_LADDER_TOP_BUNDLES` lists, with the platform path-list separator, Courant plans
//! that `capabilities` admits by default and whose run reaches that rung. `FAST_UNSTEADY_BIN`
//! names the CLI to run, so the test runs away from the build folder.

use fast_unsteady_2d::adaptive::NativeCourantControls;
use fast_unsteady_bundle::hdf::{H5, Value};
use fast_unsteady_results::time::parse_interval;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BLOCKS: &str = "Results/Unsteady/Output/Output Blocks";

fn run(command: &str, bundle: &Path, out: Option<&Path>) -> Output {
    let bin = std::env::var_os("FAST_UNSTEADY_BIN")
        .expect("set FAST_UNSTEADY_BIN to the fast-unsteady CLI");
    let mut cli = Command::new(bin);
    cli.env(fast_unsteady_2d::adaptive::COURANT_ACCEPT_NATIVE_ENV, "1");
    cli.arg(command).arg(bundle);
    if let Some(out) = out {
        cli.arg("--out").arg(out);
    }
    cli.output().expect("start fast-unsteady")
}

fn json(output: &Output) -> serde_json::Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "JSON on stdout ({e}): {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn out_path(index: usize) -> PathBuf {
    let out = std::env::temp_dir().join(format!(
        "fast-unsteady-ladder-top-{}-{index}.hdf",
        std::process::id()
    ));
    assert!(!out.exists());
    out
}

/// The record `solve` writes beside the output when it omits outputs (exit 4):
/// `<out file name>.omitted_outputs.json`.
fn omitted_record(out: &Path) -> PathBuf {
    let mut name = out.as_os_str().to_owned();
    name.push(".omitted_outputs.json");
    PathBuf::from(name)
}

fn listed() -> Vec<PathBuf> {
    let list = std::env::var_os("FAST_UNSTEADY_LADDER_TOP_BUNDLES")
        .expect("set FAST_UNSTEADY_LADDER_TOP_BUNDLES to the compiled bundles");
    let bundles: Vec<_> = std::env::split_paths(&list).collect();
    assert!(!bundles.is_empty(), "no bundle listed");
    bundles
}

/// The base step times 2^(maximum doublings), in seconds, from the plan.
fn doubled_base_seconds(bundle: &Path) -> f64 {
    let h5 = H5::open(bundle).expect("open the bundle");
    let controls = NativeCourantControls::read(&h5)
        .expect("Courant controls")
        .expect("a Courant plan");
    let info = h5.attrs("Plan Data/Plan Information").expect("plan");
    let base = parse_interval(
        info.get("Computation Time Step Base")
            .and_then(Value::as_text)
            .expect("base step"),
    )
    .expect("base step interval");
    (base << controls.max_doublings) as f64
}

#[test]
#[ignore = "requires retained compiled bundles: set FAST_UNSTEADY_LADDER_TOP_BUNDLES and FAST_UNSTEADY_BIN"]
fn the_ladder_top_runs_without_an_opt_in_and_records_no_unqualified_feature() {
    for (index, bundle) in listed().iter().enumerate() {
        let capabilities = run("capabilities", bundle, None);
        assert!(
            matches!(capabilities.status.code(), Some(0 | 4)),
            "{bundle:?}: the plan must be admitted by default (exit {:?})",
            capabilities.status.code()
        );
        assert!(
            json(&capabilities)
                .get("unqualified_features_used")
                .is_none(),
            "{bundle:?}"
        );

        let out = out_path(index);
        let solve = run("solve", bundle, Some(&out));
        let stderr = String::from_utf8_lossy(&solve.stderr);
        assert!(
            matches!(solve.status.code(), Some(0 | 4)),
            "{bundle:?}: exit {:?}\n{stderr}",
            solve.status.code()
        );
        assert!(out.exists(), "{bundle:?}");
        let solved = json(&solve);
        assert_eq!(solved["verdict"], "written", "{bundle:?}");
        let used = solved
            .get("unqualified_features_used")
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len);
        assert_eq!(
            used, 0,
            "{bundle:?}: {}",
            solved["unqualified_features_used"]
        );
        // `engine_report.accuracy_tier` is not checked: it is the tier of the platform's
        // entry for the features of the plan (docs/linux-qualification.md), not a property of
        // the ladder.
        assert!(
            !stderr.contains("unqualified feature used"),
            "{bundle:?}: {stderr}"
        );

        // The run did take a step above b·2^d.
        let hdf = H5::open(&out).unwrap();
        let (_, days) = hdf
            .f64_array(&format!("{BLOCKS}/Computation Block/Global/Time"))
            .expect("computation times");
        let longest = days
            .windows(2)
            .map(|pair| (pair[1] - pair[0]) * 86_400.0)
            .fold(0.0_f64, f64::max);
        let doubled = doubled_base_seconds(bundle);
        assert!(
            longest > doubled + 0.01,
            "{bundle:?}: the longest step {longest} s is not above b·2^d = {doubled} s"
        );
        println!("{bundle:?}: longest step {longest} s, b·2^d {doubled} s");
        drop(hdf);
        std::fs::remove_file(&out).expect("remove the test output");
        // Exit 4 leaves the omitted-outputs record beside the output; take it away too.
        let record = omitted_record(&out);
        if record.exists() {
            std::fs::remove_file(&record).expect("remove the omitted-outputs record");
        }
    }
}
