//! Courant stepping with a connection the Courant loop does not step.
//!
//! `Model::run_native_courant` steps no two-mesh link, storage-area connection or same-mesh
//! link. A one-area plan with Courant stepping and a same-mesh link, admitted through the legacy
//! opt-ins, used to pass `capabilities` and then solve with no connection output. The route now
//! refuses it with the Courant loop's own text, so both commands give one keyed verdict and
//! `solve` writes nothing.
//!
//! The check needs retained compiled bundles, so it is opt-in.
//! `FAST_UNSTEADY_COURANT_CONNECTION_BUNDLES` lists, with the platform path-list separator,
//! Courant plans with a two-mesh, same-mesh or storage-area connection whose other refusals the
//! four legacy opt-ins waive. `FAST_UNSTEADY_BIN` names the CLI to run, so the test runs away
//! from the build folder. The one real plan so far is a compiled BaldEagleDamBrk p18 with
//! Courant stepping (two meshes joined by the Dam connection); the same-mesh and storage-area
//! forms have no real plan behind them yet.

use serde_json::Value;
use std::path::Path;
use std::process::{Command, Output};

const OPT_INS: [&str; 4] = [
    "event.2d_rainfall",
    "plan.2d_adaptive_time_step",
    "plan.breach",
    "geometry.same_mesh_experimental",
];
const KEY: &str = "route.model_rejected";
const TEXT: &str = "Courant stepping is qualified for 2D-only plans without connections";

fn run(command: &str, bundle: &Path, out: Option<&Path>) -> Output {
    let bin = std::env::var_os("FAST_UNSTEADY_BIN")
        .expect("set FAST_UNSTEADY_BIN to the fast-unsteady CLI");
    let mut cli = Command::new(bin);
    cli.arg(command).arg(bundle);
    if let Some(out) = out {
        cli.arg("--out").arg(out);
    }
    for key in OPT_INS {
        cli.args(["--allow-unqualified-feature", key]);
    }
    cli.output().expect("start fast-unsteady")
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

/// The refusal entries, sorted: those with `support` "refused" (capabilities) or the
/// `refusals` list (solve), as key and detail.
fn refused(entries: &Value) -> Vec<(String, String)> {
    let mut refused: Vec<_> = entries
        .as_array()
        .expect("a list of entries")
        .iter()
        .filter(|e| e.get("support").is_none_or(|s| s == "refused"))
        .map(|e| {
            (
                e["key"].as_str().expect("a refusal key").to_owned(),
                e["detail"].as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect();
    refused.sort();
    refused
}

fn keys(refused: &[(String, String)]) -> Vec<&str> {
    refused.iter().map(|(key, _)| key.as_str()).collect()
}

/// The detail of the route's refusal, which must be the one refusal with that key.
fn route_detail<'a>(refused: &'a [(String, String)], bundle: &Path) -> &'a str {
    let route: Vec<_> = refused.iter().filter(|(key, _)| key == KEY).collect();
    assert_eq!(route.len(), 1, "{bundle:?}: {refused:?}");
    assert!(route[0].1.contains(TEXT), "{bundle:?}: {}", route[0].1);
    &route[0].1
}

#[test]
#[ignore = "requires retained compiled bundles: set FAST_UNSTEADY_COURANT_CONNECTION_BUNDLES and FAST_UNSTEADY_BIN"]
fn courant_plans_with_connections_are_refused_by_both_commands() {
    let list = std::env::var_os("FAST_UNSTEADY_COURANT_CONNECTION_BUNDLES")
        .expect("set FAST_UNSTEADY_COURANT_CONNECTION_BUNDLES to the compiled bundles");
    let bundles: Vec<_> = std::env::split_paths(&list).collect();
    assert!(!bundles.is_empty(), "no bundle listed");
    for (index, bundle) in bundles.iter().enumerate() {
        let capabilities = run("capabilities", bundle, None);
        assert_eq!(capabilities.status.code(), Some(3), "{bundle:?}");
        // The structure keys a built route would account for stay refused beside the route's.
        let caps = refused(&json(&capabilities)["features"]);
        let detail = route_detail(&caps, bundle);

        let out = std::env::temp_dir().join(format!(
            "fast-unsteady-courant-connection-{}-{index}.hdf",
            std::process::id()
        ));
        assert!(!out.exists());
        let solve = run("solve", bundle, Some(&out));
        assert!(!out.exists(), "{bundle:?}: a refused solve wrote output");
        assert_eq!(solve.status.code(), Some(3), "{bundle:?}");
        let solved = json(&solve);
        assert_eq!(solved["output_written"], false, "{bundle:?}");
        let solve_refusals = refused(&solved["refusals"]);
        assert_eq!(keys(&solve_refusals), keys(&caps), "{bundle:?}");
        assert_eq!(route_detail(&solve_refusals, bundle), detail, "{bundle:?}");
        println!("{bundle:?}: {detail}");
    }
}
