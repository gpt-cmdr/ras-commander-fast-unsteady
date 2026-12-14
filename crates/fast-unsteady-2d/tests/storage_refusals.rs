//! Storage-area shapes that no route accounts for, and must keep refusing.
//!
//! The dispatcher refuses `geometry.storage_areas` for a plan unless the built route sets
//! `accounts_storage_areas` (`fast-unsteady-cli/src/dispatch.rs`). These tests pin that flag per
//! shape: a route must not claim a pool it does not model. The direct 1D/2D interface route sets
//! the flag, together with `accounts_structures`, only for the shape its reader accepts; every
//! other storage-area form keeps its refusal, and this file is the guard.
//!
//! The cases are a tab-separated manifest (`FAST_UNSTEADY_STORAGE_REFUSAL_CASES`, one
//! `expect<TAB>shape<TAB>plan HDF` row per case, `#` starts a comment). No project data is in the
//! repository; without the variable every test skips. `expect` is `refused` (the route must not
//! account for the storage areas, or refuse the plan) or `accounted` (a control that the
//! reader does admit: it shows that the check can see a `true`).
//!
//! Shapes the manifest carries (a row is one plan that `Bundle::open` can read: it needs its `.b##`
//! and `.x##` sidecars; give each shape a name):
//! - `mesh_to_pool_link`: a coupled plan with a 2D flow area joined to a pool by an SA/2D connection.
//! - `coupled_pools_with_laterals`: a coupled plan whose pools receive 1D lateral structures (the
//!   shape a route that models lateral inflow into a pool will cover; its row flips to `accounted`
//!   in that change).
//! - `coupled_pool_other`: other coupled plans with storage areas that no route models.
//! - `accounted_gated_connection`: the control, a 2D-only plan with one pool and one gated
//!   connection (`expect = accounted`).
//!
//! Shapes with no readable plan in the corpus, so not carried: a 2D-only plan with several pools or a
//! pool that no connection reaches (the corpus plans of that shape are original model downloads
//! without sidecars), and a coupled plan whose pool has no lateral or is joined by a gated
//! connection to a pool or to the reach. Add a row when such a plan exists.

use fast_unsteady_2d::route::admission::{BuildOptions, Gate, GateSet};
use fast_unsteady_2d::route::{self, Route};
use fast_unsteady_bundle::Bundle;
use std::path::PathBuf;

struct Case {
    expect: String,
    shape: String,
    plan: PathBuf,
}

fn cases() -> Option<Vec<Case>> {
    let path = std::env::var_os("FAST_UNSTEADY_STORAGE_REFUSAL_CASES").map(PathBuf::from)?;
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read the case manifest {}: {e}", path.display()));
    let cases: Vec<Case> = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            assert!(
                f.len() >= 3 && matches!(f[0], "refused" | "accounted"),
                "manifest row must be `refused|accounted<TAB>shape<TAB>plan`: {l:?}"
            );
            Case {
                expect: f[0].to_owned(),
                shape: f[1].to_owned(),
                plan: PathBuf::from(f[2]),
            }
        })
        .collect();
    assert!(
        !cases.is_empty(),
        "the case manifest {} has no rows",
        path.display()
    );
    Some(cases)
}

/// Every gate on: a gate waives a refusal in the dispatcher and selects a route here, but it never
/// makes a route account for a pool it does not model.
fn every_gate() -> BuildOptions {
    BuildOptions {
        gates: Gate::ALL
            .into_iter()
            .fold(GateSet::default(), GateSet::with),
        ..BuildOptions::default()
    }
}

/// The outcome of building a case: a refusal key, or the route's accounting.
fn build(case: &Case, options: &BuildOptions) -> Result<Route, &'static str> {
    let bundle = Bundle::open(&case.plan, None)
        .unwrap_or_else(|e| panic!("{}: cannot open the plan: {e}", case.shape));
    match route::build_with(&bundle, options)
        .unwrap_or_else(|e| panic!("{}: the route build failed: {e}", case.shape))
    {
        Ok(route) => Ok(route),
        Err(refusal) => Err(refusal.key),
    }
}

#[test]
#[ignore = "needs FAST_UNSTEADY_STORAGE_REFUSAL_CASES (a manifest of retained storage-area cases)"]
fn storage_shapes_stay_refused_by_default() {
    let Some(cases) = cases() else {
        eprintln!("skipping the storage-area refusals: set FAST_UNSTEADY_STORAGE_REFUSAL_CASES");
        return;
    };
    for case in cases.iter().filter(|c| c.expect == "refused") {
        match build(case, &BuildOptions::default()) {
            Ok(route) => {
                eprintln!(
                    "{}: engine {:?}, accounts storage areas {}, structures {}",
                    case.shape,
                    route.engine,
                    route.accounts_storage_areas,
                    route.accounts_structures
                );
                assert!(
                    !route.accounts_storage_areas,
                    "{}: the {:?} route accounts for storage areas it does not model",
                    case.shape, route.engine
                );
            }
            Err(key) => eprintln!("{}: refused as {key}", case.shape),
        }
    }
}

#[test]
#[ignore = "needs FAST_UNSTEADY_STORAGE_REFUSAL_CASES (a manifest of retained storage-area cases)"]
fn opting_in_to_every_gate_does_not_admit_a_pool() {
    let Some(cases) = cases() else {
        eprintln!("skipping the storage-area gate check: set FAST_UNSTEADY_STORAGE_REFUSAL_CASES");
        return;
    };
    for case in cases.iter().filter(|c| c.expect == "refused") {
        match build(case, &every_gate()) {
            Ok(route) => assert!(
                !route.accounts_storage_areas,
                "{}: opting in to every gate made the {:?} route account for storage areas",
                case.shape, route.engine
            ),
            Err(key) => eprintln!("{} with every gate: refused as {key}", case.shape),
        }
    }
}

#[test]
#[ignore = "needs FAST_UNSTEADY_STORAGE_REFUSAL_CASES (a manifest of retained storage-area cases)"]
fn the_control_shape_is_accounted() {
    let Some(cases) = cases() else {
        eprintln!("skipping the storage-area control: set FAST_UNSTEADY_STORAGE_REFUSAL_CASES");
        return;
    };
    let controls: Vec<_> = cases.iter().filter(|c| c.expect == "accounted").collect();
    if controls.is_empty() {
        eprintln!("the manifest has no `accounted` control row");
        return;
    }
    for case in controls {
        let route = build(case, &BuildOptions::default())
            .unwrap_or_else(|key| panic!("{}: the control is refused as {key}", case.shape));
        assert!(
            route.accounts_storage_areas,
            "{}: the control no longer accounts for its pool",
            case.shape
        );
    }
}
