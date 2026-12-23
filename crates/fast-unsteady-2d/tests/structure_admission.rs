//! Reader contracts for geometry-completed native DW connections.

use fast_unsteady_2d::model::Model;
use fast_unsteady_2d::{route, same_mesh};
use fast_unsteady_bundle::Bundle;
use std::path::PathBuf;

#[test]
fn retained_bald_eagle_mesh_link_gates() {
    let Some(cases) = std::env::var_os("FAST_UNSTEADY_BE_MESH_LINK_CASES").map(PathBuf::from)
    else {
        eprintln!("skipping mesh-link reader cases: set FAST_UNSTEADY_BE_MESH_LINK_CASES");
        return;
    };
    // p03 (Sayers Dam, no breach) has the gated form that runs by default: the reader builds it
    // and the route precheck does not refuse its connection. The stock plan's calibration-region
    // output is written by the diffusion-wave route.
    let p03 = Bundle::open(&cases.join("BE03/pre/BaldEagleDamBrk.p03.tmp.hdf"), None).unwrap();
    assert_eq!(Model::read(&p03).unwrap().same_mesh_count(), 1);
    let refused: Vec<_> = route::precheck(&p03)
        .unwrap()
        .into_iter()
        .filter(|r| r.key == same_mesh::REFUSAL_KEY || r.key == same_mesh::UNQUALIFIED_KEY)
        .map(|r| (r.key, r.detail))
        .collect();
    assert!(refused.is_empty(), "p03: {refused:?}");
    assert_eq!(
        same_mesh::admitted_by_default(&p03).unwrap(),
        ["Sayers Dam"]
    );
    // The p04 levees use a rating-curve family, outside the experimental form: the route precheck
    // refuses each by name before any model build, and the model reader refuses the plan.
    let names = ["Lower Levee", "Middle Levee", "Upper Levee"];
    let p04 = Bundle::open(&cases.join("BE04/pre/BaldEagleDamBrk.p04.tmp.hdf"), None).unwrap();
    assert_eq!(p04.summary.cross_sections, 0, "p04 placeholder reach");
    assert!(Model::read(&p04).is_err());
    let refused: Vec<_> = route::precheck(&p04)
        .unwrap()
        .into_iter()
        .filter(|r| r.key == same_mesh::REFUSAL_KEY)
        .map(|r| r.detail)
        .collect();
    assert_eq!(
        refused,
        names.map(|name| format!("{name} (same-mesh in BaldEagleCr): rating-curve family"))
    );
}

/// The derived BaldEagle p03 (breach disabled, design C fixture) is in the gated same-mesh form:
/// ogee crest with 2D overflow and one sluice gate group. The reader builds it and the route
/// precheck admits it by default.
#[test]
fn derived_bald_eagle_p03_runs_by_default() {
    let Some(path) = std::env::var_os("FAST_UNSTEADY_BE_P03_SAME_MESH").map(PathBuf::from) else {
        eprintln!("skipping the p03 same-mesh scope case: set FAST_UNSTEADY_BE_P03_SAME_MESH");
        return;
    };
    let bundle = Bundle::open(&path, None).unwrap();
    assert!(same_mesh::classify(&bundle).unwrap().is_empty());
    assert_eq!(same_mesh::admitted_by_default(&bundle).unwrap().len(), 1);
    let keys: Vec<_> = route::precheck(&bundle)
        .unwrap()
        .into_iter()
        .map(|r| r.key)
        .filter(|key| *key == same_mesh::REFUSAL_KEY || *key == same_mesh::UNQUALIFIED_KEY)
        .collect();
    assert!(keys.is_empty(), "{keys:?}");
    assert_eq!(Model::read(&bundle).unwrap().same_mesh_count(), 1);
}

/// BaldEagle p18 joins two 2D areas by the qualified Dam form; the default reader admits it.
#[test]
fn retained_bald_eagle_dam_form_is_admitted() {
    let Some(cases) = std::env::var_os("FAST_UNSTEADY_BE_MESH_LINK_CASES").map(PathBuf::from)
    else {
        eprintln!("skipping the Dam reader case: set FAST_UNSTEADY_BE_MESH_LINK_CASES");
        return;
    };
    let bundle = Bundle::open(&cases.join("BE18/pre/BaldEagleDamBrk.p18.tmp.hdf"), None).unwrap();
    Model::read(&bundle).unwrap();
}
