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
    // p03 (Sayers Dam, no breach) fits the experimental form: the reader builds it, and the route
    // precheck refuses its connection under the opt-in key. The stock
    // plan's other refusals (curve-number infiltration without rain, percent impervious) belong
    // to other gates, and its calibration-region output is refused by the CLI capability layer.
    let p03 = Bundle::open(&cases.join("BE03/pre/BaldEagleDamBrk.p03.tmp.hdf"), None).unwrap();
    assert_eq!(Model::read(&p03).unwrap().same_mesh_count(), 1);
    let refused: Vec<_> = route::precheck(&p03)
        .unwrap()
        .into_iter()
        .filter(|r| r.key == same_mesh::REFUSAL_KEY || r.key == same_mesh::UNQUALIFIED_KEY)
        .map(|r| (r.key, r.detail))
        .collect();
    assert_eq!(
        refused,
        [(same_mesh::UNQUALIFIED_KEY, "Sayers Dam (same-mesh in BaldEagleCr): experimental routing requires --allow-unqualified-feature geometry.same_mesh_experimental".to_string())],
        "p03"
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

/// The derived BaldEagle p03 (breach disabled, design C fixture) is in the experimental same-mesh
/// form: ogee crest with 2D overflow and one sluice gate group. The reader builds it; the route
/// precheck refuses it under the opt-in key (`--allow-unqualified-feature`).
#[test]
fn derived_bald_eagle_p03_fits_the_experimental_same_mesh_form() {
    let Some(path) = std::env::var_os("FAST_UNSTEADY_BE_P03_SAME_MESH").map(PathBuf::from) else {
        eprintln!("skipping the p03 same-mesh scope case: set FAST_UNSTEADY_BE_P03_SAME_MESH");
        return;
    };
    let bundle = Bundle::open(&path, None).unwrap();
    let classified = same_mesh::classify(&bundle).unwrap();
    assert_eq!(classified.len(), 1);
    assert!(classified[0].is_qualified(), "{:?}", classified[0]);
    // Its connection is refused under the opt-in key only. The plan's curve-number infiltration
    // without rain and its percent-impervious layer are refused by their own gates.
    let keys: Vec<_> = route::precheck(&bundle)
        .unwrap()
        .into_iter()
        .map(|r| r.key)
        .filter(|key| *key == same_mesh::REFUSAL_KEY || *key == same_mesh::UNQUALIFIED_KEY)
        .collect();
    assert_eq!(keys, [same_mesh::UNQUALIFIED_KEY]);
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
