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
    for (plan, route, names) in [
        ("03", "same-mesh", &["Sayers Dam"][..]),
        (
            "04",
            "same-mesh",
            &["Lower Levee", "Middle Levee", "Upper Levee"][..],
        ),
    ] {
        let bundle = Bundle::open(
            &cases
                .join(format!("BE{plan}/pre"))
                .join(format!("BaldEagleDamBrk.p{plan}.tmp.hdf")),
            None,
        )
        .unwrap();
        assert_eq!(
            bundle.summary.cross_sections, 0,
            "p{plan} placeholder reach"
        );
        let error = Model::read(&bundle).unwrap_err();
        assert!(
            error.starts_with(&format!("DW {route} connection routing is unsupported")),
            "p{plan} reached the wrong reader gate: {error}"
        );
        for name in names {
            assert!(error.contains(name), "p{plan} missing {name}: {error}");
        }
        // The route precheck refuses each same-mesh connection by name before any model build.
        let refused: Vec<_> = route::precheck(&bundle)
            .unwrap()
            .into_iter()
            .filter(|r| r.key == same_mesh::REFUSAL_KEY)
            .map(|r| r.detail)
            .collect();
        assert_eq!(refused.len(), names.len(), "p{plan}: {refused:?}");
        for (name, detail) in names.iter().zip(&refused) {
            assert!(
                detail.starts_with(&format!("{name} (same-mesh in BaldEagleCr): ")),
                "p{plan}: {detail}"
            );
        }
    }
}

/// The derived BaldEagle p03 (breach disabled) is in the qualified same-mesh
/// form: ogee crest with 2D overflow and one sluice gate group. Until it is qualified it is
/// refused as pending admission.
#[test]
fn derived_bald_eagle_p03_is_the_qualified_same_mesh_form() {
    let Some(path) = std::env::var_os("FAST_UNSTEADY_BE_P03_SAME_MESH").map(PathBuf::from) else {
        eprintln!("skipping the p03 same-mesh scope case: set FAST_UNSTEADY_BE_P03_SAME_MESH");
        return;
    };
    let bundle = Bundle::open(&path, None).unwrap();
    let classified = same_mesh::classify(&bundle).unwrap();
    assert_eq!(classified.len(), 1);
    assert!(classified[0].is_qualified(), "{:?}", classified[0]);
    let refused: Vec<_> = route::precheck(&bundle)
        .unwrap()
        .into_iter()
        .filter(|r| r.key == same_mesh::REFUSAL_KEY)
        .map(|r| r.detail)
        .collect();
    if same_mesh::QUALIFIED_FORM_ADMITTED {
        assert!(refused.is_empty(), "{refused:?}");
    } else {
        assert_eq!(
            refused,
            [
                "Sayers Dam (same-mesh in BaldEagleCr): qualified weir form; admission is pending qualification"
            ]
        );
    }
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
