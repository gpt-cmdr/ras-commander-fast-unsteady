//! Reader contracts for geometry-completed native DW connections.

use fast_unsteady_2d::model::Model;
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
