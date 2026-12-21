//! The 1D library reader admits an encroached river plan: the plan group together with the
//! property tables the preprocessor rebuilt. Either marker alone is refused
//! (`fast-unsteady-bundle`, `capability::tests::admitting_needs_both_markers`).
//!
//! `FAST_UNSTEADY_UE_P03_BUNDLE` names the pre-solve `UnsteadyEncroachment.p03.tmp.hdf`.

use std::path::PathBuf;

use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::model::Model;

#[test]
#[ignore = "requires the retained UnsteadyEncroachment p03 pre-solve bundle"]
fn model_read_admits_the_encroached_river_plan() {
    let path = PathBuf::from(
        std::env::var_os("FAST_UNSTEADY_UE_P03_BUNDLE")
            .expect("set FAST_UNSTEADY_UE_P03_BUNDLE to the p03 tmp.hdf"),
    );
    let bundle = Bundle::open(&path, None).expect("open the p03 bundle");
    if let Err(refusal) = Model::from_bundle(&bundle, None) {
        panic!("{refusal}");
    }
}
