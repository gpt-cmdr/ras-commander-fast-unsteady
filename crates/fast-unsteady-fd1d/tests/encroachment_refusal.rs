//! The 1D library reader refuses encroachment inputs without the CLI's capability report.
//!
//! `FAST_UNSTEADY_UE_P03_BUNDLE` names the pre-solve `UnsteadyEncroachment.p03.tmp.hdf`.

use std::path::PathBuf;

use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::model::Model;

#[test]
#[ignore = "requires the retained UnsteadyEncroachment p03 pre-solve bundle"]
fn model_read_refuses_the_encroached_plan() {
    let path = PathBuf::from(
        std::env::var_os("FAST_UNSTEADY_UE_P03_BUNDLE")
            .expect("set FAST_UNSTEADY_UE_P03_BUNDLE to the p03 tmp.hdf"),
    );
    let bundle = Bundle::open(&path, None).expect("open the p03 bundle");
    let Err(refusal) = Model::from_bundle(&bundle, None) else {
        panic!("an encroached plan must not build a model");
    };
    assert!(!refusal.invalid, "{refusal}");
    assert_eq!(refusal.feature, "plan.encroachments", "{refusal}");
}
