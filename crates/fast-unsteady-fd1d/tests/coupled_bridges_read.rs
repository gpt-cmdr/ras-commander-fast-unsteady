//! The lateral-coupled reader accepts a reach whose structures are river bridges and mesh laterals.
//!
//! `FAST_UNSTEADY_COUPLED_BRIDGES` names the pre-solve `.tmp.hdf` of a plan with one reach, rated river
//! bridges and one 2D area joined by laterals only. Optional
//! `FAST_UNSTEADY_COUPLED_BRIDGES_COUNTS` is `bridges,laterals`; the default `8,4` applies only
//! when it is unset, and a set value that cannot be read fails the test.

use std::path::PathBuf;

use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::model::Model;
use fast_unsteady_results::CrossingKind;

/// `bridges,laterals` from `FAST_UNSTEADY_COUPLED_BRIDGES_COUNTS`. Only an unset variable gives the
/// default `8,4`; a value that is set but is not two comma-separated counts fails the test.
fn expected_counts() -> (usize, usize) {
    const NAME: &str = "FAST_UNSTEADY_COUPLED_BRIDGES_COUNTS";
    let Some(raw) = std::env::var_os(NAME) else {
        return (8, 4);
    };
    let text = raw
        .into_string()
        .unwrap_or_else(|raw| panic!("{NAME} is not valid text: {raw:?}"));
    let count = |part: &str| {
        part.trim()
            .parse::<usize>()
            .unwrap_or_else(|_| panic!("{NAME}={text:?} must be `bridges,laterals`"))
    };
    match text.split_once(',') {
        Some((bridges, laterals)) => (count(bridges), count(laterals)),
        None => panic!("{NAME}={text:?} must be `bridges,laterals`"),
    }
}

#[test]
#[ignore = "requires the bridge-and-lateral pre-solve bundle (FAST_UNSTEADY_COUPLED_BRIDGES)"]
fn coupled_reader_builds_bridges_beside_laterals() {
    let path = PathBuf::from(
        std::env::var_os("FAST_UNSTEADY_COUPLED_BRIDGES")
            .expect("set FAST_UNSTEADY_COUPLED_BRIDGES to the pre-solve tmp.hdf"),
    );
    let (bridges, laterals) = expected_counts();
    let bundle = Bundle::open(&path, None).expect("open the pre-solve bundle");
    let model = Model::from_coupled_bundle(&bundle).unwrap_or_else(|refusal| panic!("{refusal}"));
    let crossings = model.crossing_nodes();
    assert_eq!(model.fd_bridge_count() as usize, bridges);
    assert_eq!(crossings.len(), bridges);
    assert!(crossings.iter().all(|c| c.kind == CrossingKind::Bridge));
    assert!(crossings.windows(2).all(|pair| pair[0].node < pair[1].node));
    assert_eq!(model.mesh_laterals.len(), laterals);
    // A bridge's schematic node is not a lateral's.
    for weir in &model.mesh_laterals {
        assert!(
            crossings.iter().all(|c| c.node != weir.node),
            "{}",
            weir.name
        );
    }
}
