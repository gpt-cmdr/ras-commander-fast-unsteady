//! The one-reach-plus-one-mesh coupled route (1D finite difference to 2D diffusion wave by lateral
//! structures). `build_with` calls [`route`] for every plan with 1D reaches that no other route
//! takes. Slot BM owns this file: bridge admission (`Gate::CoupledBridges`) and the structure
//! accounting for bridges go here.

use super::admission::RouteCounts;
use super::{Engine, Refusal, Route, model_rejection};
use crate::model::LateralCoupledModel;
use fast_unsteady_bundle::Bundle;

/// Build the coupled route for a plan with `structures` rows in `Geometry/Structures`. A model
/// the reader rejects is a `route.model_rejected` refusal.
pub(super) fn route(bundle: &Bundle, structures: u64) -> Result<Result<Route, Refusal>, String> {
    let engine = Engine::CoupledDiffusionWave;
    let model = match LateralCoupledModel::read(bundle) {
        Ok(m) => m,
        Err(e) => return Ok(Err(model_rejection(engine, e))),
    };
    let laterals = model.river.mesh_laterals.len() as u64;
    Ok(Ok(Route {
        engine,
        accounts_structures: laterals == structures,
        accounts_storage_areas: false,
        accounts_lateral_inflows: false,
        accounts_calibration_regions: engine.writes_calibration_regions(),
        accounts_breach: false,
        counts: RouteCounts {
            laterals,
            ..RouteCounts::default()
        },
        detail: format!("one reach and one 2D flow area linked by {laterals} lateral structure(s)"),
    }))
}
