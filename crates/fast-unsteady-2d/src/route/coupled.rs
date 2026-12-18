//! The one-reach-plus-one-mesh coupled route (1D finite difference to 2D diffusion wave by lateral
//! structures). `build_with` calls [`route`] for every plan with 1D reaches that no other route
//! takes. Slot BM owns this file: bridge admission (`Gate::CoupledBridges`) and the structure
//! accounting for bridges go here.

use super::admission::RouteCounts;
use super::{Engine, Refusal, Route, model_rejection};
use crate::model::LateralCoupledModel;
use crate::model::fv_lateral::FvLateralModel;
use fast_unsteady_bundle::Bundle;

/// Build the coupled route for a plan with `structures` rows in `Geometry/Structures`. A model
/// the reader rejects is a `route.model_rejected` refusal.
pub(super) fn route(bundle: &Bundle, structures: u64) -> Result<Result<Route, Refusal>, String> {
    Ok(build(
        LateralCoupledModel::read(bundle),
        Engine::CoupledDiffusionWave,
        structures,
    ))
}

pub(super) fn swe_route(bundle: &Bundle, structures: u64) -> Result<Route, Refusal> {
    build(
        LateralCoupledModel::read_swe(bundle),
        Engine::CoupledSweElm,
        structures,
    )
}

fn build(
    model: Result<LateralCoupledModel, String>,
    engine: Engine,
    structures: u64,
) -> Result<Route, Refusal> {
    let model = match model {
        Ok(m) => m,
        Err(e) => return Err(model_rejection(engine, e)),
    };
    let laterals = model.river.mesh_laterals.len() as u64;
    Ok(Route {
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
    })
}

/// Build the opt-in FV lateral route only after all of its structures have been validated.
pub(super) fn fv_route(
    bundle: &Bundle,
    structures: u64,
    storage: u64,
) -> Result<Result<Route, Refusal>, String> {
    let engine = Engine::CoupledFv1dDiffusionWave;
    let model = match read_fv_model(bundle, structures, storage) {
        Ok(model) => model,
        Err(error) => return Ok(Err(model_rejection(engine, error))),
    };
    let laterals = model.lateral_count();
    Ok(Ok(Route {
        engine,
        accounts_structures: true,
        accounts_storage_areas: false,
        accounts_lateral_inflows: false,
        accounts_calibration_regions: false,
        accounts_breach: false,
        counts: RouteCounts {
            laterals,
            ..RouteCounts::default()
        },
        detail: format!(
            "one finite-volume reach and one diffusion-wave area linked by {laterals} lateral structure(s)"
        ),
    }))
}

pub(super) fn read_fv_model(
    bundle: &Bundle,
    structures: u64,
    storage: u64,
) -> Result<FvLateralModel, String> {
    let equations = super::texts(bundle.summary.plan_parameters.get("2D Equation Set"));
    if storage != 0
        || equations.as_slice() != ["Diffusion Wave"]
        || super::direct::refusal(bundle)?.is_some()
        || super::calibration_regions(bundle)? != 0
    {
        return Err("FV lateral exchange requires one diffusion-wave mesh with no storage, direct reach ends, or calibration regions".into());
    }
    FvLateralModel::read(bundle, structures)
}
