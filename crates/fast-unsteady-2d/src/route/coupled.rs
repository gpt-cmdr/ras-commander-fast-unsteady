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
pub(super) fn route(
    bundle: &Bundle,
    structures: u64,
    allow_breach: bool,
) -> Result<Result<Route, Refusal>, String> {
    let model = match LateralCoupledModel::read_with_breach(bundle, allow_breach) {
        Ok(model) => model,
        Err(error) => {
            return Ok(Err(model_rejection(Engine::CoupledDiffusionWave, error)));
        }
    };
    if model.area_count() == 1 && model.river.pool_count() == 0 {
        return Ok(build(Ok(model), Engine::CoupledDiffusionWave, structures));
    }
    let storage = super::rows(bundle, super::STORAGE)?;
    Ok(Ok(multi_area(&model, structures, storage)))
}

/// The lateral-coupled route over several areas or with pools: the mesh laterals, the pool
/// laterals and the rated bridges are the structure rows, and the FD pools the storage areas.
/// Reachable only through [`super::admission::Gate::CoupledMultipleAreas`].
fn multi_area(model: &LateralCoupledModel, structures: u64, storage: u64) -> Route {
    let mesh_laterals = model.river.mesh_laterals.len() as u64;
    let (pool_laterals, bridges, pools) = model.river.direct_shape();
    let counts = RouteCounts {
        laterals: mesh_laterals + pool_laterals,
        bridges,
        ..RouteCounts::default()
    };
    Route {
        engine: Engine::CoupledDiffusionWave,
        accounts_structures: counts.balances(structures),
        accounts_storage_areas: pools == storage,
        // The FD model reads every sidecar lateral inflow (reach and pool) or rejects the plan.
        accounts_lateral_inflows: true,
        accounts_calibration_regions: false,
        accounts_breach: false,
        counts,
        detail: format!(
            "one reach and {} 2D flow area(s) linked by {mesh_laterals} lateral structure(s); {pool_laterals} lateral weir(s) into {pools} pool(s) and {bridges} bridge(s) on the reach",
            model.area_count()
        ),
    }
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
        accounts_breach: model.has_breach(),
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
