//! The direct 1D/2D interface route: a reach end attached to a 2D flow area's perimeter faces
//! without lateral structures into the mesh.
//!
//! The route is behind [`Gate::DirectInterface`]: [`refusal`] refuses an attached plan under
//! `geometry.direct_1d_2d_interface` and tags the refusal with the gate, so the plan is refused by
//! default and runs only when the caller opts in. [`route`] builds the route for an opted-in plan
//! and [`solve`] runs it. A plan the reader rejects (a real warm-up, a restart start, an
//! encroachment, a second reach or area, rain, Courant stepping) gets a typed
//! `route.model_rejected` refusal and never a run on another engine.
//!
//! The route reports `unqualified` until native evidence exists: it has no accuracy-tier row.
//! Nothing here changes a result: the numerics are in `model/direct*` and `forcing.rs`.

use super::admission::{Gate, RouteCounts};
use super::{Engine, Refusal, Route, STORAGE, STRUCTURES, model_rejection, refusal_gated, rows};
use crate::model::direct::{DirectShape, DirectUpstreamModel};
use fast_unsteady_bundle::Bundle;

/// The refusal for a plan with a direct reach-end attachment to a 2D flow area, or `None` when
/// the plan has none.
pub(super) fn refusal(bundle: &Bundle) -> Result<Option<Refusal>, String> {
    Ok(crate::model::direct::refusal(&bundle.h5)?.map(|detail| {
        refusal_gated(
            crate::model::direct::KEY,
            detail,
            "P4",
            Gate::DirectInterface,
        )
    }))
}

/// Whether the plan is one reach whose downstream end drains into a 2D flow area, and nothing else
/// is attached to an area.
pub fn drains_into_area(bundle: &Bundle) -> Result<bool, String> {
    Ok(crate::model::direct::refusal(&bundle.h5)?.is_some()
        && crate::model::direct::attached_end(&bundle.h5) == Ok("downstream"))
}

/// What the route's model accounts for, from the 1D shape the reader accepted and the rows of
/// the bundle's structure and storage-area tables.
#[derive(Debug, PartialEq, Eq)]
struct Accounting {
    /// Every `Geometry/Structures` row is a lateral weir or a bridge of the model.
    structures: bool,
    /// Every `Geometry/Storage Areas` row is a pool of the model.
    storage_areas: bool,
    counts: RouteCounts,
}

/// Both accounting flags are set together here: a pool cannot be admitted without the lateral
/// weirs that feed it (the reader enforces that), and a structure row the model does not
/// represent leaves the structure refusal in place. `RouteCounts::pools` stays zero: it counts
/// the gated storage connection of the two-area route, which this route does not have; a pool
/// here is reached through lateral weirs and is accounted by its own flag.
fn accounting(shape: DirectShape, structure_rows: u64, storage_rows: u64) -> Accounting {
    let counts = RouteCounts {
        laterals: shape.laterals,
        bridges: shape.bridges,
        ..RouteCounts::default()
    };
    Accounting {
        structures: counts.balances(structure_rows),
        storage_areas: shape.pools == storage_rows,
        counts,
    }
}

/// Build the direct-interface route for a plan that opted in to [`Gate::DirectInterface`]. A
/// bundle the reader rejects is a `route.model_rejected` refusal.
pub(super) fn route(bundle: &Bundle) -> Result<Result<Route, Refusal>, String> {
    let engine = Engine::DirectCoupledDiffusionWave;
    let model = match DirectUpstreamModel::read(bundle) {
        Ok(model) => model,
        Err(error) => return Ok(Err(model_rejection(engine, error))),
    };
    let shape = model.shape();
    let accounted = accounting(shape, rows(bundle, STRUCTURES)?, rows(bundle, STORAGE)?);
    Ok(Ok(Route {
        engine,
        accounts_structures: accounted.structures,
        accounts_storage_areas: accounted.storage_areas,
        // Every sidecar lateral inflow is either a storage-area inflow or a reach lateral inflow
        // and the model reads both (`fd1d model.rs` splits them with `partition`); one it cannot
        // bind is an error of the read above, which is a `route.model_rejected` refusal.
        accounts_lateral_inflows: true,
        accounts_calibration_regions: engine.writes_calibration_regions(),
        accounts_breach: false,
        counts: accounted.counts,
        detail: format!(
            "the {} reach end attached to a 2D flow area by {} perimeter face(s); {} lateral weir(s), {} bridge(s) and {} pool(s) on the reach{}",
            if model.is_downstream() {
                "downstream"
            } else {
                "upstream"
            },
            shape.faces,
            shape.laterals,
            shape.bridges,
            shape.pools,
            if model.native_handover() {
                ""
            } else {
                "; binary32 stage handover off (the earlier accumulator rule)"
            }
        ),
    }))
}

/// Run the direct-interface route with one diffusion-wave worker, as the qualification runs do.
#[cfg(any(feature = "faer", feature = "mkl-link"))]
pub(super) fn solve(
    bundle: &Bundle,
    backend: super::Backend,
    dw_opt_ins: crate::dw::DwOptIns,
    stop_after: Option<f64>,
) -> Result<super::Solved, String> {
    let (make, name) = super::dw_solver(backend)?;
    let mut model = DirectUpstreamModel::read(bundle)?;
    let (start, end, step) = model.window();
    let stop_end = stop_after
        .map(|hours| crate::bench_window::capped_end_step_aligned(start, end, step, hours))
        .transpose()?;
    model.set_dw_opt_ins(dw_opt_ins);
    model.settle_downstream_start(bundle, make, 1)?;
    if let Some(cap_end) = stop_end {
        model.cap_window(bundle, cap_end)?;
    }
    let started = std::time::Instant::now();
    let output = model.run(make, 1)?;
    let seconds = started.elapsed().as_secs_f64();
    let tree = model.result_tree_through(bundle, &output, seconds, stop_end)?;
    let mut unqualified_used = Vec::new();
    if stop_after.is_some() {
        unqualified_used.push(crate::bench_window::TRUNCATED_WINDOW_KEY);
    }
    Ok(super::Solved {
        tree,
        restart_output: None,
        run_s: seconds,
        linear_solver: name,
        corrections: Vec::new(),
        warnings: super::line_stage_warnings(&output.mesh.areas),
        assumption_switches: Vec::new(),
        same_mesh_cap_rows: None,
        unqualified_used,
        truncated_hours: stop_after,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(laterals: u64, bridges: u64, pools: u64) -> DirectShape {
        DirectShape {
            laterals,
            bridges,
            pools,
            faces: 33,
        }
    }

    /// The BE17b shape: seven lateral weirs and six bridges are the thirteen structure rows, and
    /// the two pools are the two storage-area rows.
    #[test]
    fn be17b_shape_is_accounted() {
        let accounted = accounting(shape(7, 6, 2), 13, 2);
        assert!(accounted.structures && accounted.storage_areas);
        assert_eq!(accounted.counts.structures(), 13);
    }

    /// BE17Interface: the laterals and pools are deleted, the six bridges stay.
    #[test]
    fn interface_shape_without_pools_is_accounted() {
        let accounted = accounting(shape(0, 6, 0), 6, 0);
        assert!(accounted.structures && accounted.storage_areas);
    }

    /// A structure row the model does not represent keeps the structure refusal; a storage
    /// area the model does not hold keeps the storage-area refusal. Neither flag leaks to the other.
    #[test]
    fn an_unrepresented_row_is_not_accounted() {
        let extra_structure = accounting(shape(7, 6, 2), 14, 2);
        assert!(!extra_structure.structures && extra_structure.storage_areas);
        let missing_structure = accounting(shape(7, 6, 2), 12, 2);
        assert!(!missing_structure.structures);
        let extra_pool = accounting(shape(7, 6, 2), 13, 3);
        assert!(extra_pool.structures && !extra_pool.storage_areas);
        let pool_not_modelled = accounting(shape(0, 6, 0), 6, 1);
        assert!(pool_not_modelled.structures && !pool_not_modelled.storage_areas);
    }

    /// With the gate the retained bundle builds the direct route and accounts both keys; without it
    /// the attachment stays refused with the gate's tag. Needs the retained bundle directory.
    #[test]
    #[ignore = "requires the retained BE17b or BE17Interface bundle (FAST_UNSTEADY_BE17B)"]
    fn retained_bundle_builds_only_with_the_gate() {
        use super::super::admission::GateSet;
        use super::super::{BuildOptions, build_with, precheck};
        let root = std::path::PathBuf::from(
            std::env::var_os("FAST_UNSTEADY_BE17B").expect("bundle directory"),
        );
        let bundle = Bundle::open(&root.join("BaldEagleDamBrk.p17.tmp.hdf"), None).unwrap();
        let tagged = precheck(&bundle)
            .unwrap()
            .into_iter()
            .find(|r| r.key == crate::model::direct::KEY)
            .expect("the attachment is refused by default");
        assert_eq!(tagged.gate, Some(Gate::DirectInterface));
        let options = BuildOptions {
            gates: GateSet::default().with(Gate::DirectInterface),
            ..BuildOptions::default()
        };
        let built = build_with(&bundle, &options).unwrap().unwrap();
        assert_eq!(built.engine, Engine::DirectCoupledDiffusionWave);
        assert!(built.accounts_structures && built.accounts_storage_areas);
        assert!(built.accounts_lateral_inflows);
        assert!(!built.accounts_breach && !built.accounts_calibration_regions);
        eprintln!("direct route: {}", built.detail);
    }
}
