//! Which routes have which correction. Every other route reproduces the native defect, so there the
//! correction is refused before anything is written, and no result seems corrected that is not.
//! ND-4 also depends on the solver and the plan: [`drying_cell_mass_refusal`].

use super::{
    CORRECT_BC_NODE_INDEX, CORRECT_BC_WITHDRAWAL_VOLUME, CORRECT_DRYING_CELL_MASS,
    CORRECT_FACE_COURANT_RECORD, CORRECT_SI_SWE_GRAVITY, Corrections,
};
use crate::route::Engine;

const FACE_COURANT_RECORD_KEY: &str = "correction.face_courant_record";
const BC_WITHDRAWAL_VOLUME_KEY: &str = "correction.bc_withdrawal_volume";
const SI_SWE_GRAVITY_KEY: &str = "correction.si_swe_gravity";
const DRYING_CELL_MASS_KEY: &str = "correction.drying_cell_mass";
const BC_NODE_INDEX_KEY: &str = "correction.bc_node_index";

/// The keys that open an error of [`refuse`] or [`drying_cell_mass_refusal`].
pub const REFUSAL_KEYS: [&str; 5] = [
    FACE_COURANT_RECORD_KEY,
    BC_WITHDRAWAL_VOLUME_KEY,
    SI_SWE_GRAVITY_KEY,
    DRYING_CELL_MASS_KEY,
    BC_NODE_INDEX_KEY,
];

/// Refuse the first requested correction that a route does not have. `engine` is `None` on the 1D
/// routes. A plan that cannot show the defect on a route that has the correction is not refused:
/// it runs and lists no correction.
pub fn refuse(engine: Option<Engine>, corrections: Corrections) -> Result<(), String> {
    let diffusion = engine == Some(Engine::DiffusionWave);
    let waves = engine == Some(Engine::SweElm);
    let mesh_only = diffusion || waves || engine == Some(Engine::SweLia);
    let table = [
        (
            corrections.face_courant_record && !diffusion,
            FACE_COURANT_RECORD_KEY,
            CORRECT_FACE_COURANT_RECORD,
            "diffusion-wave",
        ),
        (
            corrections.bc_withdrawal_volume && !diffusion,
            BC_WITHDRAWAL_VOLUME_KEY,
            CORRECT_BC_WITHDRAWAL_VOLUME,
            "diffusion-wave",
        ),
        (
            corrections.si_swe_gravity && !waves,
            SI_SWE_GRAVITY_KEY,
            CORRECT_SI_SWE_GRAVITY,
            "SWE-ELM",
        ),
        (
            corrections.drying_cell_mass && !diffusion,
            DRYING_CELL_MASS_KEY,
            CORRECT_DRYING_CELL_MASS,
            "diffusion-wave",
        ),
        (
            corrections.bc_node_index && !mesh_only,
            BC_NODE_INDEX_KEY,
            CORRECT_BC_NODE_INDEX,
            "diffusion-wave and shallow-water",
        ),
    ];
    match table.into_iter().find(|(refused, ..)| *refused) {
        Some((_, key, flag, covered)) => Err(format!(
            "{key}: {flag} covers standalone 2D {covered} plans, not {}",
            engine.map_or("a 1D plan", Engine::name)
        )),
        None => Ok(()),
    }
}

/// The refusal of ND-4 on its own route, for a solver or a plan that it does not cover (`what`).
pub fn drying_cell_mass_refusal(what: &str) -> String {
    format!(
        "{DRYING_CELL_MASS_KEY}: {CORRECT_DRYING_CELL_MASS} covers a standalone 2D diffusion wave \
         on the host without internal structures, internal boundary lines or evapotranspiration, \
         not {what}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENGINES: [Option<Engine>; 8] = [
        None,
        Some(Engine::DiffusionWave),
        Some(Engine::SweElm),
        Some(Engine::SweLia),
        Some(Engine::CoupledSweElm),
        Some(Engine::CoupledDiffusionWave),
        Some(Engine::CoupledFv1dDiffusionWave),
        Some(Engine::DirectCoupledDiffusionWave),
    ];

    #[test]
    fn each_correction_runs_on_its_route_and_is_refused_on_the_others() {
        let off = Corrections::default();
        let face_courant_record = Corrections {
            face_courant_record: true,
            ..off
        };
        let bc_withdrawal_volume = Corrections {
            bc_withdrawal_volume: true,
            ..off
        };
        let si_swe_gravity = Corrections {
            si_swe_gravity: true,
            ..off
        };
        let drying_cell_mass = Corrections {
            drying_cell_mass: true,
            ..off
        };
        let bc_node_index = Corrections {
            bc_node_index: true,
            ..off
        };
        let dw = &[Engine::DiffusionWave][..];
        let mesh_only = &[Engine::DiffusionWave, Engine::SweElm, Engine::SweLia][..];
        for (corrections, key, covered) in [
            (face_courant_record, FACE_COURANT_RECORD_KEY, dw),
            (bc_withdrawal_volume, BC_WITHDRAWAL_VOLUME_KEY, dw),
            (si_swe_gravity, SI_SWE_GRAVITY_KEY, &[Engine::SweElm][..]),
            (drying_cell_mass, DRYING_CELL_MASS_KEY, dw),
            (bc_node_index, BC_NODE_INDEX_KEY, mesh_only),
        ] {
            for engine in ENGINES {
                assert_eq!(refuse(engine, off), Ok(()));
                let refused = refuse(engine, corrections);
                if engine.is_some_and(|engine| covered.contains(&engine)) {
                    assert_eq!(refused, Ok(()), "{key}");
                } else {
                    let error = refused.unwrap_err();
                    assert_eq!(error.split_once(": ").unwrap().0, key, "{engine:?}");
                }
            }
            assert!(REFUSAL_KEYS.contains(&key));
        }
        let plan = drying_cell_mass_refusal("a plan with a bridge");
        assert_eq!(plan.split_once(": ").unwrap().0, DRYING_CELL_MASS_KEY);
    }
}
