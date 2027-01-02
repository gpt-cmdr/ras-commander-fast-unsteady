//! Which opt-in keys a plan gets without being asked for, and which it must be asked for.
//!
//! A plan the default admission refuses is assessed again with the keys whose feature no HEC-RAS
//! result contradicts. If that admits the plan, it runs, and says on stderr and in its reports
//! that the feature is not qualified. A feature that a comparison showed to differ from HEC-RAS
//! still stops the plan; its key runs it, as before. Keys that change how a plan is solved, or
//! that choose a solver or another physics, are choices and are never taken for the caller.
//!
//! [`stance`] is the one table. Every key has an entry, and the evidence it cites is in
//! docs/known-gaps.md ("Run with a warning, stop, or a choice").

use crate::dispatch::{self, SolverChoice};
use fast_unsteady_2d::bridge;
use fast_unsteady_2d::route::{self, admission::Gate};
use fast_unsteady_2d::same_mesh;
use fast_unsteady_2d::swe_elm::{CoriolisSetting, coriolis_setting};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::capability::{
    CENTERLINE_GATE_KEY, GATE_AND_CULVERT_KEY, IC_POINTS, POOL_NETWORK_KEY, REACH_PUMP_KEY,
};
use fast_unsteady_bundle::hdf::Value;
use fast_unsteady_bundle::precipitation_hydrograph::KEY as AREA_PRECIPITATION;
use fast_unsteady_bundle::ruleset::RuleSet;

/// The flag that keeps the stop: only the keys given on the command line count.
pub const QUALIFIED_ONLY_FLAG: &str = "--qualified-only";

/// Where a user shares a comparison.
pub const SHARE_URL: &str = "https://github.com/gpt-cmdr/ras-commander-fast-unsteady";

/// What happens to a plan that needs a key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stance {
    /// It runs with a warning. The text says what is known.
    Run(&'static str),
    /// It stops: a comparison with HEC-RAS showed a difference, which the text names.
    Stop(String),
    /// The key is a choice of method, solver or output, or changes nothing.
    Choice,
}

/// The properties of a plan that decide a [`Stance`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    pub two_d: bool,
    pub two_d_only: bool,
    pub swe_elm: bool,
    pub coriolis: bool,
    pub hecras66: bool,
    /// Some 2D area has an implicit weighting factor other than 1.
    pub theta_below_one: bool,
    /// The plan has storage areas or lateral structures.
    pub pools_or_laterals: bool,
    /// The plan has at least one lateral structure with a tailwater receiver (`DS Type != "--"`,
    /// such as a storage area or another reach) that can submerge.
    pub submergeable_laterals: bool,
    /// One reach drains into a 2D area at its downstream end ([`route::drains_into_area`]).
    pub drains_into_area: bool,
    pub gpu: bool,
    pub onemkl: bool,
    /// What a comparison showed for the plan's connections inside one 2D area
    /// ([`same_mesh::recorded_mismatches`]).
    pub same_mesh_mismatches: Vec<String>,
    /// The bridges inside a 2D area with cells on both of their sides, in a HEC-RAS 6.6 plan
    /// ([`bridge::shared_cells_66`]).
    pub shared_bridge_cells: Vec<String>,
    /// The combined diffusion-wave trial missed the flow tolerance at five-second output.
    pub bridge_with_internal_flow: bool,
}

impl Plan {
    pub fn read(b: &Bundle, solver: SolverChoice) -> Result<Self, String> {
        const STRUCTURES: &str = "Geometry/Structures/Attributes";
        let p = &b.summary.plan_parameters;
        let sets = match p.get("2D Equation Set") {
            Some(Value::Texts(sets)) => sets.clone(),
            Some(Value::Text(set)) => vec![set.clone()],
            _ => Vec::new(),
        };
        let rows = |path: &str| -> Result<u64, String> {
            Ok(b.h5
                .shape(path)?
                .and_then(|s| s.first().copied())
                .unwrap_or(0))
        };
        let two_d = rows("Geometry/2D Flow Areas/Attributes")? > 0;
        let (laterals, submergeable_laterals) = if rows(STRUCTURES)? > 0 {
            let types = b.h5.compound_strings(STRUCTURES, &["Type", "DS Type"])?;
            (
                types.iter().any(|row| row[0] == "Lateral"),
                types
                    .iter()
                    .any(|row| row[0] == "Lateral" && row[1] != "--"),
            )
        } else {
            (false, false)
        };
        Ok(Self {
            two_d,
            two_d_only: p.get("2D Only").and_then(Value::as_text) == Some("True"),
            swe_elm: sets.iter().any(|set| set == "SWE-ELM"),
            coriolis: !matches!(coriolis_setting(p), CoriolisSetting::Off),
            hecras66: b.summary.ruleset == Some(RuleSet::Hecras66),
            theta_below_one: match p.get("2D Theta") {
                Some(Value::Floats(thetas)) => thetas.iter().any(|&theta| theta != 1.0),
                Some(value) => value.as_f64().is_some_and(|theta| theta != 1.0),
                None => false,
            },
            pools_or_laterals: laterals || rows("Geometry/Storage Areas/Attributes")? > 0,
            submergeable_laterals,
            drains_into_area: two_d && route::drains_into_area(b)?,
            gpu: matches!(solver, SolverChoice::GpuAmg | SolverChoice::GpuAmgVram),
            onemkl: match solver {
                SolverChoice::Mkl => true,
                SolverChoice::Default => route::Backend::Mkl.available(),
                _ => false,
            },
            same_mesh_mismatches: if two_d {
                same_mesh::recorded_mismatches(b)?
            } else {
                Vec::new()
            },
            bridge_with_internal_flow: two_d
                && !bridge::refusal_details(b)?.is_empty()
                && fast_unsteady_2d::boundary::internal_conditions(b)?
                    .iter()
                    .any(|[group, _, _]| group == "Flow Hydrographs"),
            shared_bridge_cells: if two_d {
                bridge::shared_cells_66(b)
            } else {
                Vec::new()
            },
        })
    }
}

const NOT_COMPARED: &str = "not yet compared with HEC-RAS";
const FEW_MODELS: &str = "matches HEC-RAS in the runs compared, on few models";

/// What happens to `plan` when it needs `key`.
pub fn stance(key: &str, plan: &Plan) -> Stance {
    match Gate::parse(key) {
        Some(gate) => gate_stance(gate, plan),
        None => feature_stance(key, plan),
    }
}

fn stop(text: &str) -> Stance {
    Stance::Stop(text.to_owned())
}

fn gate_stance(gate: Gate, plan: &Plan) -> Stance {
    use Stance::{Choice, Run};
    match gate {
        Gate::DirectInterface if plan.drains_into_area => {
            Run("a reach that drains into a 2D area matches HEC-RAS on one model")
        }
        Gate::DirectInterface => {
            stop("with a reach fed by a 2D area, the flow over its side weirs is up to 6.3 % off")
        }
        Gate::CoupledSweElm if !plan.two_d_only && plan.onemkl => {
            Run("compared with HEC-RAS on one model (Muncie), which matches")
        }
        Gate::CoupledSweElm if !plan.two_d_only => {
            stop("a reach beside a SWE-ELM area is up to 0.037 ft off without oneMKL")
        }
        Gate::CoupledSweElm if plan.coriolis => {
            stop("SWE-LIA with the Coriolis term is up to 0.016 ft off")
        }
        Gate::CoupledSweElm | Gate::RainStraddlingStep | Gate::MultipleAreas => Run(NOT_COMPARED),
        Gate::CoupledFv1d => Run("compared with HEC-RAS on one model (Muncie), which matches"),
        Gate::SweCurveNumber => Run(FEW_MODELS),
        Gate::SweRegions => stop("the flow through a region's perimeter is up to 29 % off"),
        Gate::SweNormalDepth => Run(
            "water levels match HEC-RAS on three models, but the stages reported on dry faces of \
             the line can differ by feet",
        ),
        Gate::CoupledMultipleAreas | Gate::LateralCulvert2d | Gate::LateralGate2d => {
            stop("a reach beside several 2D areas is up to 2.84 ft off")
        }
        Gate::Bridges2d if plan.swe_elm => {
            stop("a SWE-ELM area with such bridges is up to 1.76 ft off")
        }
        Gate::Bridges2d if !plan.shared_bridge_cells.is_empty() => stop(&format!(
            "HEC-RAS 6.6 counts a cell on both sides of a bridge in both of its stages, which can \
             distort its drag and flow, and HEC-RAS 7.0.2 refuses the geometry ({})",
            plan.shared_bridge_cells.join("; ")
        )),
        Gate::Bridges2d if plan.bridge_with_internal_flow => stop(
            "with an internal inflow, the BaldEagle trial missed the water level and flow \
             tolerances at 5 s output near a cell that also oscillates in HEC-RAS",
        ),
        Gate::Bridges2d if plan.hecras66 => stop(
            "the HEC-RAS 6.6 bridge controller is experimental and requires an explicit opt-in",
        ),
        Gate::Bridges2d => Run("compared with HEC-RAS on one model (BaldEagle), which matches"),
        Gate::InternalLine2d if plan.swe_elm => {
            stop("on SWE-ELM the first output rows are up to 0.019 ft off")
        }
        Gate::InternalLine2d if plan.hecras66 => Run(
            "when a line re-enters a cell, HEC-RAS 6.6 reports the cell total on each visit. \
             This run reports each interval's flow and counts it once in the line total",
        ),
        Gate::InternalLine2d if plan.bridge_with_internal_flow => Run(
            "internal cell inflows matched in the BaldEagle trial, but water levels and bridge flow differed",
        ),
        Gate::InternalLine2d => {
            Run("compared with HEC-RAS on one model (Silver Creek), which matches")
        }
        // It changes how SWE-ELM iterates.
        Gate::NepinFace => Choice,
        // What these admitted runs by default; the keys change nothing.
        Gate::CoupledBridges
        | Gate::InfiltrationCourant
        | Gate::ImperviousCourant
        | Gate::DeficitConstant
        | Gate::CalibrationRegions2d
        | Gate::GreenAmpt
        | Gate::PriorWaterSurface => Choice,
    }
}

fn feature_stance(key: &str, plan: &Plan) -> Stance {
    use Stance::{Choice, Run};
    match key {
        fast_unsteady_2d::dw_substep::KEY => stop(fast_unsteady_2d::dw_substep::DIFFERENCE),
        dispatch::RAS2025_INFILTRATION => {
            stop("in-solver infiltration is an extension beyond HEC-RAS 2025 0.1.0.5048-dev")
        }
        route::UNQUALIFIED_RAIN if plan.swe_elm => Run(FEW_MODELS),
        route::UNQUALIFIED_RAIN
        | route::UNQUALIFIED_ADAPTIVE
        | route::UNQUALIFIED_SHORT_STEP
        | REACH_PUMP_KEY
        | CENTERLINE_GATE_KEY
        | IC_POINTS => Run(NOT_COMPARED),
        route::UNQUALIFIED_BREACH => breach_stance(plan),
        same_mesh::UNQUALIFIED_KEY if plan.same_mesh_mismatches.is_empty() => Run(
            "connections inside one 2D area match HEC-RAS in the plan forms compared; this form \
             has few comparisons or none",
        ),
        same_mesh::UNQUALIFIED_KEY => Stance::Stop(plan.same_mesh_mismatches.join("; ")),
        same_mesh::CREST_ABOVE_LAST_KNOT_KEY if plan.hecras66 => {
            stop("a HEC-RAS 6.6 plan with water above the crest table is up to 5.6 ft off")
        }
        same_mesh::CREST_ABOVE_LAST_KNOT_KEY => {
            Run("compared with HEC-RAS on one SWE-ELM model, which matches after time zero")
        }
        POOL_NETWORK_KEY if !plan.hecras66 || plan.submergeable_laterals => {
            stop("flows of nearly level submerged lateral weirs differ by more than 0.1 %")
        }
        POOL_NETWORK_KEY => stop("coupled storage-area networks have limited HEC-RAS comparisons"),
        GATE_AND_CULVERT_KEY => stop("flow is up to 0.15 % off, against a limit of 0.1 %"),
        dispatch::GATE_REGIMES_KEY => stop("water levels are up to 0.022 ft and flow 0.4 % off"),
        fast_unsteady_2d::wind::WIND_KEY => stop("winds of 30 ft/s and more are up to 0.13 ft off"),
        AREA_PRECIPITATION if plan.theta_below_one => stop(
            "with an implicit weighting factor below 1, some cells of a coastal model are up to \
             1.45 ft off",
        ),
        AREA_PRECIPITATION => Run(FEW_MODELS),
        dispatch::UNQUALIFIED_MODIFIED_PULS => {
            Run("compared with HEC-RAS on one model, which matches, close to the limit")
        }
        route::UNQUALIFIED_DW_RESTART => {
            Run("compared with HEC-RAS on one model (Chippewa_2D), which matches")
        }
        route::UNQUALIFIED_WEIR_DECAY => Run("compared with HEC-RAS on one model at most"),
        route::ADVANCED_CONVERGENCE => Run(
            "the extra stopping tests of HEC-RAS are not applied; the one model compared matches",
        ),
        // This includes structure-free SWE-ELM at theta in [0.5, 1].
        // Extending the resident solver does not authorize automatic GPU selection.
        route::UNQUALIFIED_GPU_SWE | dispatch::FAER_FV_STAGE => Choice,
        route::UNQUALIFIED_AMG_SWE => {
            stop("CPU AMG on SWE-ELM had a 0.371 ft stage error in a prior comparison")
        }
        dispatch::FIRST_STEP_DRY_RAIN => stop(
            "HEC-RAS 2025 0.1.0.5048-dev skips the first rain on dry cells with no marked face",
        ),
        // Rules, solvers, partial runs, other physics, and the name of a restart file, without
        // which the plan runs and the file is not written.
        route::UNQUALIFIED_ITERATION_CAP
        | route::UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS
        | dispatch::BRIDGE_CURVE_MEMORY_KEY
        | dispatch::INLINE_IC_KEY
        | dispatch::FENCHEL_KEY
        | dispatch::MIDNIGHT_RESTART_NAME
        | route::UNQUALIFIED_STRICT_VOLUME
        | route::UNQUALIFIED_SLAB_CHECKPOINT
        | route::UNQUALIFIED_GPU_DW_VRAM
        | route::PHYSICS_SWE_HLL_TSG
        | route::PHYSICS_SWE_SX
        | route::PHYSICS_RAS2025_EXPLICIT => Choice,
        // A key without an entry is not taken; `every_key_has_an_entry` fails on it.
        _ => Choice,
    }
}

fn breach_stance(plan: &Plan) -> Stance {
    if plan.gpu {
        stop("a breach on a GPU solver is up to 0.89 ft off; the CPU solvers match")
    } else if plan.two_d_only && plan.swe_elm {
        stop("a breach on SWE-ELM is up to 7.4 ft off")
    } else if plan.two_d_only {
        Stance::Run("breaches match HEC-RAS in the plan forms compared; this form was not compared")
    } else if plan.two_d {
        stop("a breach of a lateral weir into a 2D area is up to 0.10 ft off")
    } else if plan.pools_or_laterals {
        stop(
            "1D breach plans with storage areas or lateral weirs are up to 0.020 ft and 9 % of \
             flow off",
        )
    } else {
        Stance::Run("matches HEC-RAS on three breaches of one model")
    }
}

/// The keys a plan may take without being asked, in the order the CLI lists them.
pub fn candidates(plan: &Plan) -> Vec<&'static str> {
    dispatch::UNQUALIFIED_FEATURE_KEYS
        .iter()
        .copied()
        .filter(|key| matches!(stance(key, plan), Stance::Run(_)))
        .collect()
}

/// One assessment, as [`choose`] reads it.
#[derive(Debug, Clone, Default)]
pub struct Trial {
    pub supported: bool,
    /// The keys the report names, as a feature or as an unqualified feature used.
    pub named: Vec<String>,
}

/// A smallest set of `candidates` with which the plan is supported, or `None`. `refused` are the
/// refused keys without any of them. The last call of `probe` is made with the returned set, so
/// what an assessment keeps for the solve is of that set.
pub fn choose(
    candidates: &[&'static str],
    refused: &[String],
    mut probe: impl FnMut(&[&'static str]) -> Result<Trial, String>,
) -> Result<Option<Vec<&'static str>>, String> {
    let all = probe(candidates)?;
    if !all.supported {
        return Ok(None);
    }
    let named = |key: &str| all.named.iter().chain(refused).any(|k| k == key);
    let mut set: Vec<_> = candidates.iter().copied().filter(|k| named(k)).collect();
    if set.len() < candidates.len() && (set.is_empty() || !probe(&set)?.supported) {
        set = candidates.to_vec();
    }
    let mut last_is_set = true;
    if set.len() > 1 {
        for key in set.clone() {
            let without: Vec<_> = set.iter().copied().filter(|&k| k != key).collect();
            last_is_set = probe(&without)?.supported;
            if last_is_set {
                set = without;
            }
        }
    }
    if !last_is_set {
        probe(&set)?;
    }
    Ok(Some(set))
}

/// What a report says of an unqualified feature: the evidence, when the table has some.
pub fn known(key: &str, plan: &Plan) -> Option<String> {
    match stance(key, plan) {
        Stance::Run(text) => Some(text.to_owned()),
        Stance::Stop(text) => Some(format!("known to differ from HEC-RAS: {text}")),
        Stance::Choice => None,
    }
}

/// The warning of one feature.
pub fn warning(key: &str, evidence: &str) -> String {
    format!(
        "Warning: this plan uses {key}: {evidence}. Check the results against HEC-RAS before you \
         rely on them."
    )
}

/// The request that follows the warnings of a run.
pub fn invitation() -> String {
    format!(
        "Have you compared this plan with HEC-RAS? Please share the result, match or not: open a \
         pull request at {SHARE_URL} (CONTRIBUTING.md, \"Share a comparison with HEC-RAS\")."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dw() -> Plan {
        Plan {
            two_d: true,
            two_d_only: true,
            onemkl: true,
            ..Plan::default()
        }
    }

    /// The keys that are the caller's choice on every plan. A new key fails here until it has an
    /// entry in the table or in this list.
    const CHOICES: &[&str] = &[
        "geometry.coupled_bridges",
        "geometry.2d_infiltration.courant",
        "geometry.2d_percent_impervious.courant",
        "geometry.2d_infiltration_deficit_constant",
        "geometry.calibration_region_output.2d_diffusion_wave",
        "geometry.2d_infiltration_green_ampt",
        "ic.prior_ws",
        "solver.nepin_face",
        "native_iteration_cap",
        "dw.native_partial_structure_seeds",
        "structure.bridge_curve_memory",
        "structure.inline_ic_native",
        "restart.write_time_name",
        "solver.gpu_dw_vram",
        "solver.gpu_swe",
        "solver.faer_fv_stage",
        "solver.fenchel_gate",
        "solver.strict_volume",
        "run.slab_checkpoint",
        "physics.swe_hll_tsg",
        "physics.swe_sx",
        "physics.ras2025_explicit",
    ];

    #[test]
    fn in_solver_infiltration_is_never_automatic() {
        let key = dispatch::RAS2025_INFILTRATION;
        assert!(matches!(stance(key, &dw()), Stance::Stop(_)));
        assert!(!candidates(&dw()).contains(&key));
    }

    #[test]
    fn every_key_has_an_entry() {
        for bits in 0..4096_u32 {
            let bit = |n: u32| bits >> n & 1 == 1;
            let plan = Plan {
                two_d: bit(0),
                two_d_only: bit(0) && bit(1),
                swe_elm: bit(2),
                coriolis: bit(3),
                hecras66: bit(4),
                theta_below_one: bit(5),
                pools_or_laterals: bit(6),
                submergeable_laterals: bit(10),
                gpu: bit(7),
                onemkl: bit(8),
                drains_into_area: bit(9),
                same_mesh_mismatches: Vec::new(),
                shared_bridge_cells: Vec::new(),
                bridge_with_internal_flow: bit(11),
            };
            for key in dispatch::UNQUALIFIED_FEATURE_KEYS {
                let found = stance(key, &plan);
                assert_eq!(found == Stance::Choice, CHOICES.contains(key), "{key}");
                if let Stance::Run(text) = found {
                    assert!(!text.is_empty() && !text.ends_with('.'), "{key}: {text}");
                }
            }
        }
    }

    #[test]
    fn first_step_dry_rain_is_never_automatic() {
        let key = dispatch::FIRST_STEP_DRY_RAIN;
        assert!(matches!(stance(key, &dw()), Stance::Stop(_)));
        assert!(!candidates(&dw()).contains(&key));
    }

    /// What a comparison contradicts stops only in the plans it was seen in.
    #[test]
    fn a_known_difference_stops_the_plans_it_was_seen_in() {
        let runs = |key: &str, plan: &Plan| candidates(plan).contains(&key);
        let swe = Plan {
            swe_elm: true,
            ..dw()
        };
        for key in ["plan.breach", "geometry.2d_bridges", "bc.2d_internal_line"] {
            assert!(runs(key, &dw()), "{key}");
            assert!(!runs(key, &swe), "{key}");
        }
        assert!(!runs("plan.breach", &Plan { gpu: true, ..dw() }));
        let key = same_mesh::UNQUALIFIED_KEY;
        assert!(runs(key, &dw()));
        let culvert = Plan {
            same_mesh_mismatches: vec!["Dam: culverts".into()],
            ..dw()
        };
        assert_eq!(stance(key, &culvert), stop("Dam: culverts"));
        let aligned = Plan {
            hecras66: true,
            ..dw()
        };
        assert!(!runs("geometry.2d_bridges", &aligned));
        let combined = Plan {
            bridge_with_internal_flow: true,
            ..dw()
        };
        assert!(!runs("geometry.2d_bridges", &combined));
        assert!(runs("bc.2d_internal_line", &combined));
        let shared = Plan {
            hecras66: true,
            shared_bridge_cells: vec!["Crossing: cells on both sides: 4".into()],
            ..dw()
        };
        assert!(!runs("geometry.2d_bridges", &shared));
        assert!(
            matches!(stance("geometry.2d_bridges", &shared), Stance::Stop(why) if why.contains("Crossing"))
        );
        let drains = Plan {
            two_d_only: false,
            drains_into_area: true,
            ..dw()
        };
        let key = Gate::DirectInterface.name();
        assert!(runs(key, &drains) && !runs(key, &dw()));
        let theta = Plan {
            theta_below_one: true,
            ..dw()
        };
        let key = AREA_PRECIPITATION;
        assert!(runs(key, &dw()) && !runs(key, &theta));
        for key in [POOL_NETWORK_KEY, "event.wind"] {
            assert!(!runs(key, &dw()) && !runs(key, &Plan::default()), "{key}");
        }
        // HEC-RAS 6.6 submerged-lateral-weir message requires submergeable laterals.
        let oos_66 = Plan {
            hecras66: true,
            pools_or_laterals: true,
            submergeable_laterals: false,
            ..Plan::default()
        };
        assert_eq!(
            stance(POOL_NETWORK_KEY, &oos_66),
            stop("coupled storage-area networks have limited HEC-RAS comparisons")
        );
        let sa_66 = Plan {
            submergeable_laterals: true,
            ..oos_66
        };
        assert_eq!(
            stance(POOL_NETWORK_KEY, &sa_66),
            stop("flows of nearly level submerged lateral weirs differ by more than 0.1 %")
        );
    }

    type Calls = Vec<Vec<&'static str>>;

    /// A fake plan that needs every key of `needs`; `named` are the keys its report names.
    fn chosen(
        needs: &[&str],
        named: &[&str],
        refused: &[&str],
    ) -> (Option<Vec<&'static str>>, Calls) {
        const KEYS: [&str; 4] = ["a", "b", "c", "d"];
        let mut calls = Vec::new();
        let refused: Vec<String> = refused.iter().map(|k| (*k).to_owned()).collect();
        let set = choose(&KEYS, &refused, |keys| {
            calls.push(keys.to_vec());
            Ok(Trial {
                supported: needs.iter().all(|k| keys.contains(k)),
                named: named
                    .iter()
                    .filter(|k| keys.contains(k))
                    .map(|k| (*k).to_owned())
                    .collect(),
            })
        })
        .unwrap();
        (set, calls)
    }

    #[test]
    fn only_the_keys_a_plan_needs_are_taken() {
        // Named by the report, by the refusal, or not at all.
        let cases: [(&[&str], &[&str], &[&str]); 5] = [
            (&["b"], &["b"], &[]),
            (&["b"], &[], &["b"]),
            (&["b"], &[], &[]),
            (&["a", "c"], &["a", "b", "c"], &[]),
            (&["d"], &["a"], &[]),
        ];
        for (needs, named, refused) in cases {
            let (set, calls) = chosen(needs, named, refused);
            assert_eq!(set.as_deref(), Some(needs), "{named:?} {refused:?}");
            assert_eq!(calls.last().map(Vec::as_slice), Some(needs), "{calls:?}");
        }
    }

    #[test]
    fn a_plan_that_stays_refused_takes_none() {
        let (set, calls) = chosen(&["z"], &["a"], &["b"]);
        assert_eq!((set, calls.len()), (None, 1));
    }

    #[test]
    fn the_warning_says_what_is_known_and_asks_for_results() {
        assert_eq!(
            warning("geometry.2d_multiple_areas", NOT_COMPARED),
            "Warning: this plan uses geometry.2d_multiple_areas: not yet compared with HEC-RAS. \
             Check the results against HEC-RAS before you rely on them."
        );
        assert!(invitation().contains("open a pull request at https://github.com/"));
    }
}
