//! Engine dispatch by plan content.
//!
//! The bundle crate's capability report is 1D-centric: it refuses every 2D feature and does not
//! know which engine will run a plan. This module turns it into the report `capabilities` and
//! `solve` both act on, so the two always agree:
//!
//! - **FD 1D** (classic finite difference): the bundle report as is, plus the single inline
//!   structure that the solve has always admitted.
//! - **FV 1D**: the plain FV plan path, or `solve_crossings` when the plan has bridges and
//!   culverts (the oracle path for 3R p01 and JH p01/p02).
//! - **2D** (DW, SWE-ELM, SWE-LIA, 1D FD + 2D DW by lateral structures): [`fast_unsteady_2d::route`]
//!   prechecks and builds the model; the 2D refusals the model accounts for become supported.
//!
//! Every non-FD path is default-deny: a feature the bundle report calls supported but the path
//! has not been qualified with becomes a `route.unqualified_feature` refusal. Refusal keys are
//! stable; ras-commander reports them.
//!
//! **Rule sets.** A plan compiled by HEC-RAS 6.6 is assessed under the 6.6 rule set
//! ([`fast_unsteady_bundle::ruleset`]). FD 1D admits it by default. A 2D-only route admits it when
//! the rule set is qualified there or [`Options::allow_unqualified_ruleset`] is set. FV 1D and the
//! coupled 1D + 2D route always refuse it.

use fast_unsteady_2d::dw::DwOptIns;
use fast_unsteady_2d::route::admission::{BuildOptions, Gate, GateSet};
use fast_unsteady_2d::{mesh_connection, route, same_mesh};
use fast_unsteady_bundle::capability::{
    Admissions, CENTERLINE_GATE_KEY, CapabilityReport, Feature, Forms, GATE_AND_CULVERT_KEY,
    IC_POINTS, INEFFECTIVE_AREAS, OBSERVED_DATA, POOL_NETWORK_KEY, REACH_PUMP_KEY,
    REFERENCE_OUTPUT, SAME_MESH_CONNECTION_LINES, SI_UNITS_KEY, SIBLING_EXECUTION_SIDECAR_KEY,
    Support, XS_MINOR_LOSS_KEY,
};
use fast_unsteady_bundle::precipitation_hydrograph::KEY as AREA_PRECIPITATION;
use fast_unsteady_bundle::ruleset::{RuleSet, TwoDEquations};
use fast_unsteady_bundle::{Bundle, hdf::Value};
use fast_unsteady_fd1d::{
    Refusal,
    model::{InlineOptIns, Model},
};
pub use fast_unsteady_swe_mode2::ras2025::infiltration::KEY as RAS2025_INFILTRATION;

pub use fast_unsteady_swe_mode2::quarantine::FIRST_STEP_DRY_RAIN;

/// The FV 1D linear-solver backend the caller asked for (`--solver`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SolverChoice {
    /// The default: faer on the standalone 2D diffusion wave and oneMKL elsewhere, or the one of
    /// the two that is built ([`route::Backend::default_for`]).
    #[default]
    Default,
    Mkl,
    Faer,
    /// Experimental CPU AMG on diffusion wave or opted-in standalone SWE-ELM.
    Amg,
    /// CUDA AGMG hybrid for host-assembled 2D systems, including coupled plans.
    GpuAmg,
    /// Experimental resident CUDA driver on standalone DW or SWE with its own opt-in.
    GpuAmgVram,
}

impl SolverChoice {
    /// Whether a breach of the graded form runs on this solver without its opt-in: every CPU
    /// solver. The device does not report its last local grid, which one rule of the breach
    /// reads, and derived p03 runs differ there by up to 0.89 ft (docs/2d-breach.md).
    fn breaches_by_default(self) -> bool {
        match self {
            Self::Default | Self::Mkl | Self::Faer | Self::Amg => true,
            Self::GpuAmg | Self::GpuAmgVram => false,
        }
    }

    /// The 2D backend the caller named, or `None` for the build's default.
    pub fn backend(self) -> Option<route::Backend> {
        match self {
            Self::Default => None,
            Self::Mkl => Some(route::Backend::Mkl),
            Self::Faer => Some(route::Backend::Faer),
            Self::Amg => Some(route::Backend::Amg),
            Self::GpuAmg => Some(route::Backend::GpuAmg),
            Self::GpuAmgVram => Some(route::Backend::GpuAmgVram),
        }
    }
}

/// The refusal a 1D route meets when the caller named an AMG solver: the AMG solvers require
/// a 2D pressure system, so an AMG choice never silently runs another solver. It lives here
/// and not in `route::admission::solver_refusal`, which takes an `Engine` and 1D has none.
fn one_d_solver_feature(solver: SolverChoice, planned: &Route) -> Option<Feature> {
    let backend = solver.backend().filter(|b| b.is_amg())?;
    matches!(planned, Route::Fd1d | Route::Fv1d { .. }).then(|| {
        refuse(
            route::admission::AMG_ROUTE_UNQUALIFIED,
            format!(
                "--solver {} is not available on {}: the AMG solvers require a 2D pressure system",
                backend.name(),
                planned.name()
            ),
            "P4b",
        )
    })
}

pub const FAER_FV_STAGE: &str = "solver.faer_fv_stage";

pub const FENCHEL_KEY: &str = "solver.fenchel_gate";

/// The opted-in volume test that counts dry cells. The host loops of the standalone diffusion
/// wave alone have it; elsewhere the request is refused, not ignored.
fn strict_volume_feature(solver: SolverChoice, planned: &Route) -> Feature {
    if *planned == Route::TwoD(route::Engine::DiffusionWave) && solver != SolverChoice::GpuAmgVram {
        return ok(
            route::UNQUALIFIED_STRICT_VOLUME,
            "a diffusion-wave step ends when the volume residual of its dry cells is within the \
             tolerance too (not the rule of HEC-RAS; results differ from the default's)",
        );
    }
    refuse(
        route::UNQUALIFIED_STRICT_VOLUME,
        format!(
            "{}=1 applies to a standalone 2D diffusion wave on the host only, not to {}{}",
            fast_unsteady_2d::dw::STRICT_VOLUME_ENV,
            planned.name(),
            if solver == SolverChoice::GpuAmgVram {
                " with --solver gpu-amg-vram"
            } else {
                ""
            }
        ),
        "not planned",
    )
}

/// The refusal for a solver the 2D build cannot run: `gpu-amg` without the `gpu-amg` feature.
/// The mkl and faer availability checks are P0's (`route.backend_unavailable` above), which cover
/// the build's default backend only.
fn two_d_backend_unavailable(solver: SolverChoice) -> Option<Feature> {
    let backend = solver.backend().filter(|b| b.is_amg() && !b.available())?;
    Some(refuse(
        "route.backend_unavailable",
        format!("2D backend {} is unavailable in this build", backend.name()),
        "build",
    ))
}

/// Caller choices that change what the dispatcher admits.
#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// The FV 1D backend `solve` will run (`--solver`); `capabilities` predicts what that backend
    /// rejects.
    pub solver: SolverChoice,
    /// In the matrix the resident backend's availability is a separate host fact.
    pub resident_plan_probe: bool,
    /// Admit a rule set that is not yet qualified on the plan's 2D-only route
    /// (`--allow-unqualified-ruleset`). For qualification runs; the reports and the result file
    /// record it.
    pub allow_unqualified_ruleset: bool,
    /// Admit 2D gridded rainfall before it is qualified
    /// (`--allow-unqualified-feature event.2d_rainfall`; 2D-only plans).
    pub allow_unqualified_rain: bool,
    /// Admit Courant-controlled 2D stepping before it is qualified
    /// (`--allow-unqualified-feature plan.2d_adaptive_time_step`; 2D-only plans).
    pub allow_unqualified_adaptive: bool,
    /// Allow the supported experimental breach forms of SA/2D connections. On FD 1D plans the same
    /// key sets [`Forms::breach`].
    pub allow_unqualified_breach: bool,
    /// The plan's breach has the form that needs no opt-in ([`route::breach_by_default`]) and no
    /// GPU solver is chosen. [`assess`] sets it; a caller's value is not used.
    pub default_breach: bool,
    /// Admit the experimental same-mesh SA/2D connection form
    /// (`--allow-unqualified-feature geometry.same_mesh_experimental`; 2D-only plans).
    pub allow_unqualified_same_mesh: bool,
    /// Admit a non-default 1D-2D weir submergence decay exponent
    /// (`--allow-unqualified-feature plan.weir_submergence_decay_exponent`). [`assess`] narrows it
    /// to 2D-only diffusion-wave plans whose connections all overflow through mesh faces or join
    /// a storage area to a 2D area by the level-pool coupling.
    pub allow_unqualified_weir_decay: bool,
    /// Read stepped same-mesh crest faces above their last table knot
    /// (`--allow-unqualified-feature geometry.same_mesh_crest_above_last_knot`). Needed only where
    /// [`Self::default_crest_extension`] is off and no connection runs by
    /// [`Self::allow_unqualified_same_mesh`].
    pub allow_unqualified_crest_extension: bool,
    /// The plan reads crest faces above the last knot without an opt-in
    /// ([`crest_extension_by_default`]). [`assess`] sets it; a caller's value is not used.
    pub default_crest_extension: bool,
    /// Admit a Modified Puls routing reach on a finite-difference 1D plan
    /// (`--allow-unqualified-feature geometry.modified_puls_experimental`).
    pub allow_unqualified_modified_puls: bool,
    /// Use the gate starting trials and standard gravity for inline gates
    /// (`--allow-unqualified-feature structure.inline_ic_native`; FD 1D plans).
    pub allow_unqualified_inline_ic: bool,
    /// Evaluate the closed, sill, blended and submerged regimes of a broad-crested sluice gate
    /// (`--allow-unqualified-feature structure.inline_gate_regimes`; FD 1D plans).
    pub allow_unqualified_gate_regimes: bool,
    /// Let a Courant run take a step of 0.288 s or less
    /// (`--allow-unqualified-feature plan.2d_adaptive_time_step.short_step`). `solve` checks it
    /// at run time; no capability refusal carries the key.
    pub allow_unqualified_short_step: bool,
    /// The gates the caller opted in to (`--allow-unqualified-feature <gate key>`). A gate waives
    /// only the refusals tagged with it, on 2D-only plans and, for the coupled gates, on plans
    /// with 1D reaches.
    pub gates: GateSet,
    /// Unqualified FD 1D geometry layouts the caller opted in to
    /// (`--allow-unqualified-feature geometry.pool_network`, `geometry.lateral_gate_and_culvert`,
    /// `geometry.reach_pump`, `plan.breach` and `structure.inline_gate_centerline`).
    pub forms: Forms,
    /// The diffusion-wave rules the caller opted in to (`--allow-unqualified-feature
    /// native_iteration_cap|dw.native_partial_structure_seeds`). Each changes how a plan is solved
    /// and waives no refusal; other engines ignore them.
    pub dw: DwOptIns,
    /// The corrected behaviours the caller asked for (`--correct-*`). They waive no refusal; the
    /// VRAM-resident backend refuses some of them on some plans.
    pub corrections: fast_unsteady_2d::corrections::Corrections,
    /// Keep each rated crossing's submerged curve index across lookups, an assumption that is
    /// off by default (`--allow-unqualified-feature structure.bridge_curve_memory`; FD 1D).
    pub allow_unqualified_bridge_curve_memory: bool,
    /// Inputs that change the solve (`--allow-unqualified-feature geometry.2d_ic_points`).
    /// [`plan_admissions`] narrows them to the plans they cover.
    pub admissions: Admissions,
    /// Admit a standalone fixed-step DW restart for qualification.
    pub allow_unqualified_dw_restart: bool,
    /// Name a restart written at midnight `2400` (`restart.write_time_name`; FD 1D writer).
    pub allow_unqualified_midnight_restart_name: bool,
    /// Step a standalone diffusion-wave plan on the VRAM-resident CUDA engine under
    /// `--solver gpu-amg-vram` (`--allow-unqualified-feature solver.gpu_dw_vram`).
    pub allow_unqualified_gpu_dw_vram: bool,
    /// Step a standalone SWE-ELM / SWE-LIA plan on the VRAM-resident CUDA engine under
    /// `--solver gpu-amg-vram` (`--allow-unqualified-feature solver.gpu_swe`, or
    /// `FAST_UNSTEADY_GPU_SWE=1`).
    pub allow_unqualified_gpu_swe: bool,
    /// Explicit CPU solver opt-ins. Neither is granted by run-with-warning.
    pub allow_amg_swe: bool,
    pub allow_faer_fv_stage: bool,
    /// Test the dry cells of a diffusion-wave step for convergence too: the variable
    /// `FAST_UNSTEADY_STRICT_VOLUME=1` together with
    /// `--allow-unqualified-feature solver.strict_volume`.
    pub strict_volume: bool,
    pub dw_local_substep: bool,
    pub follow_ras_exactly: bool,
    /// Permit the experimental host diffusion-wave stopping criterion.
    pub allow_fenchel: bool,
}

impl Options {
    /// The inline forms the caller opted in to.
    pub(crate) fn inline_opt_ins(&self) -> InlineOptIns {
        InlineOptIns {
            gate_trials: self.allow_unqualified_inline_ic,
            gate_regimes: self.allow_unqualified_gate_regimes,
        }
    }

    /// Whether the caller opted in to an unqualified route-precheck key.
    fn admits_unqualified(self, key: &str) -> bool {
        (key == route::UNQUALIFIED_RAIN && self.allow_unqualified_rain)
            || (key == route::UNQUALIFIED_ADAPTIVE && self.allow_unqualified_adaptive)
            || (key == route::UNQUALIFIED_BREACH && self.allow_unqualified_breach)
            || (key == same_mesh::UNQUALIFIED_KEY && self.allow_unqualified_same_mesh)
            || (key == BRIDGE_CURVE_MEMORY_KEY && self.allow_unqualified_bridge_curve_memory)
            || (key == route::UNQUALIFIED_SHORT_STEP && self.allow_unqualified_short_step)
            || (key == route::UNQUALIFIED_DW_RESTART && self.allow_unqualified_dw_restart)
            || (key == route::ADVANCED_CONVERGENCE && self.admissions.advanced_convergence)
    }

    /// The gate that waives this refusal, if the caller opted in to it. The refusal carries its
    /// gate; a gate never waives an untagged refusal or one tagged with another gate.
    fn admitting_gate(self, refusal: &route::Refusal, two_d_only: bool) -> Option<Gate> {
        refusal
            .gate
            .filter(|&gate| self.gates.contains(gate) && (two_d_only || gate.applies_to_coupled()))
    }
}

/// Opt-in key of the Modified Puls routing reach (not natively qualified).
pub const UNQUALIFIED_MODIFIED_PULS: &str = "geometry.modified_puls_experimental";

/// Precheck keys `--allow-unqualified-feature` accepts.
pub const UNQUALIFIED_FEATURE_KEYS: &[&str] = &[
    route::UNQUALIFIED_RAIN,
    route::UNQUALIFIED_ADAPTIVE,
    route::UNQUALIFIED_BREACH,
    same_mesh::UNQUALIFIED_KEY,
    Gate::CoupledBridges.name(),
    Gate::DirectInterface.name(),
    Gate::CoupledSweElm.name(),
    Gate::InfiltrationCourant.name(),
    Gate::ImperviousCourant.name(),
    Gate::RainStraddlingStep.name(),
    Gate::DeficitConstant.name(),
    Gate::CoupledFv1d.name(),
    Gate::CalibrationRegions2d.name(),
    Gate::SweCurveNumber.name(),
    Gate::SweRegions.name(),
    Gate::SweNormalDepth.name(),
    Gate::NepinFace.name(),
    Gate::MultipleAreas.name(),
    Gate::GreenAmpt.name(),
    Gate::PriorWaterSurface.name(),
    Gate::CoupledMultipleAreas.name(),
    Gate::LateralCulvert2d.name(),
    Gate::LateralGate2d.name(),
    Gate::Bridges2d.name(),
    Gate::InternalLine2d.name(),
    POOL_NETWORK_KEY,
    GATE_AND_CULVERT_KEY,
    REACH_PUMP_KEY,
    CENTERLINE_GATE_KEY,
    route::UNQUALIFIED_ITERATION_CAP,
    route::UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS,
    UNQUALIFIED_MODIFIED_PULS,
    BRIDGE_CURVE_MEMORY_KEY,
    INLINE_IC_KEY,
    GATE_REGIMES_KEY,
    IC_POINTS,
    route::UNQUALIFIED_SHORT_STEP,
    AREA_PRECIPITATION,
    route::UNQUALIFIED_DW_RESTART,
    MIDNIGHT_RESTART_NAME,
    route::UNQUALIFIED_WEIR_DECAY,
    same_mesh::CREST_ABOVE_LAST_KNOT_KEY,
    route::UNQUALIFIED_GPU_DW_VRAM,
    route::UNQUALIFIED_GPU_SWE,
    route::UNQUALIFIED_AMG_SWE,
    FAER_FV_STAGE,
    FENCHEL_KEY,
    route::UNQUALIFIED_STRICT_VOLUME,
    fast_unsteady_2d::dw_substep::KEY,
    route::UNQUALIFIED_SLAB_CHECKPOINT,
    route::ADVANCED_CONVERGENCE,
    fast_unsteady_2d::wind::WIND_KEY,
    RAS2025_INFILTRATION,
    route::PHYSICS_SWE_HLL_TSG,
    route::PHYSICS_SWE_SX,
    route::PHYSICS_RAS2025_EXPLICIT,
    FIRST_STEP_DRY_RAIN,
];

/// Keep each rated crossing's submerged curve index across lookups (assumption, FD 1D).
pub const BRIDGE_CURVE_MEMORY_KEY: &str = "structure.bridge_curve_memory";

/// The opt-in for the inline-gate starting trials with standard gravity in the gate law.
pub const INLINE_IC_KEY: &str = "structure.inline_ic_native";

/// The feature culvert groups through an inline structure report. Admitted by default; it is no
/// longer an opt-in.
pub const INLINE_CULVERT_KEY: &str = "structure.inline_culvert";
/// The feature an inline weir with no gate groups reports. Admitted by default; it is no longer
/// an opt-in.
pub const INLINE_WEIR_KEY: &str = "structure.inline_weir_only";
/// The opt-in for the non-free regimes of a broad-crested sluice gate.
pub const GATE_REGIMES_KEY: &str = "structure.inline_gate_regimes";
/// The refusal of WS tolerances that only an enabled advanced convergence test reads.
const WS_CONVERGENCE_TOLERANCE: &str = "plan.2d_ws_convergence_tolerance";

/// The opt-in that names a restart written at midnight `2400` (assumption for 7.0.2).
pub const MIDNIGHT_RESTART_NAME: &str = "restart.write_time_name";

/// Experimental opt-ins whose use is recorded in the capability report and run receipt.
pub const MARKED_UNQUALIFIED_FEATURE_KEYS: &[&str] = &[
    same_mesh::UNQUALIFIED_KEY,
    route::UNQUALIFIED_BREACH,
    Gate::CoupledBridges.name(),
    Gate::DirectInterface.name(),
    Gate::CoupledSweElm.name(),
    Gate::InfiltrationCourant.name(),
    Gate::ImperviousCourant.name(),
    Gate::RainStraddlingStep.name(),
    Gate::DeficitConstant.name(),
    Gate::CoupledFv1d.name(),
    Gate::CalibrationRegions2d.name(),
    Gate::SweCurveNumber.name(),
    Gate::SweRegions.name(),
    Gate::SweNormalDepth.name(),
    Gate::NepinFace.name(),
    Gate::MultipleAreas.name(),
    Gate::GreenAmpt.name(),
    Gate::PriorWaterSurface.name(),
    Gate::CoupledMultipleAreas.name(),
    Gate::LateralCulvert2d.name(),
    Gate::LateralGate2d.name(),
    Gate::Bridges2d.name(),
    Gate::InternalLine2d.name(),
    POOL_NETWORK_KEY,
    GATE_AND_CULVERT_KEY,
    REACH_PUMP_KEY,
    CENTERLINE_GATE_KEY,
    route::UNQUALIFIED_ITERATION_CAP,
    route::UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS,
    UNQUALIFIED_MODIFIED_PULS,
    BRIDGE_CURVE_MEMORY_KEY,
    INLINE_IC_KEY,
    GATE_REGIMES_KEY,
    IC_POINTS,
    route::UNQUALIFIED_SHORT_STEP,
    AREA_PRECIPITATION,
    // Recorded only when the opt-in admitted the plan: the key also names the refusal that the
    // same-mesh route resolves by itself.
    route::UNQUALIFIED_WEIR_DECAY,
    same_mesh::CREST_ABOVE_LAST_KNOT_KEY,
    route::UNQUALIFIED_GPU_DW_VRAM,
    route::UNQUALIFIED_GPU_SWE,
    route::UNQUALIFIED_AMG_SWE,
    FAER_FV_STAGE,
    FENCHEL_KEY,
    route::UNQUALIFIED_STRICT_VOLUME,
    fast_unsteady_2d::dw_substep::KEY,
    route::UNQUALIFIED_SLAB_CHECKPOINT,
    route::ADVANCED_CONVERGENCE,
    fast_unsteady_2d::wind::WIND_KEY,
];

/// The supported feature an FD 1D plan reports when an inline gate uses the free-flow
/// broad-crested sluice equation (Q-019). Its native qualification is L2, so
/// `accuracy_tier::L2_CAPPED_FEATURES` caps a solve that uses it at L2.
pub const BROAD_SLUICE_KEY: &str = "geometry.inline_gate_sluice_broad";

/// The capability key of a non-default rule set.
const RULESET_66: &str = "ruleset.hecras_6_6";
const RULESET_70: &str = "ruleset.hecras_7_0";

/// The path a plan takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    Fd1d,
    /// FV 1D; `crossings` selects `solve_crossings` (bridges and culverts).
    Fv1d {
        crossings: bool,
    },
    TwoD(route::Engine),
}

impl Route {
    /// Whether the route steps a 2D area with the diffusion-wave solver.
    pub fn steps_diffusion_wave(self) -> bool {
        matches!(
            self,
            Self::TwoD(
                route::Engine::DiffusionWave
                    | route::Engine::CoupledDiffusionWave
                    | route::Engine::CoupledFv1dDiffusionWave
                    | route::Engine::DirectCoupledDiffusionWave
            )
        )
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Fd1d => "fd1d",
            Self::Fv1d { crossings: false } => "fv1d",
            Self::Fv1d { crossings: true } => "fv1d_crossings",
            Self::TwoD(e) => e.name(),
        }
    }
}

/// Refused features every 2D-only path accounts for.
const TWO_D_ONLY_CONVERTS: &[&str] = &[
    "plan.2d_only",
    "geometry.2d_flow_areas",
    "geometry.bc_lines",
    "geometry.no_cross_sections",
    "geometry.2d_mesh_authoring",
];
/// Refused features the coupled 1D + 2D path accounts for.
const COUPLED_CONVERTS: &[&str] = &[
    "geometry.2d_flow_areas",
    "geometry.bc_lines",
    "geometry.2d_mesh_authoring",
];

/// Bundle refusals that only the constructed model can settle. The precheck
/// separately refuses every prior water surface the route would not apply.
const TWO_D_STRUCTURAL: &[&str] = &[
    "geometry.structures",
    "geometry.storage_areas",
    "geometry.calibration_region_output",
    fast_unsteady_bundle::capability::PRIOR_WS_KEY,
];

/// Keys that can disappear because a 2D model was rejected before it could
/// account for them. A plan can only reach the reader with its own conversions.
pub fn provisional_2d_key(key: &str) -> bool {
    TWO_D_ONLY_CONVERTS.contains(&key)
        || COUPLED_CONVERTS.contains(&key)
        || TWO_D_STRUCTURAL.contains(&key)
}

/// Supported bundle features qualified on every non-FD path.
const COMMON_OK: &[&str] = &[
    "plan.breach_ignored",
    "ruleset.hecras_7_0",
    SIBLING_EXECUTION_SIDECAR_KEY,
    "input.results_present",
    "units.us_customary",
    "event.observed_high_water_marks",
    "ic.computed",
    OBSERVED_DATA,
    REFERENCE_OUTPUT,
    INEFFECTIVE_AREAS,
    // Reported only when the caller opted in.
    IC_POINTS,
    "bc.flow_hydrographs",
    "bc.stage_hydrographs",
    "bc.normal_depths",
];
const FV_OK: &[&str] = &[
    "plan.1d_finite_volume",
    "geometry.cross_sections",
    "geometry.junctions",
    "geometry.river_crossings",
    "geometry.fv_lateral_pool",
];
const TWO_D_ONLY_OK: &[&str] = &[
    "plan.1d_finite_difference",
    "plan.1d_pardiso_solver",
    // Metadata that does not reach the 2D solve.
    "event.meteorology_disabled",
    "geometry.infiltration_layer_unused",
    "geometry.infiltration_base_overrides",
    "geometry.auto_update_parameters",
    // Read by the 2D model; the route precheck refuses rainfall outside the qualified form.
    "event.gridded_precipitation",
    // Read by the SWE-ELM model; the route precheck refuses wind outside the supported form.
    "event.wind",
    // Reported only when the same-mesh form is admitted, by default or by the opt-in.
    SAME_MESH_CONNECTION_LINES,
];
/// Supported features of a 2D-only plan that were graded against HEC-RAS 7.0.2 in SI units, or
/// that do not reach the solve. An SI plan is admitted with these and no others
/// (docs/si-units.md): a feature outside the list is refused as unqualified whatever the caller
/// opted in to.
const SI_OK: &[&str] = &[
    "ruleset.hecras_7_0",
    SIBLING_EXECUTION_SIDECAR_KEY,
    SI_UNITS_KEY,
    "plan.1d_finite_difference",
    "plan.1d_pardiso_solver",
    "plan.2d_only",
    "geometry.2d_flow_areas",
    "geometry.bc_lines",
    "geometry.no_cross_sections",
    "geometry.2d_mesh_authoring",
    "geometry.auto_update_parameters",
    "geometry.infiltration_layer_unused",
    REFERENCE_OUTPUT,
    OBSERVED_DATA,
    "event.observed_high_water_marks",
    "event.meteorology_disabled",
    "event.gridded_precipitation",
    route::UNQUALIFIED_RAIN,
    "bc.flow_hydrographs",
    "bc.stage_hydrographs",
    "bc.normal_depths",
    "ic.computed",
    "input.results_present",
    "plan.breach_ignored",
    "engine.2d_diffusion_wave",
    "engine.2d_swe_elm",
];
const COUPLED_OK: &[&str] = &[
    "plan.1d_finite_difference",
    "plan.1d_pardiso_solver",
    "geometry.cross_sections",
];

fn ok(key: &str, detail: impl Into<String>) -> Feature {
    Feature {
        key: key.into(),
        detail: detail.into(),
        support: Support::Supported,
    }
}

fn refuse(key: &str, detail: impl Into<String>, planned: &str) -> Feature {
    Feature {
        key: key.into(),
        detail: detail.into(),
        support: Support::Refused {
            planned: planned.into(),
        },
    }
}

fn is_refused(f: &Feature) -> bool {
    matches!(f.support, Support::Refused { .. })
}

pub fn is_fv(b: &Bundle) -> bool {
    b.summary
        .plan_parameters
        .get("1D Methodology")
        .and_then(|v| v.as_text())
        == Some("Finite Volume")
}

pub(crate) fn has_2d(b: &Bundle) -> Result<bool, String> {
    Ok(b.h5
        .members("Geometry")?
        .0
        .iter()
        .any(|g| g == "2D Flow Areas"))
}

fn finish(mut report: CapabilityReport) -> CapabilityReport {
    report.verdict = if report.is_supported() {
        "supported"
    } else {
        "refused"
    };
    report
}

/// A refusal that names a property of the input the engine does not apply (cross section minor
/// loss), not a reason the plan cannot be read or built. It does not stop the model being read or
/// built, so one report names every typed refusal the plan has (an inline structure next to a
/// minor loss, say) and the base report's converted keys still resolve on a coupled plan.
fn is_advisory(f: &Feature) -> bool {
    f.key == XS_MINOR_LOSS_KEY
}

/// Marks features outside `allowed` as unqualified on `path`.
fn deny_unqualified(features: &mut Vec<Feature>, allowed: &[&str], path: &str) {
    let extra: Vec<_> = features
        .iter()
        .filter(|f| !is_refused(f) && !allowed.contains(&f.key.as_str()))
        .map(|f| {
            refuse(
                "route.unqualified_feature",
                format!("{}: {} (not qualified on the {path} path)", f.key, f.detail),
                "unknown",
            )
        })
        .collect();
    features.extend(extra);
}

/// The refusal key when the iteration-cap opt-in meets a moving same-mesh gate. It names both
/// switches.
pub const CAP_GATE_CONFLICT_KEY: &str =
    "switch_conflict.native_iteration_cap.geometry.same_mesh_experimental";

/// The iteration cap and a gate change the same diffusion-wave accept test and no run has had
/// both, so a plan with a gated same-mesh connection (admitted by default or by the opt-in the
/// key names) is refused when the cap is on.
fn cap_gate_conflict(options: Options, gated_connection: bool) -> Option<Feature> {
    let gate_on = options.allow_unqualified_same_mesh || same_mesh::default_admitted(true);
    (options.dw.iteration_cap && gate_on && gated_connection).then(|| {
        refuse(
            CAP_GATE_CONFLICT_KEY,
            format!(
                "{} is on for a plan with a gated same-mesh connection; the two have not run \
                 together",
                route::UNQUALIFIED_ITERATION_CAP
            ),
            "unowned",
        )
    })
}

/// Environment switch for [`same_mesh_iteration_cap`]: unset, empty or `1` keeps the default,
/// `0` turns it off; any other value is refused.
pub const SAME_MESH_ITERATION_CAP_ENV: &str = "FAST_UNSTEADY_SAME_MESH_ITERATION_CAP";

/// Whether the native diffusion-wave solve limit (`native_iteration_cap`) is on by default: the
/// plan is solved with its same-mesh connections (`admitted`) and none of them has gates (a gate
/// and the limit have not run together, [`cap_gate_conflict`]). Graded against HEC-RAS 7.0.2 on
/// a same-mesh rain plan whose native run reaches its 20-iteration limit on most steps: with the
/// limit the per-step iteration counts match on 97 of 100 steps and the cell WSE error falls by
/// a quarter; without it the step takes up to 32 solves. Plans in the qualified form have no
/// structures, so their default is unchanged. [`SAME_MESH_ITERATION_CAP_ENV`]`=0` turns it off.
fn same_mesh_iteration_cap(b: &Bundle, admitted: bool) -> Result<bool, String> {
    if !admitted || !fast_unsteady_2d::env_switch_default_on(SAME_MESH_ITERATION_CAP_ENV)? {
        return Ok(false);
    }
    same_mesh::has_only_ungated_connections(b)
}

/// IC point levels and area precipitation apply to 2D-only diffusion-wave plans.
fn plan_admissions(b: &Bundle, mut admit: Admissions, two_d: bool) -> Admissions {
    let two_d_only = b
        .summary
        .plan_parameters
        .get("2D Only")
        .and_then(Value::as_text)
        == Some("True");
    let diffusion = matches!(
        TwoDEquations::from_plan_parameters(&b.summary.plan_parameters),
        TwoDEquations::DiffusionWave
    );
    admit.ic_point_levels &= two_d && two_d_only && diffusion;
    admit.precipitation_hydrograph |=
        fast_unsteady_bundle::precipitation_hydrograph::multi_area_dw(b);
    admit.precipitation_hydrograph &= two_d
        && two_d_only
        && (diffusion
            || matches!(
                TwoDEquations::from_plan_parameters(&b.summary.plan_parameters),
                TwoDEquations::ShallowWater
            ));
    // The precheck refuses the SWE-ELM connection forms outside mesh overflow. The crest read
    // needs no second opt-in: it acts only on connections the route admits, and the gated form
    // is admitted without one.
    let same_mesh_plan = two_d
        && two_d_only
        && (diffusion
            || matches!(
                TwoDEquations::from_plan_parameters(&b.summary.plan_parameters),
                TwoDEquations::ShallowWater
            ));
    admit.same_mesh_connections &= same_mesh_plan;
    admit.same_mesh_above_last_knot &= same_mesh_plan;
    admit.advanced_convergence &= two_d && two_d_only && diffusion;
    admit.wind &= two_d && two_d_only;
    admit
}

/// Whether crest faces are read above their last knot without an opt-in: a 2D-only HEC-RAS 7.0
/// diffusion-wave plan, on which HEC-RAS results cover such reads
/// (docs/same-mesh-connections.md, "Water above the last knot").
pub(crate) fn crest_extension_by_default(b: &Bundle) -> bool {
    let parameters = &b.summary.plan_parameters;
    b.summary.ruleset == Some(RuleSet::Hecras70)
        && parameters.get("2D Only").and_then(Value::as_text) == Some("True")
        && matches!(
            TwoDEquations::from_plan_parameters(parameters),
            TwoDEquations::DiffusionWave
        )
}

/// The capability report the CLI acts on, and the route when the plan is supported.
pub struct Assessment {
    pub report: CapabilityReport,
    pub route: Option<Route>,
    /// A gate and the reader behind it can refuse with the very same key.
    pub model_rejection: Option<Feature>,
}

pub fn assess(b: &Bundle, options: Options) -> Result<Assessment, String> {
    let areas_2d = has_2d(b)?;
    let overflow = areas_2d && !same_mesh::overflow_by_default(b)?.is_empty();
    let default_crest_extension = areas_2d && crest_extension_by_default(b);
    // A connection that needs the same-mesh opt-in needs no second one for its crest reads.
    let experimental = areas_2d
        && options.allow_unqualified_same_mesh
        && same_mesh::classify(b)?
            .iter()
            .any(same_mesh::Classified::is_qualified);
    let requested = Admissions {
        same_mesh_connections: options.allow_unqualified_same_mesh || overflow,
        same_mesh_above_last_knot: options.allow_unqualified_crest_extension
            || default_crest_extension
            || experimental,
        ..options.admissions
    };
    let options = Options {
        default_crest_extension,
        admissions: plan_admissions(b, requested, areas_2d),
        allow_unqualified_weir_decay: options.allow_unqualified_weir_decay
            && areas_2d
            && route::weir_decay_connections(b)?.is_some(),
        default_breach: areas_2d
            && options.solver.breaches_by_default()
            && route::breach_by_default(b)?,
        ..options
    };
    let options = Options {
        dw: DwOptIns {
            iteration_cap: options.dw.iteration_cap
                || same_mesh_iteration_cap(b, options.admissions.same_mesh_connections)?,
            ..options.dw
        },
        ..options
    };
    let mut report =
        fast_unsteady_bundle::capability::assess_admitting(b, options.forms, options.admissions)?;
    let (route, model_rejection) = if areas_2d {
        two_d(b, options, &mut report.features)?
    } else if is_fv(b) {
        (Some(fv(b, options, &mut report.features)?), None)
    } else {
        fd(b, options, &mut report.features)?;
        (Some(Route::Fd1d), None)
    };
    if options.dw.iteration_cap && has_2d(b)? {
        let gated = same_mesh::has_gated_connection(b)?;
        report.features.extend(cap_gate_conflict(options, gated));
    }
    if route.is_some_and(Route::steps_diffusion_wave) {
        if options.dw.iteration_cap {
            report.features.push(ok(
                route::UNQUALIFIED_ITERATION_CAP,
                "diffusion-wave steps limited to 2D Maximum Iterations + 1 solves and accepted \
                 there (the default with only ungated same-mesh connections, compared \
                 with HEC-RAS; otherwise opt-in)",
            ));
        }
        if options.solver == SolverChoice::GpuAmgVram {
            // The SWE engine's opt-in also selects the backend; it does not admit this path.
            report
                .features
                .push(if options.allow_unqualified_gpu_dw_vram {
                    ok(
                        route::UNQUALIFIED_GPU_DW_VRAM,
                        "standalone diffusion wave stepped by the experimental \
                         VRAM-resident CUDA engine (unqualified)",
                    )
                } else {
                    refuse(
                        route::UNQUALIFIED_GPU_DW_VRAM,
                        format!(
                            "--solver gpu-amg-vram on diffusion wave needs \
                             --allow-unqualified-feature {}",
                            route::UNQUALIFIED_GPU_DW_VRAM
                        ),
                        "P06",
                    )
                });
            // What the backend refuses of an admitted plan is known here, before `solve` does it.
            if options.allow_unqualified_gpu_dw_vram
                && let Some(Route::TwoD(engine)) = route
                && let Some(reason) =
                    route::planned_resident_refusal(b, engine, options.corrections, options.dw)?
            {
                report
                    .features
                    .push(refuse(route::VRAM_RESIDENT_UNAVAILABLE, reason, "P06"));
            }
        }
        if options.dw.partial_structure_seeds {
            report.features.push(ok(
                route::UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS,
                "later diffusion-wave local re-solve grids also seeded with internal-structure \
                 cells (static-confirmed, ungraded: no HEC-RAS result has been compared)",
            ));
        }
    }
    if let Some(planned) = &route
        && let Some(feature) = one_d_solver_feature(options.solver, planned)
    {
        report.features.push(feature);
    }
    if fast_unsteady_2d::dw::fenchel_gate_from_env()?.is_some()
        && let Some(planned) = route
    {
        report.features.push(if !options.allow_fenchel {
            refuse(FENCHEL_KEY, "FAST_UNSTEADY_2D_FENCHEL_GATE requires --allow-unqualified-feature solver.fenchel_gate", "experimental")
        } else if planned != Route::TwoD(route::Engine::DiffusionWave) || options.solver == SolverChoice::GpuAmgVram {
            refuse(FENCHEL_KEY, "Fenchel stopping requires standalone host diffusion wave", "experimental")
        } else {
            ok(FENCHEL_KEY, "experimental Fenchel stopping criterion")
        });
    }
    if options.dw_local_substep {
        use fast_unsteady_2d::dw_substep::{DIFFERENCE, KEY};
        let admitted = if route != Some(Route::TwoD(route::Engine::DiffusionWave))
            || options.solver.backend().is_some_and(route::Backend::is_amg)
            || options.follow_ras_exactly
            || options.corrections.drying_cell_mass
        {
            Err("requires standalone CPU direct diffusion wave without --follow-ras-exactly or the drying correction".to_owned())
        } else {
            route::planned_substep(b)
        };
        report.features.push(match admitted {
            Ok(()) => ok(KEY, DIFFERENCE),
            Err(reason) => refuse(KEY, reason, "experimental"),
        });
    }
    if options.strict_volume
        && let Some(planned) = &route
    {
        report
            .features
            .push(strict_volume_feature(options.solver, planned));
    }
    let mut report = finish(report);
    let route = route.filter(|_| report.is_supported());
    if route.is_some() {
        for &key in MARKED_UNQUALIFIED_FEATURE_KEYS {
            if key == route::UNQUALIFIED_WEIR_DECAY && !options.allow_unqualified_weir_decay {
                continue;
            }
            if key == AREA_PRECIPITATION
                && fast_unsteady_bundle::precipitation_hydrograph::multi_area_dw(b)
            {
                continue;
            }
            // The breach form that needs no opt-in is not marked, with or without the key.
            if key == route::UNQUALIFIED_BREACH && options.default_breach {
                continue;
            }
            // Nor is the solve limit that comes with connections admitted without an opt-in.
            if key == route::UNQUALIFIED_ITERATION_CAP && overflow {
                continue;
            }
            // The key also names the capability feature of every prior water-surface start,
            // which the diffusion-wave route admits by default: recorded only under the opt-in.
            if key == Gate::PriorWaterSurface.name()
                && !options.gates.contains(Gate::PriorWaterSurface)
            {
                continue;
            }
            if report.features.iter().any(|f| f.key == key) {
                report.record_unqualified_feature_used(key);
            }
        }
    }
    Ok(Assessment {
        report,
        route,
        model_rejection,
    })
}

/// The refused feature `capabilities` reports for a refusal the FD model raised while it was
/// read. Malformed input (`bundle.invalid`) is an error, not a capability verdict, so it has no
/// feature: `solve` keeps reporting it as invalid input.
fn model_refusal_feature(refusal: &Refusal) -> Option<Feature> {
    if refusal.invalid {
        return None;
    }
    Some(refuse(
        &refusal.feature,
        refusal.detail.clone(),
        &refusal.planned_phase,
    ))
}

/// The one place an FD 1D plan's model is read for a verdict. `capabilities` (through [`fd`]) and
/// `solve` both call it with the caller's [`Options`], so a refusal the model raises, and any
/// opt-in that lifts one, reach both commands together. A refusal that depends on the opt-in
/// belongs here, not in a second read of the options at either call site.
pub fn read_fd_model(
    b: &Bundle,
    ic_oracle: Option<&std::path::Path>,
    options: Options,
) -> Result<Model, Refusal> {
    let mut model = Model::from_bundle_with_inline_opt_ins(
        b,
        ic_oracle,
        options.forms,
        options.inline_opt_ins(),
    )?;
    model.bridge_curve_memory = options.allow_unqualified_bridge_curve_memory;
    if options.allow_unqualified_modified_puls {
        model.attach_modified_puls(b)?;
    }
    if options.allow_unqualified_midnight_restart_name {
        model.admit_midnight_restart_name(b);
    }
    Ok(model)
}

fn fd(b: &Bundle, options: Options, features: &mut Vec<Feature>) -> Result<(), String> {
    // Opted in, and the only routing section is the Modified Puls one: lift the bundle's
    // refusal. The model read below then refuses every other shape.
    let routed: Vec<&String> = b
        .summary
        .execution_sidecar
        .sections
        .iter()
        .filter(|title| {
            let title = title.to_ascii_lowercase();
            ["routing", "puls", "muskingum"]
                .iter()
                .any(|word| title.contains(word))
        })
        .collect();
    if options.allow_unqualified_modified_puls
        && routed.len() == 1
        && routed[0] == "Modified Puls Routing"
    {
        features.retain(|f| f.key != "geometry.routing_reach");
        features.push(ok(
            UNQUALIFIED_MODIFIED_PULS,
            "Modified Puls routing reach (opt-in, not natively qualified)",
        ));
    }
    // A single inline structure (IBCTYP = [2]) has always been solved through the FD path even
    // though the bundle report refuses `geometry.structures`.
    let hard_refused = |f: &Feature| is_refused(f) && !is_advisory(f);
    let only_structures = features.iter().any(hard_refused)
        && features
            .iter()
            .filter(|f| hard_refused(f))
            .all(|f| f.key == "geometry.structures");
    if only_structures
        && b.h5
            .i32_array("Geometry/GeomPreprocess/IBC_CON/IBCTYP")
            .is_ok_and(|(_, v)| v == [2])
    {
        for f in features.iter_mut().filter(|f| hard_refused(f)) {
            f.support = Support::Supported;
            f.detail = format!("{} (single inline structure, FD path)", f.detail);
        }
    }
    // `solve` reads this model and refuses what the engine cannot represent (an inline gate
    // method, an unqualified rule set, ...), none of which the bundle report sees. Read it here
    // too, so a plan `capabilities` supports is a plan `solve` accepts. Plans already refused
    // are not read, except for an advisory refusal, which does not stop the read.
    if !features.iter().any(hard_refused) {
        match read_fd_model(b, None, options) {
            Ok(model) => {
                if model.uses_broad_sluice() {
                    let detail =
                        "inline gate: Method 0 sluice on a broad-crested spillway, free flow";
                    features.push(ok(BROAD_SLUICE_KEY, detail));
                    if options.allow_unqualified_inline_ic {
                        let detail = "gate starting trials and standard gravity (opt-in, ungraded)";
                        features.push(ok(INLINE_IC_KEY, detail));
                    }
                    if options.allow_unqualified_gate_regimes {
                        let detail = "broad-crested sluice closed, sill, blended and submerged \
                                      regimes (opt-in, not qualified)";
                        features.push(ok(GATE_REGIMES_KEY, detail));
                    }
                }
                if model.uses_inline_culvert() {
                    let detail = "inline culvert groups without gates (L2 against HEC-RAS 7.0.2, \
                                  derived ContExp fixtures)";
                    features.push(ok(INLINE_CULVERT_KEY, detail));
                }
                if model.uses_bare_inline_weir() {
                    let detail = "inline weir without gates (L2 against HEC-RAS 7.0.2, derived \
                                  ContExp fixtures)";
                    features.push(ok(INLINE_WEIR_KEY, detail));
                }
                // The FD engine applies the cross section minor loss: the advisory refusal the
                // bundle report raised becomes a supported feature on this route.
                if model.applies_minor_loss() {
                    for f in features.iter_mut().filter(|f| f.key == XS_MINOR_LOSS_KEY) {
                        f.support = Support::Supported;
                        f.detail = f.detail.replace(
                            "; the engine does not apply cross section minor loss",
                            "; applied on the FD path",
                        );
                    }
                }
                // Listed only where the plan has a rated crossing for the choice to act on.
                if model.bridge_curve_memory && !model.crossing_nodes().is_empty() {
                    let detail = "rated crossings keep their curve index (assumption)";
                    features.push(ok(BRIDGE_CURVE_MEMORY_KEY, detail));
                }
            }
            Err(refusal) => features.extend(model_refusal_feature(&refusal)),
        }
    }
    Ok(())
}

/// Resolve the default once for both FV admission and execution.
pub fn fv_backend(solver: SolverChoice, mkl_linked: bool) -> SolverChoice {
    match solver {
        SolverChoice::Default if mkl_linked => SolverChoice::Mkl,
        SolverChoice::Default => SolverChoice::Faer,
        other => other,
    }
}

fn fv_backend_feature(
    options: Options,
    stage: bool,
    mkl_linked: bool,
    faer_built: bool,
    route: Route,
) -> Option<Feature> {
    let unavailable = match fv_backend(options.solver, mkl_linked) {
        SolverChoice::Mkl if !mkl_linked => "mkl",
        SolverChoice::Faer if !faer_built => "faer",
        SolverChoice::Faer if stage => {
            return Some(if options.allow_faer_fv_stage {
                ok(
                    FAER_FV_STAGE,
                    "FV downstream stage with faer and scalar arithmetic (unqualified)",
                )
            } else {
                refuse(
                    FAER_FV_STAGE,
                    format!(
                        "FV downstream stage hydrographs with faer need --allow-unqualified-feature {FAER_FV_STAGE} or use --solver mkl"
                    ),
                    "experimental",
                )
            });
        }
        // The separate 1D solver guard refuses all AMG requests.
        _ => return None,
    };
    Some(refuse(
        "route.solve_rejected",
        format!(
            "{}: FV backend {unavailable} is unavailable in this build",
            route.name()
        ),
        "build",
    ))
}

fn fv(b: &Bundle, options: Options, features: &mut Vec<Feature>) -> Result<Route, String> {
    let structures =
        b.h5.shape("Geometry/Structures/Attributes")?
            .and_then(|s| s.first().copied())
            .unwrap_or(0);
    let lateral_pool = features.iter().any(|f| f.key == "geometry.fv_lateral_pool");
    let crossings = structures > 0 && !lateral_pool;
    let allowed: Vec<&str> = COMMON_OK.iter().chain(FV_OK).copied().collect();
    deny_unqualified(features, &allowed, "finite-volume 1D");
    if !(cfg!(feature = "faer") || cfg!(feature = "mkl-link")) {
        features.push(refuse(
            "route.backend_unavailable",
            "this build has no FV linear-solver backend (build with faer or mkl-link)",
            "build",
        ));
    }
    let route = Route::Fv1d { crossings };
    let stage = features.iter().any(|f| f.key == "bc.stage_hydrographs");
    // WetStep rejects this combination on every backend, even with the faer stage opt-in.
    if lateral_pool && stage {
        features.push(refuse(
            "route.solve_rejected",
            format!(
                "{}: Q1D lateral pool with a prescribed downstream stage is unqualified",
                route.name()
            ),
            "unknown",
        ));
    } else if cfg!(feature = "faer") || cfg!(feature = "mkl-link") {
        features.extend(fv_backend_feature(
            options,
            stage,
            cfg!(feature = "mkl-link"),
            cfg!(feature = "faer"),
            route,
        ));
    }
    features.push(ok(
        "engine.fv1d",
        if crossings {
            format!("finite-volume 1D with {structures} bridge or culvert crossing(s)")
        } else {
            "finite-volume 1D".into()
        },
    ));
    Ok(route)
}

/// Admits or explains the plan's rule set on a 2D path. Returns the rule-set key the path may
/// allow, if any. `mkl` is the oneMKL runtime this process loaded: 6.6 SWE-ELM is qualified only
/// on the oneMKL 2021.3 runtime HEC-RAS 6.6 ships (the HEC-RAS 6.6 build), and 7.0 SWE-ELM only
/// on the standard build's runtime.
fn two_d_ruleset(
    ruleset: Option<RuleSet>,
    equations: TwoDEquations,
    mkl: Option<(u32, u32)>,
    options: Options,
    two_d_only: bool,
    features: &mut [Feature],
) -> Option<&'static str> {
    let ruleset = ruleset?;
    let key = match ruleset {
        RuleSet::Hecras70 => RULESET_70,
        RuleSet::Hecras66 => RULESET_66,
    };
    let f = features.iter_mut().find(|f| f.key == key)?;
    let admitted = match ruleset {
        RuleSet::Hecras70 => None,
        RuleSet::Hecras66 => Some(RULESET_66),
    };
    if ruleset == RuleSet::Hecras66 && !two_d_only {
        f.detail = format!(
            "{}; the coupled 1D + 2D route runs only under the 7.0 rule set",
            f.detail
        );
        return None;
    }
    if ruleset.qualified_2d(equations, mkl) {
        f.support = Support::Supported;
        if ruleset == RuleSet::Hecras66 {
            let what = match equations {
                TwoDEquations::DiffusionWave => "diffusion wave: qualified",
                TwoDEquations::ShallowWater => "SWE-ELM: qualified on the oneMKL 2021.3 runtime",
            };
            f.detail = format!("{} ({what})", f.detail);
        }
        return admitted;
    }
    if ruleset == RuleSet::Hecras70 {
        f.support = Support::Refused {
            planned: "standard build".into(),
        };
    }
    f.detail = match ruleset {
        RuleSet::Hecras66 => format!(
            "{}; 6.6 SWE-ELM is qualified only on the oneMKL 2021.3 runtime HEC-RAS 6.6 ships              (the HEC-RAS 6.6 build of fast-unsteady); this process loaded {}",
            f.detail,
            mkl_label(mkl)
        ),
        RuleSet::Hecras70 => format!(
            "{}; 7.0 SWE-ELM is qualified on the standard build's oneMKL runtime; this process              loaded {} (the HEC-RAS 6.6 build)",
            f.detail,
            mkl_label(mkl)
        ),
    };
    if options.allow_unqualified_ruleset {
        f.support = Support::Supported;
        f.detail = format!(
            "{} (admitted unqualified by --allow-unqualified-ruleset; results are for              qualification only)",
            f.detail
        );
        return admitted;
    }
    f.detail = format!(
        "{}; pass --allow-unqualified-ruleset to solve it for qualification",
        f.detail
    );
    None
}

fn mkl_label(mkl: Option<(u32, u32)>) -> String {
    mkl.map_or_else(
        || "no oneMKL runtime".to_owned(),
        |(year, update)| format!("oneMKL {year}.{update}"),
    )
}

/// Whether an SI plan is solved on this route: HEC-RAS computes an SI plan in US Customary
/// units and so does the engine ([`fast_unsteady_bundle::units`]), on the standalone 2D
/// diffusion-wave and SWE-ELM routes that were graded against it in SI.
fn si_route(two_d_only: bool, engine: route::Engine) -> bool {
    two_d_only && matches!(engine, route::Engine::DiffusionWave | route::Engine::SweElm)
}

fn two_d(
    b: &Bundle,
    options: Options,
    features: &mut Vec<Feature>,
) -> Result<(Option<Route>, Option<Feature>), String> {
    let two_d_only = b
        .summary
        .plan_parameters
        .get("2D Only")
        .and_then(Value::as_text)
        == Some("True");
    let equations = TwoDEquations::from_plan_parameters(&b.summary.plan_parameters);
    let mkl = fast_unsteady_linalg::mkl_version().map(|(v, _)| v);
    let ruleset_ok = two_d_ruleset(
        b.summary.ruleset,
        equations,
        mkl,
        options,
        two_d_only,
        features,
    );
    let converts = if two_d_only {
        TWO_D_ONLY_CONVERTS
    } else {
        COUPLED_CONVERTS
    };
    let mut admitted = Vec::new();
    let mut pre: Vec<Feature> = Vec::new();
    for r in route::precheck_with(b, options.admissions)? {
        if r.key == Gate::Bridges2d.name() && r.gate.is_none() {
            // A deck collision prevents construction regardless of the bridge
            // opt-in. The unbuilt route cannot settle generic bundle markers.
            features.retain(|f| !is_refused(f) || !provisional_2d_key(&f.key));
        }
        if r.key == route::UNQUALIFIED_BREACH && options.default_breach {
            admitted.push(ok(
                r.key,
                "breach of a connection inside one 2D area or from a storage area into it \
                 (fixed-step diffusion wave on a CPU solver)",
            ));
            continue;
        }
        // A coupled plan is built with its breach too: the route refuses the forms it lacks.
        if (two_d_only || r.key == route::UNQUALIFIED_BREACH) && options.admits_unqualified(r.key) {
            admitted.push(ok(
                r.key,
                format!(
                    "{} (admitted unqualified by --allow-unqualified-feature; results are for qualification only)",
                    r.detail
                ),
            ));
        } else if let Some(gate) = options.admitting_gate(&r, two_d_only)
            && (!matches!(
                gate,
                Gate::DeficitConstant | Gate::GreenAmpt | Gate::PriorWaterSurface
            ) || b.summary.ruleset == Some(RuleSet::Hecras70))
        {
            admitted.push(ok(
                gate.name(),
                format!(
                    "{} (admitted unqualified by --allow-unqualified-feature {}; results are for qualification only)",
                    r.detail,
                    gate.name()
                ),
            ));
        } else {
            pre.push(refuse(r.key, r.detail, r.planned));
        }
    }
    let (rain_in_form, courant_in_form) = route::rain_courant_admitted(b)?;
    // The SWE-ELM Courant form names its own scope.
    let form = if rain_in_form || courant_in_form {
        route::qualified_admission(b)?.map_or(route::QUALIFIED_FORM, |a| a.form)
    } else {
        route::QUALIFIED_FORM
    };
    for (inside, key, what) in [
        (rain_in_form, route::UNQUALIFIED_RAIN, "2D gridded rainfall"),
        (
            courant_in_form,
            route::UNQUALIFIED_ADAPTIVE,
            "Courant-controlled adaptive computation interval",
        ),
    ] {
        if inside {
            admitted.push(ok(key, format!("{what} ({form})")));
        }
    }
    let overflow = same_mesh::overflow_by_default(b)?;
    for name in &overflow {
        admitted.push(ok(
            same_mesh::OVERFLOW_KEY,
            format!(
                "{name}: connection without gates inside one 2D area (overflow through the mesh or \
                 by the weir equation)"
            ),
        ));
    }
    for name in same_mesh::admitted_by_default(b)? {
        if overflow.contains(&name) {
            continue;
        }
        admitted.push(ok(
            same_mesh::REFUSAL_KEY,
            format!(
                "{name}: gated connection inside one 2D area (overflow through the mesh, one \
                 prescribed sluice gate group)"
            ),
        ));
    }
    const WEIR_DECAY_EXPONENT: &str = route::UNQUALIFIED_WEIR_DECAY;
    const GATE_DECAY_EXPONENT: &str = "plan.gate_submergence_decay_exponent";
    let same_mesh_admitted = options.allow_unqualified_same_mesh
        && admitted.iter().any(|f| f.key == same_mesh::UNQUALIFIED_KEY);
    let switches = if same_mesh_admitted {
        fast_unsteady_2d::RuleSwitches::from_env().unwrap_or_default()
    } else {
        fast_unsteady_2d::RuleSwitches::default()
    };
    // Overflow through the mesh has no submergence factor. A storage-area connection beside it has
    // one, so a plan that also holds one keeps the exponent's own opt-in.
    let same_mesh_weir = same_mesh_admitted
        || (!overflow.is_empty()
            && route::weir_decay_connections(b)? == Some(route::WeirDecayConnections::Mesh));
    let gate_decay_inactive = switches.same_mesh_user_gate
        && features.iter().any(|f| f.key == GATE_DECAY_EXPONENT)
        && b.h5
            .compound_number("Geometry/Structures/Gate Groups/Attributes", "Method")?
            .iter()
            .all(|&method| method == 4.0);
    if !options.resident_plan_probe && route::Backend::default_available().is_none() {
        pre.push(refuse(
            "route.backend_unavailable",
            "this build has no 2D linear-solver backend (build with faer or mkl-link)",
            "build",
        ));
    }
    // The WS tolerances are read only by the advanced convergence test; the opt-in that solves
    // it with the standard test (and is itself recorded as admitted unqualified) admits them.
    if options.admissions.advanced_convergence {
        features.retain(|f| f.key != WS_CONVERGENCE_TOLERANCE);
    }
    // Build the model only when nothing else refuses the plan. A refused rule set does not
    // stop the build on a 2D-only plan, so the report still lists every other refusal.
    let blocking = features.iter().any(|f| {
        is_refused(f)
            && !is_advisory(f)
            && !converts.contains(&f.key.as_str())
            && !TWO_D_STRUCTURAL.contains(&f.key.as_str())
            && !((same_mesh_weir || options.allow_unqualified_weir_decay)
                && f.key == WEIR_DECAY_EXPONENT)
            && !(gate_decay_inactive && f.key == GATE_DECAY_EXPONENT)
            // Built so the route can show its gates run only the free sluice law; the refusal
            // stays when it cannot.
            && !(two_d_only && f.key == GATE_DECAY_EXPONENT)
            && !(two_d_only && f.key == RULESET_66)
            // Built so the route can name its engine; the refusal stays on any other engine.
            && !(two_d_only && f.key == SI_UNITS_KEY)
            && !((options.allow_unqualified_breach || options.default_breach)
                && f.key == route::UNQUALIFIED_BREACH)
    });
    let built = if pre.is_empty() && !blocking {
        let build = if admitted
            .iter()
            .any(|feature| feature.key == route::UNQUALIFIED_DW_RESTART)
        {
            route::build_with_restart
        } else {
            route::build_with
        };
        Some(build(
            b,
            &BuildOptions {
                allow_breach: options.allow_unqualified_breach || options.default_breach,
                allow_swe_rain: options.allow_unqualified_rain,
                gates: options.gates,
                ic_point_levels: options.admissions.ic_point_levels,
                precipitation_hydrograph: options.admissions.precipitation_hydrograph,
                same_mesh_connections: options.admissions.same_mesh_connections,
                same_mesh_above_last_knot: options.admissions.same_mesh_above_last_knot,
                advanced_convergence: options.admissions.advanced_convergence,
            },
        )?)
    } else {
        None
    };
    let mut result = None;
    let mut rejection = None;
    match built {
        Some(Ok(r)) => {
            let path = r.engine.name();
            if options.gates.contains(Gate::NepinFace) {
                let key = Gate::NepinFace.name();
                if r.engine == route::Engine::SweElm && options.solver != SolverChoice::GpuAmgVram {
                    admitted.push(ok(key,"CPU SWE-ELM local face solves and emptied-cell convergence test (unqualified)"));
                } else {
                    features.push(refuse(
                        key,
                        "NEPIN-Face requires the standalone CPU SWE-ELM engine",
                        "experimental",
                    ));
                }
            }
            // A backend the engine cannot run is refused with the route, as `solve` refuses it.
            if let Some(backend) = options.solver.backend()
                && let Some(refusal) = route::admission::solver_refusal_with_amg_swe(
                    r.engine,
                    backend,
                    options.allow_amg_swe,
                )
            {
                features.push(refuse(refusal.key, refusal.detail, refusal.planned));
            }
            if options.solver == SolverChoice::Amg
                && r.engine == route::Engine::SweElm
                && options.allow_amg_swe
            {
                admitted.push(ok(route::UNQUALIFIED_AMG_SWE, "experimental CPU AMG on SWE-ELM (prior comparison outside L2, 0.371 ft stage error)"));
            }
            if options.solver == SolverChoice::GpuAmgVram
                && r.engine == route::Engine::SweElm
                && b.summary.ruleset == Some(RuleSet::Hecras66)
            {
                features.push(refuse(route::VRAM_RESIDENT_UNAVAILABLE, "The resident SWE engine lacks the 6.6 velocity and friction rules. Use a host solver or gpu-amg", "P4b"));
            }
            if matches!(
                options.solver,
                SolverChoice::GpuAmg | SolverChoice::GpuAmgVram
            ) && matches!(
                r.engine,
                route::Engine::SweElm | route::Engine::SweLia | route::Engine::CoupledSweElm
            ) {
                if options.allow_unqualified_gpu_swe {
                    admitted.push(ok(
                        route::UNQUALIFIED_GPU_SWE,
                        if options.solver == SolverChoice::GpuAmg {
                            "experimental hybrid SWE pressure solve with host physics and coupling"
                        } else {
                            "experimental resident SWE engine, subject to device feature checks"
                        },
                    ));
                } else {
                    features.push(refuse(
                        route::UNQUALIFIED_GPU_SWE,
                        format!(
                            "GPU solve on {} needs --allow-unqualified-feature {}",
                            r.engine.name(),
                            route::UNQUALIFIED_GPU_SWE
                        ),
                        "GAP-22b",
                    ));
                }
            }
            if !options.resident_plan_probe
                && let Some(feature) = two_d_backend_unavailable(options.solver)
            {
                features.push(feature);
            }
            if !two_d_only && !r.accounts_breach {
                refuse_unrouted_breach(features, &mut admitted, path);
            }
            if r.engine == route::Engine::CoupledSweElm
                && let Some(backend) = options
                    .solver
                    .backend()
                    .filter(|b| !b.is_amg() && !b.available())
            {
                features.push(refuse(
                    "route.backend_unavailable",
                    format!("2D backend {} is unavailable in this build", backend.name()),
                    "build",
                ));
            }
            // A storage-area connection honours the exponent only on the level-pool path.
            let weir_decay_opted = options.allow_unqualified_weir_decay
                && (r.accounts_storage_areas
                    || route::weir_decay_connections(b)?
                        != Some(route::WeirDecayConnections::WithPool));
            let weir_decay_accounted =
                weir_decay_opted || (same_mesh_weir && r.counts.same_mesh != 0);
            let gate_decay_free_sluice = two_d_only
                && free_sluice_gates_only(&r, mesh_connection::two_mesh_crest_laws_from_env()?);
            // The diffusion-wave writer is the default on every 2D-only route that books its
            // regions; the SWE-ELM writer stays behind its opt-in.
            let experimental_regions =
                two_d_only && r.accounts_calibration_regions && r.engine == route::Engine::SweElm;
            if options.allow_unqualified_crest_extension
                && options.admissions.same_mesh_above_last_knot
                && !options.default_crest_extension
                && r.counts.same_mesh != 0
            {
                admitted.push(ok(
                    same_mesh::CREST_ABOVE_LAST_KNOT_KEY,
                    "stepped crest faces are read above their last knot: the area grows by the \
                     face width and the wetted perimeter holds (admitted unqualified; results \
                     are for qualification only)",
                ));
            }
            if experimental_regions {
                admitted.push(ok(
                    Gate::SweRegions.name(),
                    "2D-only SWE-ELM calibration-region output admitted unqualified",
                ));
            }
            for f in features.iter_mut().filter(|f| is_refused(f)) {
                if weir_decay_accounted && f.key == WEIR_DECAY_EXPONENT {
                    f.support = Support::Supported;
                    f.detail = if weir_decay_opted {
                        format!(
                            "the two-mesh crest, same-mesh weir and breach opening raise their submergence factor to the plan's 1D–2D weir decay exponent; pool crests and gates run free (admitted unqualified by --allow-unqualified-feature {WEIR_DECAY_EXPONENT}; results are for qualification only)"
                        )
                    } else if switches.same_mesh_weir_equation {
                        "the same-mesh weir-equation route uses the plan's weir submergence exponent".into()
                    } else {
                        "the admitted same-mesh connection routes overflow through mesh faces; the 1D–2D weir decay exponent is inactive".into()
                    };
                    continue;
                }
                if gate_decay_inactive && f.key == GATE_DECAY_EXPONENT {
                    f.support = Support::Supported;
                    f.detail = "the admitted method-4 gate uses a discharge table without a gate submergence exponent".into();
                    continue;
                }
                if gate_decay_free_sluice && f.key == GATE_DECAY_EXPONENT {
                    f.support = Support::Supported;
                    f.detail = "every gate runs the free sluice law, which has no submergence factor (a run that leaves it stops); HEC-RAS 7.0.2 BaldEagle p18 and p19 with the gate exponent at 3 are bitwise identical to their default runs".into();
                    continue;
                }
                // Built only when the 2D precheck admitted the prior water surface (one
                // standalone area on the diffusion-wave or SWE-ELM engine).
                let accounted = converts.contains(&f.key.as_str())
                    || (f.key == SI_UNITS_KEY && si_route(two_d_only, r.engine))
                    || (f.key == fast_unsteady_bundle::capability::PRIOR_WS_KEY
                        && matches!(
                            r.engine,
                            route::Engine::DiffusionWave | route::Engine::SweElm
                        ))
                    || (f.key == route::UNQUALIFIED_BREACH && r.accounts_breach)
                    || (f.key == "geometry.structures" && r.accounts_structures)
                    || (f.key == "geometry.storage_areas" && r.accounts_storage_areas)
                    || (f.key == "geometry.calibration_region_output"
                        && r.accounts_calibration_regions);
                if accounted {
                    f.support = Support::Supported;
                    f.detail = if f.key == "geometry.calibration_region_output" {
                        if experimental_regions {
                            format!(
                                "calibration-region output handled by the {path} path under opt-in"
                            )
                        } else {
                            format!("calibration-region output written by the {path} path")
                        }
                    } else {
                        format!("{} (handled by the {path} path)", f.detail)
                    };
                }
            }
            let mut allowed: Vec<&str> = COMMON_OK.to_vec();
            allowed.extend(if two_d_only {
                TWO_D_ONLY_OK
            } else {
                COUPLED_OK
            });
            allowed.extend(converts);
            allowed.extend(ruleset_ok);
            allowed.extend(admitted.iter().map(|f| f.key.as_str()));
            if options.admissions.precipitation_hydrograph {
                allowed.push(AREA_PRECIPITATION);
            }
            if r.engine == route::Engine::DiffusionWave
                && admitted
                    .iter()
                    .any(|f| f.key == route::UNQUALIFIED_DW_RESTART)
            {
                allowed.push("ic.restart_file");
            }
            if si_route(two_d_only, r.engine) {
                allowed.push(SI_UNITS_KEY);
            }
            if r.accounts_structures {
                allowed.push("geometry.structures");
            }
            if weir_decay_accounted {
                allowed.push(WEIR_DECAY_EXPONENT);
            }
            if gate_decay_inactive || gate_decay_free_sluice {
                allowed.push(GATE_DECAY_EXPONENT);
            }
            if r.accounts_storage_areas {
                allowed.push("geometry.storage_areas");
            }
            // The direct interface model admits a non-default 1D theta only with its native
            // handover switch; with the switch off it refuses the plan when it reads it.
            if r.engine == route::Engine::DirectCoupledDiffusionWave {
                allowed.push("plan.theta");
            }
            if one_d_theta_inert(b.summary.ruleset, two_d_only, &r) {
                allowed.push("plan.theta");
            }
            if r.engine == route::Engine::CoupledFv1dDiffusionWave {
                allowed.push("plan.1d_finite_volume");
            }
            // A plan whose only structures are bridge or culvert crossings is reported as
            // `geometry.river_crossings`, not `geometry.structures`. A route that models bridges
            // and balances every structure row accounts for them.
            if r.accounts_structures && r.counts.bridges > 0 {
                allowed.push("geometry.river_crossings");
            }
            if r.accounts_lateral_inflows {
                allowed.push("bc.lateral_inflow");
            }
            if r.accounts_calibration_regions {
                allowed.push("geometry.calibration_region_output");
            }
            // The 2D precheck builds these routes on a prior water surface only inside its
            // applied form, admitted by default or under its opt-in.
            if matches!(
                r.engine,
                route::Engine::DiffusionWave | route::Engine::SweElm
            ) {
                allowed.push(fast_unsteady_bundle::capability::PRIOR_WS_KEY);
            }
            deny_unqualified(features, &allowed, path);
            if r.engine == route::Engine::DiffusionWave
                && !r.accounts_structures
                && fast_unsteady_bundle::precipitation_hydrograph::multi_area_dw(b)
            {
                features.push(ok(
                    "geometry.2d_independent_areas",
                    "independent fixed-step diffusion-wave meshes on the plan clock",
                ));
            }
            features.push(ok(&format!("engine.{path}"), r.detail));
            result = Some(Route::TwoD(r.engine));
        }
        Some(Err(r)) => {
            // Only a built route can settle these provisional bundle refusals.
            // Keep independent refusals and the exact reason the reader stopped.
            features.retain(|f| !is_refused(f) || !provisional_2d_key(&f.key));
            let feature = refuse(r.key, r.detail, r.planned);
            rejection = Some(feature.clone());
            features.push(feature);
        }
        None => {}
    }
    if result.is_none() {
        // Without a built route an admitted breach or gate has nothing to qualify.
        admitted.retain(|f| f.key != route::UNQUALIFIED_BREACH && Gate::parse(&f.key).is_none());
    }
    // The bundle report already carries this refusal when the HDF includes breach metadata.
    if features.iter().any(|f| f.key == route::UNQUALIFIED_BREACH) {
        pre.retain(|f| f.key != route::UNQUALIFIED_BREACH);
        if let Some(admission) = admitted.iter().find(|f| f.key == route::UNQUALIFIED_BREACH)
            && let Some(feature) = features
                .iter_mut()
                .find(|f| f.key == route::UNQUALIFIED_BREACH)
        {
            feature.detail.clone_from(&admission.detail);
        }
        admitted.retain(|f| f.key != route::UNQUALIFIED_BREACH);
    }
    features.extend(pre);
    features.extend(admitted);
    // Last, so that it also covers what the caller opted in to.
    if result.is_some() && b.summary.units_system == fast_unsteady_bundle::units::SI {
        deny_unqualified(features, SI_OK, "SI Units");
    }
    Ok((result, rejection))
}

/// Take back an admitted breach that the built route does not model.
fn refuse_unrouted_breach(features: &mut Vec<Feature>, admitted: &mut Vec<Feature>, path: &str) {
    let before = admitted.len();
    admitted.retain(|f| f.key != route::UNQUALIFIED_BREACH);
    if admitted.len() != before && !features.iter().any(|f| f.key == route::UNQUALIFIED_BREACH) {
        let detail = format!("the {path} path does not model this breach");
        features.push(refuse(route::UNQUALIFIED_BREACH, detail, "P4"));
    }
}

/// Whether `1D Theta` has nothing to weight: a HEC-RAS 6.6 plan of diffusion-wave areas without a
/// reach or a storage area. HEC-RAS 6.6 gives BaldEagle p03 bitwise the same with 1 and with 0.6;
/// no 7.0 plan of this kind has been compared, so the 7.0 rule set keeps its refusal.
fn one_d_theta_inert(ruleset: Option<RuleSet>, two_d_only: bool, r: &route::Route) -> bool {
    ruleset == Some(RuleSet::Hecras66)
        && two_d_only
        && r.engine == route::Engine::DiffusionWave
        && !r.accounts_storage_areas
}

/// Whether every structure of a built 2D-only diffusion-wave route is a gated connection whose
/// gates run only the free sluice law: the level-pool storage connection always, a two-mesh
/// connection with the crest-law switch off. That law has no submergence factor, and a run
/// whose gate leaves it stops, so the 1D-2D gate submergence decay exponent cannot change it.
/// A level-pool gate computes submerged states only under an exponent of 1 and stops on them
/// otherwise, so the same holds for it.
fn free_sluice_gates_only(r: &route::Route, crest_laws: bool) -> bool {
    let c = r.counts;
    r.engine == route::Engine::DiffusionWave
        && r.accounts_structures
        && c.laterals == 0
        && c.bridges == 0
        && c.same_mesh == 0
        && (c.pools != 0 || (c.mesh_links != 0 && !crest_laws))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A breach on a GPU solver keeps its opt-in, whatever the plan's form.
    #[test]
    fn only_the_cpu_solvers_take_a_breach_by_default() {
        for (solver, expected) in [
            (SolverChoice::Default, true),
            (SolverChoice::Mkl, true),
            (SolverChoice::Faer, true),
            (SolverChoice::Amg, true),
            (SolverChoice::GpuAmg, false),
            (SolverChoice::GpuAmgVram, false),
        ] {
            assert_eq!(solver.breaches_by_default(), expected, "{solver:?}");
        }
        assert!(!Options::default().default_breach);
    }

    #[test]
    fn a_breach_the_built_route_lacks_is_refused_again() {
        let breach = || ok(route::UNQUALIFIED_BREACH, "admitted");
        let mut features = Vec::new();
        let mut admitted = vec![breach(), ok("event.other", "kept")];
        refuse_unrouted_breach(&mut features, &mut admitted, "1d_2d_coupled_swe_elm");
        let keys: Vec<_> = admitted.iter().map(|f| f.key.as_str()).collect();
        assert_eq!(keys, ["event.other"]);
        assert_eq!(features.len(), 1);
        assert_eq!(features[0].key, route::UNQUALIFIED_BREACH);
        assert!(matches!(features[0].support, Support::Refused { .. }));
        // An earlier refusal is not repeated, and a plan without a breach gains none.
        admitted.push(breach());
        refuse_unrouted_breach(&mut features, &mut admitted, "1d_2d_coupled_swe_elm");
        refuse_unrouted_breach(&mut features, &mut admitted, "1d_2d_coupled_swe_elm");
        assert_eq!(features.len(), 1);
    }

    #[test]
    fn the_1d_theta_is_inert_only_on_a_hecras66_diffusion_wave_plan_without_1d_parts() {
        let route = |engine, pools| route::Route {
            engine,
            accounts_structures: false,
            accounts_storage_areas: pools,
            accounts_lateral_inflows: false,
            accounts_calibration_regions: false,
            accounts_breach: false,
            counts: route::admission::RouteCounts::default(),
            detail: String::new(),
        };
        let dw = route(route::Engine::DiffusionWave, false);
        assert!(one_d_theta_inert(Some(RuleSet::Hecras66), true, &dw));
        assert!(!one_d_theta_inert(Some(RuleSet::Hecras70), true, &dw));
        assert!(!one_d_theta_inert(None, true, &dw));
        assert!(!one_d_theta_inert(Some(RuleSet::Hecras66), false, &dw));
        let pools = route(route::Engine::DiffusionWave, true);
        assert!(!one_d_theta_inert(Some(RuleSet::Hecras66), true, &pools));
        let swe = route(route::Engine::SweElm, false);
        assert!(!one_d_theta_inert(Some(RuleSet::Hecras66), true, &swe));
    }

    #[test]
    fn the_gate_decay_exponent_is_accepted_only_where_every_gate_runs_free_sluice_flow() {
        let route = |counts: route::admission::RouteCounts| route::Route {
            engine: route::Engine::DiffusionWave,
            accounts_structures: true,
            accounts_storage_areas: counts.pools != 0,
            accounts_lateral_inflows: false,
            accounts_calibration_regions: false,
            accounts_breach: false,
            counts,
            detail: String::new(),
        };
        let with = |set: fn(&mut route::admission::RouteCounts)| {
            let mut counts = route::admission::RouteCounts::default();
            set(&mut counts);
            route(counts)
        };
        let pool = with(|c| c.pools = 1);
        let links = with(|c| c.mesh_links = 1);
        assert!(free_sluice_gates_only(&pool, false));
        assert!(free_sluice_gates_only(&pool, true));
        assert!(free_sluice_gates_only(&links, false));
        // Behind the crest-law switch a two-mesh gate takes a submerged law.
        assert!(!free_sluice_gates_only(&links, true));
        // Same-mesh connections, laterals and no counted structure keep the refusal.
        for other in [
            with(|c| c.same_mesh = 2),
            with(|c| c.laterals = 1),
            with(|_| {}),
        ] {
            assert!(!free_sluice_gates_only(&other, false), "{other:?}");
        }
        let mut unaccounted = pool.clone();
        unaccounted.accounts_structures = false;
        assert!(!free_sluice_gates_only(&unaccounted, false));
        let mut swe = pool;
        swe.engine = route::Engine::SweElm;
        assert!(!free_sluice_gates_only(&swe, false));
    }

    #[test]
    fn an_explicit_coupled_swe_gate_only_waives_a_tagged_refusal() {
        let gate = Gate::CoupledSweElm;
        let tagged = route::Refusal {
            key: gate.name(),
            detail: "coupled SWE-ELM".into(),
            planned: "P4b",
            gate: Some(gate),
        };
        let untagged = route::Refusal {
            gate: None,
            ..tagged.clone()
        };
        assert_eq!(Options::default().admitting_gate(&tagged, false), None);
        let options = Options {
            gates: GateSet::default().with(gate),
            ..Options::default()
        };
        assert_eq!(options.admitting_gate(&tagged, false), Some(gate));
        assert_eq!(options.admitting_gate(&untagged, false), None);
    }

    #[test]
    #[ignore = "requires the verified P7 plan HDF and its compiled sidecars"]
    fn verified_p7_bundle_builds_only_with_the_coupled_swe_gate() {
        let path = std::path::PathBuf::from(std::env::var_os("FAST_UNSTEADY_P7_PLAN").unwrap());
        let bundle = Bundle::open(&path, None).unwrap();
        let super::Assessment {
            report: refused,
            route: engine,
            ..
        } = assess(&bundle, Options::default()).unwrap();
        assert_eq!(engine, None);
        let gate = Gate::CoupledSweElm;
        assert!(refused.refusals().any(|feature| feature.key == gate.name()));
        let options = Options {
            gates: GateSet::default().with(gate),
            ..Options::default()
        };
        let super::Assessment {
            report,
            route: engine,
            ..
        } = assess(&bundle, options).unwrap();
        assert_eq!(
            engine,
            Some(Route::TwoD(route::Engine::CoupledSweElm)),
            "{report:?}"
        );
        assert_eq!(report.unqualified_features_used, [gate.name()]);
    }

    /// ras-commander reports these names and keys; changing one is a contract change.
    #[test]
    fn route_names_and_converted_keys_are_stable() {
        let names: Vec<_> = [
            Route::Fd1d,
            Route::Fv1d { crossings: false },
            Route::Fv1d { crossings: true },
            Route::TwoD(route::Engine::DiffusionWave),
            Route::TwoD(route::Engine::SweElm),
            Route::TwoD(route::Engine::SweLia),
            Route::TwoD(route::Engine::CoupledDiffusionWave),
            Route::TwoD(route::Engine::CoupledSweElm),
            Route::TwoD(route::Engine::CoupledFv1dDiffusionWave),
            Route::TwoD(route::Engine::DirectCoupledDiffusionWave),
        ]
        .into_iter()
        .map(Route::name)
        .collect();
        assert_eq!(
            names,
            [
                "fd1d",
                "fv1d",
                "fv1d_crossings",
                "2d_diffusion_wave",
                "2d_swe_elm",
                "2d_swe_lia",
                "1d_2d_coupled_diffusion_wave",
                "1d_2d_coupled_swe_elm",
                "fv1d_2d_coupled_diffusion_wave",
                "1d_2d_direct_diffusion_wave"
            ]
        );
        assert_eq!(
            TWO_D_ONLY_CONVERTS,
            [
                "plan.2d_only",
                "geometry.2d_flow_areas",
                "geometry.bc_lines",
                "geometry.no_cross_sections",
                "geometry.2d_mesh_authoring"
            ]
        );
        assert_eq!(
            COUPLED_CONVERTS,
            [
                "geometry.2d_flow_areas",
                "geometry.bc_lines",
                "geometry.2d_mesh_authoring"
            ]
        );
        // The bundle classifies authoring groups under the key both converted lists name.
        assert!(TWO_D_ONLY_CONVERTS.contains(&fast_unsteady_bundle::capability::MESH_AUTHORING));
        assert!(COUPLED_CONVERTS.contains(&fast_unsteady_bundle::capability::MESH_AUTHORING));
        assert_eq!(route::Backend::parse("mkl"), Some(route::Backend::Mkl));
        assert_eq!(route::Backend::parse("faer"), Some(route::Backend::Faer));
        assert_eq!(route::Backend::parse("skyline"), None);
    }

    #[test]
    fn fv_lateral_gate_is_explicit_and_route_specific() {
        let key = "plan.2d_with_fv1d";
        let gate = Gate::parse(key).unwrap();
        assert_eq!(gate, Gate::CoupledFv1d);
        assert!(gate.applies_to_coupled());
        assert!(!Options::default().gates.contains(gate));
        assert!(Options::default().gates.with(gate).contains(gate));
        assert!(MARKED_UNQUALIFIED_FEATURE_KEYS.contains(&key));
        assert!(Route::TwoD(route::Engine::CoupledFv1dDiffusionWave).steps_diffusion_wave());
    }

    #[test]
    fn unqualified_supported_features_become_refusals() {
        let mut features = vec![
            ok("units.us_customary", "US Customary"),
            ok("ic.restart_file", "Restart File: x.rst"),
            refuse("plan.breach", "breach", "P3"),
        ];
        deny_unqualified(&mut features, COMMON_OK, "test");
        let added: Vec<_> = features[3..].iter().map(|f| (&f.key, &f.detail)).collect();
        assert_eq!(added.len(), 1);
        assert_eq!(added[0].0, "route.unqualified_feature");
        assert!(added[0].1.starts_with("ic.restart_file: "));
    }

    #[test]
    fn si_plans_run_only_on_the_standalone_diffusion_wave_and_swe_elm_routes() {
        use route::Engine;
        assert!(si_route(true, Engine::DiffusionWave));
        assert!(si_route(true, Engine::SweElm));
        for engine in [
            Engine::SweLia,
            Engine::CoupledDiffusionWave,
            Engine::CoupledSweElm,
            Engine::CoupledFv1dDiffusionWave,
            Engine::DirectCoupledDiffusionWave,
        ] {
            assert!(!si_route(true, engine), "{engine:?}");
        }
        // A plan with 1D reaches is not solved in SI on any engine.
        assert!(!si_route(false, Engine::DiffusionWave));
        assert!(!si_route(false, Engine::SweElm));
    }

    #[test]
    fn an_si_plan_admits_only_the_features_graded_in_si() {
        let mut features = vec![
            ok(SI_UNITS_KEY, "units system 'SI Units'"),
            ok("engine.2d_diffusion_wave", "diffusion wave"),
            ok("bc.normal_depths", "1"),
            ok("event.gridded_precipitation", "mm"),
            ok(route::UNQUALIFIED_RAIN, "rain in the qualified form"),
            ok("plan.2d_adaptive_time_step", "Courant stepping"),
            ok("geometry.structures", "one connection"),
            refuse("plan.breach", "breach", "P3"),
        ];
        let listed = features.len();
        deny_unqualified(&mut features, SI_OK, "SI Units");
        let added = &features[listed..];
        assert_eq!(added.len(), 2, "{added:?}");
        assert!(added.iter().all(|f| f.key == "route.unqualified_feature"));
        assert!(added[0].detail.starts_with("plan.2d_adaptive_time_step: "));
        assert!(added[1].detail.starts_with("geometry.structures: "));
        assert!(
            added
                .iter()
                .all(|f| f.detail.ends_with("(not qualified on the SI Units path)"))
        );
    }

    /// No US Customary key is on the SI list, and the SI key is on no other list: an SI plan
    /// cannot be admitted as a US Customary one or the reverse.
    #[test]
    fn the_si_list_names_the_si_key_and_no_other_units_key() {
        assert!(SI_OK.contains(&SI_UNITS_KEY));
        assert!(!SI_OK.contains(&"units.us_customary"));
        assert!(!SI_OK.contains(&"units.other"));
        assert!(!COMMON_OK.contains(&SI_UNITS_KEY));
    }

    const SWE: TwoDEquations = TwoDEquations::ShallowWater;
    const MKL26: Option<(u32, u32)> = Some((2026, 1));
    const MKL21: Option<(u32, u32)> = Some((2021, 3));

    #[test]
    fn ruleset_66_diffusion_wave_is_qualified_on_2d_only_plans() {
        let dw = TwoDEquations::DiffusionWave;
        let mut f = ruleset_66();
        let got = two_d_ruleset(
            Some(RuleSet::Hecras66),
            dw,
            MKL26,
            Options::default(),
            true,
            &mut f,
        );
        assert_eq!(got, Some(RULESET_66));
        assert!(!is_refused(&f[0]));
        assert!(f[0].detail.contains("qualified") && !f[0].detail.contains("unqualified"));
        let mut f = ruleset_66();
        assert_eq!(
            two_d_ruleset(
                Some(RuleSet::Hecras66),
                dw,
                MKL26,
                Options::default(),
                false,
                &mut f
            ),
            None
        );
        assert!(is_refused(&f[0]), "coupled 1D + 2D stays 7.0-only");
    }

    #[test]
    fn swe_qualification_follows_the_mkl_runtime() {
        // 6.6 SWE-ELM: qualified only on oneMKL 2021.3 (the HEC-RAS 6.6 build).
        let mut f = ruleset_66();
        let got = two_d_ruleset(
            Some(RuleSet::Hecras66),
            SWE,
            MKL21,
            Options::default(),
            true,
            &mut f,
        );
        assert_eq!(got, Some(RULESET_66));
        assert!(!is_refused(&f[0]) && f[0].detail.contains("oneMKL 2021.3"));
        let mut f = ruleset_66();
        assert_eq!(
            two_d_ruleset(
                Some(RuleSet::Hecras66),
                SWE,
                MKL26,
                Options::default(),
                true,
                &mut f
            ),
            None
        );
        assert!(is_refused(&f[0]) && f[0].detail.contains("loaded oneMKL 2026.1"));

        // 7.0 SWE-ELM in the HEC-RAS 6.6 build: refused unless the caller opts in.
        let seventy = || vec![ok(RULESET_70, "HEC-RAS 7.0.2 October 2026")];
        let mut f = seventy();
        two_d_ruleset(
            Some(RuleSet::Hecras70),
            SWE,
            MKL21,
            Options::default(),
            true,
            &mut f,
        );
        assert!(is_refused(&f[0]) && f[0].detail.contains("HEC-RAS 6.6 build"));
        let opt_in = Options {
            allow_unqualified_ruleset: true,
            ..Default::default()
        };
        let mut f = seventy();
        two_d_ruleset(Some(RuleSet::Hecras70), SWE, MKL21, opt_in, true, &mut f);
        assert!(!is_refused(&f[0]) && f[0].detail.contains("admitted unqualified"));
        // Diffusion wave is not runtime-sensitive.
        let mut f = seventy();
        two_d_ruleset(
            Some(RuleSet::Hecras70),
            TwoDEquations::DiffusionWave,
            MKL21,
            Options::default(),
            true,
            &mut f,
        );
        assert!(!is_refused(&f[0]));
    }

    fn ruleset_66() -> Vec<Feature> {
        vec![refuse(
            RULESET_66,
            "HEC-RAS 6.6 September 2024",
            "2D 6.6 qualification",
        )]
    }

    #[test]
    fn ruleset_66_is_refused_by_default_and_on_coupled_plans() {
        let mut f = ruleset_66();
        let got = two_d_ruleset(
            Some(RuleSet::Hecras66),
            SWE,
            MKL26,
            Options::default(),
            true,
            &mut f,
        );
        assert_eq!(got, None);
        assert!(is_refused(&f[0]));
        assert!(f[0].detail.contains("--allow-unqualified-ruleset"));

        let opt_in = Options {
            allow_unqualified_ruleset: true,
            ..Default::default()
        };
        let mut f = ruleset_66();
        assert_eq!(
            two_d_ruleset(Some(RuleSet::Hecras66), SWE, MKL26, opt_in, false, &mut f),
            None
        );
        assert!(is_refused(&f[0]), "coupled 1D + 2D stays 7.0-only");
    }

    #[test]
    fn ruleset_66_opt_in_admits_2d_only_and_is_recorded() {
        let opt_in = Options {
            allow_unqualified_ruleset: true,
            ..Default::default()
        };
        let mut f = ruleset_66();
        let got = two_d_ruleset(Some(RuleSet::Hecras66), SWE, MKL26, opt_in, true, &mut f);
        assert_eq!(got, Some(RULESET_66));
        assert!(!is_refused(&f[0]));
        assert!(f[0].detail.contains("admitted unqualified"));
        // The admitted key must survive the default-deny pass on the 2D path.
        let mut allowed = COMMON_OK.to_vec();
        allowed.extend(got);
        deny_unqualified(&mut f, &allowed, "test");
        assert_eq!(f.len(), 1);
    }

    #[test]
    fn ruleset_70_is_common_and_untouched() {
        assert!(COMMON_OK.contains(&"ruleset.hecras_7_0"));
        let mut f = vec![ok("ruleset.hecras_7_0", "HEC-RAS 7.0.2 October 2026")];
        let opt_in = Options {
            allow_unqualified_ruleset: true,
            ..Default::default()
        };
        assert_eq!(
            two_d_ruleset(Some(RuleSet::Hecras70), SWE, MKL26, opt_in, true, &mut f),
            None
        );
        assert!(!is_refused(&f[0]));
    }

    #[test]
    fn unqualified_feature_opt_in_is_per_key() {
        let none = Options::default();
        assert!(!none.admits_unqualified(route::UNQUALIFIED_RAIN));
        let rain = Options {
            allow_unqualified_rain: true,
            ..Default::default()
        };
        assert!(rain.admits_unqualified(route::UNQUALIFIED_RAIN));
        assert!(!rain.admits_unqualified(route::UNQUALIFIED_ADAPTIVE));
        assert!(!rain.admits_unqualified("geometry.2d_reference_output"));
        // Infiltration opt-ins only waive refusals tagged with their gates.
        let every = Options {
            allow_unqualified_rain: true,
            allow_unqualified_adaptive: true,
            allow_unqualified_breach: true,
            allow_unqualified_same_mesh: true,
            allow_unqualified_ruleset: true,
            allow_unqualified_dw_restart: true,
            ..Options::default()
        };
        for key in [route::INFILTRATION, route::PERCENT_IMPERVIOUS] {
            assert!(!every.admits_unqualified(key), "{key}");
            assert!(!UNQUALIFIED_FEATURE_KEYS.contains(&key), "{key}");
        }
        // Green-Ampt and deficit-and-constant are opt-in gates: their keys are accepted but waive
        // only refusals tagged with the gate, never by key.
        for key in [
            route::INFILTRATION_GREEN_AMPT,
            route::INFILTRATION_DEFICIT_CONSTANT,
        ] {
            assert!(!every.admits_unqualified(key), "{key}");
            assert!(UNQUALIFIED_FEATURE_KEYS.contains(&key), "{key}");
        }
        assert!(!rain.admits_unqualified(same_mesh::UNQUALIFIED_KEY));
        assert!(!rain.admits_unqualified(route::UNQUALIFIED_BREACH));
        let breach = Options {
            allow_unqualified_breach: true,
            ..Default::default()
        };
        assert!(breach.admits_unqualified(route::UNQUALIFIED_BREACH));
        assert!(!breach.admits_unqualified(same_mesh::UNQUALIFIED_KEY));
        let same = Options {
            allow_unqualified_same_mesh: true,
            ..Default::default()
        };
        assert!(same.admits_unqualified(same_mesh::UNQUALIFIED_KEY));
        // The opt-in covers only the experimental same-mesh form.
        assert!(!same.admits_unqualified(same_mesh::REFUSAL_KEY));
        // The 2D restart opt-in admits only its own key, and no other opt-in admits it.
        let restart = Options {
            allow_unqualified_dw_restart: true,
            ..Default::default()
        };
        assert!(restart.admits_unqualified(route::UNQUALIFIED_DW_RESTART));
        assert!(!restart.admits_unqualified(route::UNQUALIFIED_RAIN));
        assert!(!restart.admits_unqualified(route::UNQUALIFIED_BREACH));
        assert!(!none.admits_unqualified(route::UNQUALIFIED_DW_RESTART));
        assert!(!rain.admits_unqualified(route::UNQUALIFIED_DW_RESTART));
        assert_eq!(
            UNQUALIFIED_FEATURE_KEYS,
            [
                "event.2d_rainfall",
                "plan.2d_adaptive_time_step",
                "plan.breach",
                "geometry.same_mesh_experimental",
                "geometry.coupled_bridges",
                "geometry.direct_1d_2d_interface",
                "plan.2d_equation_set",
                "geometry.2d_infiltration.courant",
                "geometry.2d_percent_impervious.courant",
                "event.2d_rainfall.straddling_step",
                "geometry.2d_infiltration_deficit_constant",
                "plan.2d_with_fv1d",
                "geometry.calibration_region_output.2d_diffusion_wave",
                "geometry.2d_infiltration.swe_elm",
                "geometry.calibration_region_output.2d_swe_elm",
                "bc.2d_normal_depth.swe_elm",
                "solver.nepin_face",
                "geometry.2d_multiple_areas",
                "geometry.2d_infiltration_green_ampt",
                "ic.prior_ws",
                "geometry.coupled_2d_multiple_areas",
                "structure.lateral_culvert_to_2d",
                "structure.lateral_gate_to_2d",
                "geometry.2d_bridges",
                "bc.2d_internal_line",
                "geometry.pool_network",
                "geometry.lateral_gate_and_culvert",
                "geometry.reach_pump",
                "structure.inline_gate_centerline",
                "native_iteration_cap",
                "dw.native_partial_structure_seeds",
                "geometry.modified_puls_experimental",
                "structure.bridge_curve_memory",
                "structure.inline_ic_native",
                "structure.inline_gate_regimes",
                "geometry.2d_ic_points",
                "plan.2d_adaptive_time_step.short_step",
                "bc.2d_precipitation_hydrograph",
                "ic.2d_startup_mode",
                "restart.write_time_name",
                "plan.weir_submergence_decay_exponent",
                "geometry.same_mesh_crest_above_last_knot",
                "solver.gpu_dw_vram",
                "solver.gpu_swe",
                "solver.amg_swe_elm",
                "solver.faer_fv_stage",
                "solver.fenchel_gate",
                "solver.strict_volume",
                "solver.dw_local_substep",
                "run.slab_checkpoint",
                "plan.2d_advanced_convergence",
                "event.wind",
                "physics.ras2025_explicit.infiltration",
                "physics.swe_hll_tsg",
                "physics.swe_sx",
                "physics.ras2025_explicit",
                "physics.ras2025_explicit.first_step_dry_rain",
            ]
        );
        // The wind opt-in acts at the route precheck, through `Admissions::wind`; it waives no
        // refusal by key, so the out-of-form wind refusals (`event.meteorology`) stay.
        let wind = Options {
            admissions: Admissions {
                wind: true,
                ..Admissions::default()
            },
            ..Default::default()
        };
        assert!(!wind.admits_unqualified(fast_unsteady_2d::wind::WIND_KEY));
        assert!(!wind.admits_unqualified("event.meteorology"));
        assert!(super::MARKED_UNQUALIFIED_FEATURE_KEYS.contains(&fast_unsteady_2d::wind::WIND_KEY));
        // The advanced convergence opt-in admits only its own key.
        let advanced = Options {
            admissions: Admissions {
                advanced_convergence: true,
                ..Admissions::default()
            },
            ..Default::default()
        };
        assert!(advanced.admits_unqualified(route::ADVANCED_CONVERGENCE));
        assert!(!advanced.admits_unqualified(route::UNQUALIFIED_RAIN));
        assert!(!none.admits_unqualified(route::ADVANCED_CONVERGENCE));
    }

    /// The above-last-knot read is off by default and waives no route-precheck refusal, that of
    /// the same-mesh form included.
    #[test]
    fn the_crest_extension_opt_in_is_off_by_default_and_waives_no_refusal() {
        let key = same_mesh::CREST_ABOVE_LAST_KNOT_KEY;
        assert!(!Options::default().allow_unqualified_crest_extension);
        assert!(!Options::default().default_crest_extension);
        assert!(!Admissions::default().same_mesh_above_last_knot);
        assert!(!Admissions::default().same_mesh_connections);
        assert!(UNQUALIFIED_FEATURE_KEYS.contains(&key));
        assert!(MARKED_UNQUALIFIED_FEATURE_KEYS.contains(&key));
        let opted = Options {
            allow_unqualified_crest_extension: true,
            ..Options::default()
        };
        assert!(!opted.admits_unqualified(key));
        assert!(!opted.admits_unqualified(same_mesh::UNQUALIFIED_KEY));
    }

    /// The weir decay exponent opt-in is off by default, is recorded when used and waives no
    /// route-precheck refusal.
    #[test]
    fn the_weir_decay_opt_in_is_off_by_default() {
        let key = route::UNQUALIFIED_WEIR_DECAY;
        assert_eq!(key, "plan.weir_submergence_decay_exponent");
        assert!(!Options::default().allow_unqualified_weir_decay);
        assert!(UNQUALIFIED_FEATURE_KEYS.contains(&key));
        assert!(MARKED_UNQUALIFIED_FEATURE_KEYS.contains(&key));
        let opted = Options {
            allow_unqualified_weir_decay: true,
            ..Options::default()
        };
        assert!(!opted.admits_unqualified(key));
        assert!(!opted.admits_unqualified(same_mesh::UNQUALIFIED_KEY));
    }

    /// The diffusion-wave rules are off by default, waive no refusal, are recorded when used and
    /// apply only to the routes that run the diffusion-wave solver.
    #[test]
    fn diffusion_wave_rules_are_recorded_opt_ins() {
        let none = Options::default();
        assert_eq!(none.dw, DwOptIns::default());
        assert!(!none.dw.iteration_cap && !none.dw.partial_structure_seeds);
        let keys = [
            route::UNQUALIFIED_ITERATION_CAP,
            route::UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS,
        ];
        let opted = Options {
            dw: DwOptIns {
                iteration_cap: true,
                partial_structure_seeds: true,
            },
            ..Options::default()
        };
        for key in keys {
            assert!(MARKED_UNQUALIFIED_FEATURE_KEYS.contains(&key), "{key}");
            assert!(!opted.admits_unqualified(key), "{key}");
        }
        for engine in [
            route::Engine::DiffusionWave,
            route::Engine::CoupledDiffusionWave,
            route::Engine::DirectCoupledDiffusionWave,
        ] {
            assert!(Route::TwoD(engine).steps_diffusion_wave(), "{engine:?}");
        }
        for other in [
            Route::Fd1d,
            Route::Fv1d { crossings: false },
            Route::TwoD(route::Engine::SweElm),
            Route::TwoD(route::Engine::SweLia),
            Route::TwoD(route::Engine::CoupledSweElm),
        ] {
            assert!(!other.steps_diffusion_wave(), "{other:?}");
        }
    }

    /// The iteration cap and a moving same-mesh gate are refused together, by a key that names
    /// both, also when the gated form needs no opt-in. The gate alone, or a plan without a gated
    /// connection, is not.
    #[test]
    fn the_iteration_cap_and_a_moving_gate_are_refused_together() {
        let both = Options {
            allow_unqualified_same_mesh: true,
            dw: DwOptIns {
                iteration_cap: true,
                partial_structure_seeds: false,
            },
            ..Options::default()
        };
        let conflict = cap_gate_conflict(both, true).expect("refused");
        assert!(is_refused(&conflict));
        assert_eq!(conflict.key, CAP_GATE_CONFLICT_KEY);
        for name in [route::UNQUALIFIED_ITERATION_CAP, same_mesh::UNQUALIFIED_KEY] {
            assert!(conflict.key.contains(name), "{name}");
        }
        assert!(cap_gate_conflict(both, false).is_none());
        let cap_only = Options {
            allow_unqualified_same_mesh: false,
            ..both
        };
        assert_eq!(
            cap_gate_conflict(cap_only, true).is_some(),
            same_mesh::default_admitted(true)
        );
        let gate_only = Options {
            dw: DwOptIns::default(),
            ..both
        };
        assert!(cap_gate_conflict(gate_only, true).is_none());
    }

    #[test]
    fn fv_stage_opt_in_applies_only_to_the_selected_available_faer_backend() {
        let check = |solver, stage, mkl, faer, allow| {
            fv_backend_feature(
                Options {
                    solver,
                    allow_faer_fv_stage: allow,
                    ..Default::default()
                },
                stage,
                mkl,
                faer,
                Route::Fv1d { crossings: false },
            )
        };
        use SolverChoice::{Default as Auto, Faer, Mkl};
        for allow in [false, true] {
            for (solver, mkl) in [(Auto, false), (Faer, true), (Faer, false)] {
                let f = check(solver, true, mkl, true, allow).unwrap();
                assert_eq!(f.key, FAER_FV_STAGE);
                assert_eq!(is_refused(&f), !allow);
                assert!(check(solver, false, mkl, true, allow).is_none());
            }
            for solver in [Auto, Mkl] {
                assert!(check(solver, true, true, true, allow).is_none());
            }
            for (solver, mkl) in [(Faer, true), (Mkl, false)] {
                let f = check(solver, true, mkl, !mkl, allow).unwrap();
                assert!(is_refused(&f));
                assert_eq!(f.key, "route.solve_rejected");
            }
        }
    }

    #[test]
    fn an_fd_model_refusal_is_reported_as_a_refused_feature() {
        let refusal = Refusal::unsupported(
            "geometry.inline_structure",
            "inline structure gate Gate #1 has unsupported method 0 with Broad Crested spillway",
            "P2",
        );
        let feature = model_refusal_feature(&refusal).expect("a refusal is a capability verdict");
        assert_eq!(feature.key, "geometry.inline_structure");
        assert_eq!(feature.detail, refusal.detail);
        assert!(is_refused(&feature));
        assert!(matches!(&feature.support, Support::Refused { planned } if planned == "P2"));
    }

    /// Malformed input is an error `solve` reports as invalid input (exit 2), not a refusal.
    #[test]
    fn invalid_fd_input_is_not_a_capability_verdict() {
        assert!(model_refusal_feature(&Refusal::invalid("bad ordinate")).is_none());
    }

    /// Cross section minor loss is reported next to the other typed refusals, so it must not stop
    /// the model being read (FD) or built (2D); every other refused key still does.
    #[test]
    fn only_the_minor_loss_refusal_is_advisory() {
        assert!(is_advisory(&refuse(
            XS_MINOR_LOSS_KEY,
            "28 of 335",
            "unowned"
        )));
        for key in [
            "geometry.inline_structure",
            "geometry.structures",
            "ic.2d_initial_conditions",
            "ic.restart_file",
        ] {
            assert!(!is_advisory(&refuse(key, "refused", "unowned")), "{key}");
        }
    }
}

/// The opt-in gates of the p06/p17 scaffold. They are separate from the legacy per-key flags:
/// a gate waives one tagged refusal and never reaches another engine.
#[cfg(test)]
mod gate_tests {
    use super::*;

    fn tagged(gate: Option<Gate>) -> route::Refusal {
        route::Refusal {
            key: "geometry.test_form",
            detail: "a form".into(),
            planned: "P4",
            gate,
        }
    }

    fn opted(gate: Gate) -> Options {
        Options {
            gates: GateSet::default().with(gate),
            ..Options::default()
        }
    }

    #[test]
    fn a_gate_waives_only_a_refusal_tagged_with_it() {
        for gate in Gate::ALL {
            let options = opted(gate);
            assert_eq!(
                options.admitting_gate(&tagged(Some(gate)), true),
                Some(gate)
            );
            assert_eq!(options.admitting_gate(&tagged(None), true), None);
            for other in Gate::ALL.into_iter().filter(|&other| other != gate) {
                assert_eq!(options.admitting_gate(&tagged(Some(other)), true), None);
            }
            // No opt-in at all waives nothing.
            assert_eq!(
                Options::default().admitting_gate(&tagged(Some(gate)), true),
                None
            );
        }
    }

    /// The infiltration gates belong to 2D-only plans; the bridge and direct-interface gates
    /// are the ones that reach plans with 1D reaches.
    #[test]
    fn a_coupled_plan_is_waived_only_by_a_coupled_gate() {
        for gate in Gate::ALL {
            assert_eq!(
                opted(gate).admitting_gate(&tagged(Some(gate)), false),
                gate.applies_to_coupled().then_some(gate),
                "{gate:?}"
            );
        }
    }

    /// The legacy per-key flags do not waive a gate, and a gate does not waive a legacy key.
    #[test]
    fn gates_and_legacy_flags_are_separate() {
        let every_flag = Options {
            allow_unqualified_rain: true,
            allow_unqualified_adaptive: true,
            allow_unqualified_breach: true,
            allow_unqualified_same_mesh: true,
            ..Options::default()
        };
        for gate in Gate::ALL {
            assert!(!every_flag.admits_unqualified(gate.name()), "{gate:?}");
            assert_eq!(every_flag.admitting_gate(&tagged(Some(gate)), true), None);
            let options = opted(gate);
            for key in [
                route::UNQUALIFIED_RAIN,
                route::UNQUALIFIED_ADAPTIVE,
                route::UNQUALIFIED_BREACH,
                same_mesh::UNQUALIFIED_KEY,
            ] {
                assert!(!options.admits_unqualified(key), "{gate:?} {key}");
            }
        }
    }

    /// Every gate is accepted by `--allow-unqualified-feature`, reported in the capability
    /// report and recorded in the run receipt, under its own name.
    #[test]
    fn every_gate_is_an_opt_in_and_a_marked_feature() {
        for gate in Gate::ALL {
            assert!(UNQUALIFIED_FEATURE_KEYS.contains(&gate.name()), "{gate:?}");
            assert!(
                MARKED_UNQUALIFIED_FEATURE_KEYS.contains(&gate.name()),
                "{gate:?}"
            );
        }
        for key in MARKED_UNQUALIFIED_FEATURE_KEYS {
            assert!(UNQUALIFIED_FEATURE_KEYS.contains(key), "{key}");
        }
        let mut keys = UNQUALIFIED_FEATURE_KEYS.to_vec();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), UNQUALIFIED_FEATURE_KEYS.len());
    }

    #[test]
    fn a_solver_choice_names_its_backend() {
        assert_eq!(SolverChoice::Default.backend(), None);
        assert_eq!(SolverChoice::Mkl.backend(), Some(route::Backend::Mkl));
        assert_eq!(SolverChoice::Faer.backend(), Some(route::Backend::Faer));
        assert_eq!(SolverChoice::Amg.backend(), Some(route::Backend::Amg));
        assert_eq!(SolverChoice::GpuAmg.backend(), Some(route::Backend::GpuAmg));
    }

    /// All AMG solvers are refused on every 1D route with one key, and a 2D route is not the 1D
    /// function's business. `capabilities` and `solve` share this through `assess`.
    #[test]
    fn amg_solvers_are_refused_on_every_1d_route() {
        for choice in [
            SolverChoice::Amg,
            SolverChoice::GpuAmg,
            SolverChoice::GpuAmgVram,
        ] {
            for planned in [
                Route::Fd1d,
                Route::Fv1d { crossings: false },
                Route::Fv1d { crossings: true },
            ] {
                let feature = one_d_solver_feature(choice, &planned)
                    .unwrap_or_else(|| panic!("{choice:?} must be refused on {}", planned.name()));
                assert_eq!(feature.key, route::admission::AMG_ROUTE_UNQUALIFIED);
                assert!(is_refused(&feature), "{choice:?} {}", planned.name());
                assert!(
                    feature.detail.contains(planned.name()),
                    "{}",
                    feature.detail
                );
            }
            assert!(
                one_d_solver_feature(choice, &Route::TwoD(route::Engine::DiffusionWave)).is_none()
            );
        }
    }

    /// The default solvers are untouched on every 1D route.
    #[test]
    fn the_default_solvers_are_not_refused_on_1d_routes() {
        for choice in [SolverChoice::Default, SolverChoice::Mkl, SolverChoice::Faer] {
            for planned in [Route::Fd1d, Route::Fv1d { crossings: false }] {
                assert!(one_d_solver_feature(choice, &planned).is_none());
            }
            assert!(two_d_backend_unavailable(choice).is_none());
        }
    }

    /// `gpu-amg` in a build without the `gpu-amg` feature is the typed backend refusal, never a
    /// silent CPU run; `amg` is always available.
    #[test]
    fn gpu_amg_without_its_feature_is_refused_as_unavailable() {
        assert!(two_d_backend_unavailable(SolverChoice::Amg).is_none());
        let gpu = two_d_backend_unavailable(SolverChoice::GpuAmg);
        assert_eq!(gpu.is_none(), cfg!(feature = "gpu-amg"));
        if let Some(feature) = gpu {
            assert_eq!(feature.key, "route.backend_unavailable");
            assert!(is_refused(&feature));
            assert!(feature.detail.contains("gpu-amg"), "{}", feature.detail);
        }
    }
}

/// The dispatcher's half of the storage-area refusals, on constructed features (no plan data). A
/// pool, and the lateral inflow that enters it, reach the report as supported only through the
/// built route's accounting flags; no static list may carry either key.
#[cfg(test)]
mod storage_refusal_tests {
    use super::*;

    const POOL_KEYS: [&str; 2] = ["geometry.storage_areas", "bc.lateral_inflow"];

    #[test]
    fn no_static_list_carries_a_pool_key() {
        let lists: [(&str, &[&str]); 5] = [
            ("COMMON_OK", COMMON_OK),
            ("TWO_D_ONLY_OK", TWO_D_ONLY_OK),
            ("COUPLED_OK", COUPLED_OK),
            ("TWO_D_ONLY_CONVERTS", TWO_D_ONLY_CONVERTS),
            ("COUPLED_CONVERTS", COUPLED_CONVERTS),
        ];
        for (name, list) in lists {
            for key in POOL_KEYS {
                assert!(!list.contains(&key), "{key} is listed in {name}");
            }
        }
    }

    #[test]
    fn a_supported_pool_key_is_refused_unless_the_route_lists_it() {
        for list in [TWO_D_ONLY_OK, COUPLED_OK] {
            let mut allowed: Vec<&str> = COMMON_OK.to_vec();
            allowed.extend(list);
            let mut features = vec![
                ok("geometry.storage_areas", "1 level pool(s)"),
                ok("bc.lateral_inflow", "1 lateral inflow(s)"),
            ];
            deny_unqualified(&mut features, &allowed, "test");
            let added: Vec<_> = features[2..].iter().map(|f| (&f.key, &f.detail)).collect();
            assert_eq!(added.len(), 2);
            for ((key, detail), pool_key) in added.into_iter().zip(POOL_KEYS) {
                assert_eq!(key, "route.unqualified_feature");
                assert!(detail.starts_with(&format!("{pool_key}: ")), "{detail}");
            }
            // The route's accounting flags add the two keys (`two_d`), and then nothing is added.
            allowed.extend(POOL_KEYS);
            let mut features = vec![
                ok("geometry.storage_areas", "1 level pool(s)"),
                ok("bc.lateral_inflow", "1 lateral inflow(s)"),
            ];
            deny_unqualified(&mut features, &allowed, "test");
            assert_eq!(features.len(), 2);
        }
    }
}

#[cfg(test)]
mod courant_opt_in_tests {
    use super::{
        Gate, GateSet, MARKED_UNQUALIFIED_FEATURE_KEYS, Options, UNQUALIFIED_FEATURE_KEYS,
    };
    use fast_unsteady_2d::route;

    /// The Courant ladder's top rung is normal behaviour: HEC-RAS 7.0.2 takes it (Chippewa CH-lt
    /// r2), so no `--allow-unqualified-feature` key carries it and a run that takes it is not
    /// marked unqualified.
    #[test]
    fn the_ladder_top_has_no_opt_in() {
        let ladder_top = "plan.2d_adaptive_time_step.ladder_top";
        assert!(!UNQUALIFIED_FEATURE_KEYS.contains(&ladder_top));
        assert!(!MARKED_UNQUALIFIED_FEATURE_KEYS.contains(&ladder_top));
        let adaptive = Options {
            allow_unqualified_adaptive: true,
            ..Options::default()
        };
        assert!(adaptive.admits_unqualified(route::UNQUALIFIED_ADAPTIVE));
        assert!(!adaptive.admits_unqualified(ladder_top));
    }

    /// `solve` reads its run-time stop back from the engine's error by the key prefix alone.
    #[test]
    fn a_run_time_stop_is_read_from_the_solve_error_by_its_key() {
        let detail = "at simulation hour 1.0000 the Courant ladder would take a 0.2000 s step";
        let error = format!("{}: {detail}", route::UNQUALIFIED_SHORT_STEP);
        assert_eq!(
            route::run_time_stop(&error),
            Some((route::UNQUALIFIED_SHORT_STEP, detail))
        );
        assert_eq!(
            route::run_time_stop(&format!("{}: x", route::UNQUALIFIED_ADAPTIVE)),
            None
        );
        assert_eq!(
            route::run_time_stop("plan.2d_adaptive_time_step.ladder_top: x"),
            None
        );
        assert_eq!(
            route::run_time_stop("2D backend mkl is unavailable in this build"),
            None
        );
    }

    /// Running a step of 0.288 s or less has its own opt-in. Keys match exactly, so the legacy
    /// `plan.2d_adaptive_time_step` opt-in does not waive it, and its use is marked.
    #[test]
    fn a_short_step_needs_its_own_opt_in() {
        let detail = "at simulation hour 0.0100 the Courant ladder would take a 0.2500 s step";
        let error = format!("{}: {detail}", route::UNQUALIFIED_SHORT_STEP);
        assert_eq!(
            route::run_time_stop(&error),
            Some((route::UNQUALIFIED_SHORT_STEP, detail))
        );
        assert_eq!(
            route::UNQUALIFIED_SHORT_STEP,
            "plan.2d_adaptive_time_step.short_step"
        );
        assert!(UNQUALIFIED_FEATURE_KEYS.contains(&route::UNQUALIFIED_SHORT_STEP));
        assert!(MARKED_UNQUALIFIED_FEATURE_KEYS.contains(&route::UNQUALIFIED_SHORT_STEP));
        assert!(route::UNQUALIFIED_SHORT_STEP.starts_with(route::UNQUALIFIED_ADAPTIVE));
        let other_opt_ins = Options {
            allow_unqualified_adaptive: true,
            allow_unqualified_rain: true,
            allow_unqualified_breach: true,
            allow_unqualified_same_mesh: true,
            ..Options::default()
        };
        assert!(!other_opt_ins.admits_unqualified(route::UNQUALIFIED_SHORT_STEP));
        let short = Options {
            allow_unqualified_short_step: true,
            ..Options::default()
        };
        assert!(short.admits_unqualified(route::UNQUALIFIED_SHORT_STEP));
        assert!(!short.admits_unqualified(route::UNQUALIFIED_ADAPTIVE));
    }

    /// HEC-RAS 7.0.2 computes nothing for a plan with these Courant bounds, so no opt-in admits
    /// it: every legacy opt-in and every gate on still leaves the refusal in place.
    #[test]
    fn no_opt_in_waives_the_courant_bounds_refusal() {
        let gates = Gate::ALL
            .into_iter()
            .fold(GateSet::default(), |set, gate| set.with(gate));
        let options = Options {
            allow_unqualified_ruleset: true,
            allow_unqualified_rain: true,
            allow_unqualified_adaptive: true,
            allow_unqualified_breach: true,
            allow_unqualified_same_mesh: true,
            gates,
            ..Options::default()
        };
        assert!(!options.admits_unqualified(route::COURANT_BOUNDS));
        let refusal = route::Refusal {
            key: route::COURANT_BOUNDS,
            detail: String::new(),
            planned: "out of scope",
            gate: None,
        };
        for two_d_only in [true, false] {
            assert_eq!(options.admitting_gate(&refusal, two_d_only), None);
        }
        assert!(!UNQUALIFIED_FEATURE_KEYS.contains(&route::COURANT_BOUNDS));
    }
}
