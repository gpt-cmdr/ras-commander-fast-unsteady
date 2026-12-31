//! Admission scaffolding for the p06/p17 release slots.
//!
//! A slot turns its part on in its own pull request and only after its native comparison passes.
//! In the switch matrix only the gated same-mesh cells are on (stock BaldEagle p06 and its
//! components). [`solver_refusal`] limits CPU AMG and resident GPU routes.
//! Hybrid GPU AMG works on the assembled pressure systems of all 2D engines.
//!
//! - [`Gate`] and [`GateSet`]: an opt-in that waives one tagged refusal, never a whole key, and
//!   that also works on coupled (1D + 2D) plans.
//! - [`structures`]: the switch matrix, one constant per (structure form, feature combination)
//!   cell. [`structures_gap`] and [`areas_gap`] replace the single "with structures" and "with more
//!   than one 2D flow area" conditions of the rain and Courant scope with a lookup in it.
//! - [`RouteCounts`]: what a built route represents, by structure kind.
//! - [`solver_refusal`]: the one place a solver backend is refused for an engine.

use super::{Backend, Engine, ExecutionTarget, Refusal, STRUCTURES, refusal, rows};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_results::time::{StepInterval, parse_datetime};

/// An opt-in that waives one refusal tagged with it (see [`Refusal::gate`]).
///
/// A gate is live from the pull request that tags a refusal with it and wires the form. Until
/// then it is accepted by `--allow-unqualified-feature` and changes nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    /// Bridges in the 1D + 2D coupled route (slot BM).
    CoupledBridges,
    /// The direct 1D/2D reach-end interface route (slot DS).
    DirectInterface,
    /// A 2D equation set outside its qualified form: a finite-difference reach connected to a
    /// SWE-ELM mesh by lateral structures, or a SWE-LIA form that is not at L2
    /// ([`super::lia`]).
    CoupledSweElm,
    /// A curve-number infiltration layer under Courant stepping.
    InfiltrationCourant,
    /// A percent-impervious layer under Courant stepping.
    ImperviousCourant,
    /// A step across a rain record time where the rate changes, with structures: split it by
    /// time instead of refusing it ([`straddling_step`]).
    RainStraddlingStep,
    /// Deficit-and-constant infiltration on the fixed-step 2D diffusion-wave route.
    DeficitConstant,
    /// Fixed-step FV 1D and diffusion-wave 2D lateral exchange.
    CoupledFv1d,
    /// Former opt-in for 2D-only diffusion-wave calibration-region output, now the default.
    /// The key is still accepted and changes nothing.
    CalibrationRegions2d,
    /// Fixed-step SWE-ELM with an SCS curve-number loss layer.
    SweCurveNumber,
    /// Calibration-region output on standalone SWE-ELM meshes.
    SweRegions,
    /// Use the existing SWE normal-depth boundary on a structure-free area.
    SweNormalDepth,
    /// Local nonlinear face solves for oscillating cells in CPU SWE-ELM.
    NepinFace,
    /// Three or more diffusion-wave 2D flow areas joined only by qualified SA/2D connections.
    /// Two such areas are admitted by default; no HEC-RAS result with three or more has been
    /// compared.
    MultipleAreas,
    /// Green-Ampt infiltration on the fixed-step one-area 2D-only route (diffusion wave or
    /// SWE-ELM).
    GreenAmpt,
    /// A `Prior WS` startup on one standalone diffusion-wave or SWE-ELM area.
    PriorWaterSurface,
    /// One finite-difference reach whose lateral weirs reach two or more diffusion-wave areas,
    /// with or without storage-area pools beside them.
    CoupledMultipleAreas,
    /// A circular culvert group through a finite-difference lateral structure into a
    /// diffusion-wave area.
    LateralCulvert2d,
    /// A prescribed sluice-gate group through a finite-difference lateral structure into a
    /// diffusion-wave area.
    LateralGate2d,
    /// Mode-32 SA/2D bridges inside one 2D flow area (rating-curve drag on the bridge faces),
    /// on a fixed-step 2D-only diffusion-wave or SWE-ELM area ([`crate::bridge`]).
    Bridges2d,
    /// Flow hydrographs on internal boundary-condition lines of a standalone diffusion-wave
    /// area, as cell volume sources ([`crate::boundary::InternalLine`]).
    InternalLine2d,
}

impl Gate {
    /// Every gate, in declaration order.
    pub const ALL: [Gate; 21] = [
        Self::CoupledBridges,
        Self::DirectInterface,
        Self::CoupledSweElm,
        Self::InfiltrationCourant,
        Self::ImperviousCourant,
        Self::RainStraddlingStep,
        Self::DeficitConstant,
        Self::CoupledFv1d,
        Self::CalibrationRegions2d,
        Self::SweCurveNumber,
        Self::SweRegions,
        Self::SweNormalDepth,
        Self::NepinFace,
        Self::MultipleAreas,
        Self::GreenAmpt,
        Self::PriorWaterSurface,
        Self::CoupledMultipleAreas,
        Self::LateralCulvert2d,
        Self::LateralGate2d,
        Self::Bridges2d,
        Self::InternalLine2d,
    ];

    /// The key `--allow-unqualified-feature` accepts and the capability report names.
    pub const fn name(self) -> &'static str {
        match self {
            Self::CoupledBridges => "geometry.coupled_bridges",
            Self::DirectInterface => crate::model::direct::KEY,
            Self::CoupledSweElm => "plan.2d_equation_set",
            Self::InfiltrationCourant => "geometry.2d_infiltration.courant",
            Self::ImperviousCourant => "geometry.2d_percent_impervious.courant",
            Self::RainStraddlingStep => crate::precipitation::STRADDLING_STEP,
            Self::DeficitConstant => super::INFILTRATION_DEFICIT_CONSTANT,
            Self::CoupledFv1d => "plan.2d_with_fv1d",
            Self::CalibrationRegions2d => "geometry.calibration_region_output.2d_diffusion_wave",
            Self::SweCurveNumber => "geometry.2d_infiltration.swe_elm",
            Self::SweRegions => "geometry.calibration_region_output.2d_swe_elm",
            Self::NepinFace => "solver.nepin_face",
            Self::SweNormalDepth => "bc.2d_normal_depth.swe_elm",
            Self::MultipleAreas => "geometry.2d_multiple_areas",
            Self::GreenAmpt => super::INFILTRATION_GREEN_AMPT,
            Self::PriorWaterSurface => super::PRIOR_WS_KEY,
            Self::CoupledMultipleAreas => super::COUPLED_MULTI_AREA,
            Self::LateralCulvert2d => super::LATERAL_CULVERT_2D,
            Self::LateralGate2d => super::LATERAL_GATE_2D,
            Self::Bridges2d => crate::bridge::KEY,
            Self::InternalLine2d => crate::boundary::INTERNAL_LINE_KEY,
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|gate| gate.name() == name)
    }

    /// Whether the gate may waive a refusal on a plan with 1D reaches. The infiltration and
    /// rain gates belong to 2D-only plans.
    pub const fn applies_to_coupled(self) -> bool {
        matches!(
            self,
            Self::CoupledBridges
                | Self::DirectInterface
                | Self::CoupledSweElm
                | Self::CoupledFv1d
                | Self::CoupledMultipleAreas
                | Self::LateralCulvert2d
                | Self::LateralGate2d
        )
    }

    const fn bit(self) -> u32 {
        1 << (self as u32)
    }
}

/// The gates a caller opted in to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GateSet(u32);

impl GateSet {
    #[must_use]
    pub const fn with(self, gate: Gate) -> Self {
        Self(self.0 | gate.bit())
    }

    pub const fn contains(self, gate: Gate) -> bool {
        self.0 & gate.bit() != 0
    }
}

/// What [`super::build_with`] needs besides the bundle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildOptions {
    /// Build the experimental breach route of the SA/2D connections.
    pub allow_breach: bool,
    /// Admit experimental gridded rainfall on the SWE-ELM route.
    pub allow_swe_rain: bool,
    /// The gates the caller opted in to.
    pub gates: GateSet,
    /// Apply IC point levels (`geometry.2d_ic_points`; 2D-only diffusion wave).
    pub ic_point_levels: bool,
    /// Apply an area-wide precipitation hydrograph when the caller opts in.
    pub precipitation_hydrograph: bool,
    /// The experimental same-mesh connection form is opted in (2D-only diffusion wave): an area
    /// precipitation record may then run beside structures that are all same-mesh connections.
    pub same_mesh_connections: bool,
    /// Read stepped same-mesh crest faces above their last table knot.
    pub same_mesh_above_last_knot: bool,
    /// Solve "2D Advanced Convergence" with the standard water-surface test only.
    pub advanced_convergence: bool,
}

/// The kind of one `Geometry/Structures` row, as far as the rain and Courant scope needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructureForm {
    /// A same-mesh SA/2D connection with a weir profile and neither gates nor culverts.
    SameMeshWeirOnly,
    /// A same-mesh SA/2D connection with at least one gate group and no culverts.
    SameMeshGated,
    /// An SA/2D connection between two different 2D flow areas.
    MeshLink,
    /// An SA/2D connection between a 2D flow area and a storage area.
    PoolConnection,
    /// Every other structure (lateral, bridge, inline, culvert-bearing connection, an unreadable
    /// row). It has no switch and stays refused.
    Other,
}

impl StructureForm {
    /// Every form, in declaration order.
    pub const ALL: [StructureForm; 5] = [
        Self::SameMeshWeirOnly,
        Self::SameMeshGated,
        Self::MeshLink,
        Self::PoolConnection,
        Self::Other,
    ];
}

/// The plan's rain, Courant and infiltration-layer features, as one of the combinations the
/// switch matrix distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureCombo {
    Rain,
    Courant,
    RainCourant,
    RainCurveNumber,
    RainCourantCurveNumber,
}

impl FeatureCombo {
    /// The combination for `(rain, courant, infiltration layer)`, or `None` when the plan has
    /// neither rain nor Courant stepping (Courant alone is the same combination with or without
    /// a layer, as in `RainCourantScope::gap`).
    pub fn of((rain, courant, infiltration): (bool, bool, bool)) -> Option<Self> {
        match (rain, courant, infiltration) {
            (false, false, _) => None,
            (false, true, _) => Some(Self::Courant),
            (true, false, false) => Some(Self::Rain),
            (true, true, false) => Some(Self::RainCourant),
            (true, false, true) => Some(Self::RainCurveNumber),
            (true, true, true) => Some(Self::RainCourantCurveNumber),
        }
    }
}

/// The switch matrix. A structure form that has a rain or Courant feature is admitted by default
/// only when its cell is `true`, and a cell is flipped only by the slot that owns it, in the last
/// commit of a pull request that cites the passing native comparison.
///
/// A combined cell may be `true` only when each component cell is (tested). Combined cells belong
/// to the integration owner, who flips them with the whole-plan comparison.
pub mod structures {
    /// Same-mesh weir-only connection with gridded rain (eight derived Chippewa_2D plans and a
    /// 138,005-cell rain model, docs/same-mesh-connections.md, "Rain").
    pub const SAME_MESH_WEIR_RAIN: bool = true;
    /// Same-mesh weir-only connection with Courant stepping: overflow by the weir equation and
    /// through the mesh (derived Chippewa_2D p02 and BaldEagle p05,
    /// docs/same-mesh-connections.md, "Courant steps without gates").
    pub const SAME_MESH_WEIR_COURANT: bool = true;
    /// Same-mesh weir-only connection with gridded rain and Courant stepping: not compared.
    pub const SAME_MESH_WEIR_RAIN_COURANT: bool = false;
    // The five gated cells are on. Each has its own derived BaldEagle plan, L2 against its
    // one-core HEC-RAS 7.0.2 native (docs/same-mesh-connections.md, "Parity").
    /// Same-mesh gated connection with gridded rain (p06 without its loss layers, 20 s step).
    pub const SAME_MESH_GATED_RAIN: bool = true;
    /// Same-mesh gated connection with Courant stepping (p06 without rain or loss layers).
    pub const SAME_MESH_GATED_COURANT: bool = true;
    /// Same-mesh gated connection with rain and Courant stepping (p06 without its loss layers).
    pub const SAME_MESH_GATED_RAIN_COURANT: bool = true;
    /// Same-mesh gated connection with rain and a curve-number layer (p06 on a 20 s step).
    pub const SAME_MESH_GATED_RAIN_CURVE_NUMBER: bool = true;
    /// Same-mesh gated connection with rain, Courant stepping and a curve-number layer: stock
    /// BaldEagle p06.
    pub const SAME_MESH_GATED_RAIN_COURANT_CURVE_NUMBER: bool = true;
    /// SA/2D connection between two 2D flow areas with Courant stepping.
    pub const MESH_LINK_COURANT: bool = false;
}

/// The switch for one (form, combination) cell. A cell that is not in [`structures`] is `false`.
pub fn cell(form: StructureForm, combo: FeatureCombo) -> bool {
    use FeatureCombo as C;
    use StructureForm as F;
    match (form, combo) {
        (F::SameMeshWeirOnly, C::Rain) => structures::SAME_MESH_WEIR_RAIN,
        (F::SameMeshWeirOnly, C::Courant) => structures::SAME_MESH_WEIR_COURANT,
        (F::SameMeshWeirOnly, C::RainCourant) => structures::SAME_MESH_WEIR_RAIN_COURANT,
        (F::SameMeshGated, C::Rain) => structures::SAME_MESH_GATED_RAIN,
        (F::SameMeshGated, C::Courant) => structures::SAME_MESH_GATED_COURANT,
        (F::SameMeshGated, C::RainCourant) => structures::SAME_MESH_GATED_RAIN_COURANT,
        (F::SameMeshGated, C::RainCurveNumber) => structures::SAME_MESH_GATED_RAIN_CURVE_NUMBER,
        (F::SameMeshGated, C::RainCourantCurveNumber) => {
            structures::SAME_MESH_GATED_RAIN_COURANT_CURVE_NUMBER
        }
        (F::MeshLink, C::Courant) => structures::MESH_LINK_COURANT,
        _ => false,
    }
}

/// The reason text of [`structures_gap`]; the same text as before the matrix existed.
pub const WITH_STRUCTURES: &str = "with structures";
/// The reason text of [`areas_gap`]; the same text as before the matrix existed.
pub const MORE_THAN_ONE_AREA: &str = "with more than one 2D flow area";

/// The kind of one structure row, from its `Type`, `US Type`, `US SA/2D`, `DS Type` and `DS SA/2D`
/// fields and its gate-group and culvert-group counts (`None` when the bundle has no such column).
pub fn classify_row(
    row: &[String],
    gate_groups: Option<f64>,
    culvert_groups: Option<f64>,
) -> StructureForm {
    let [kind, us_type, us_name, ds_type, ds_name] = row else {
        return StructureForm::Other;
    };
    if kind != "Connection" {
        return StructureForm::Other;
    }
    match (us_type.as_str(), ds_type.as_str()) {
        ("2D", "2D") if us_name == ds_name => match (gate_groups, culvert_groups) {
            (Some(gates), Some(culverts)) if culverts == 0.0 && gates == 0.0 => {
                StructureForm::SameMeshWeirOnly
            }
            (Some(gates), Some(culverts)) if culverts == 0.0 && gates > 0.0 => {
                StructureForm::SameMeshGated
            }
            _ => StructureForm::Other,
        },
        ("2D", "2D") => StructureForm::MeshLink,
        ("2D", "SA") | ("SA", "2D") => StructureForm::PoolConnection,
        _ => StructureForm::Other,
    }
}

/// The form of every `Geometry/Structures` row, in table order.
pub fn structure_forms(bundle: &Bundle) -> Result<Vec<StructureForm>, String> {
    if rows(bundle, STRUCTURES)? == 0 {
        return Ok(Vec::new());
    }
    let fields = bundle.h5.compound_strings(
        STRUCTURES,
        &["Type", "US Type", "US SA/2D", "DS Type", "DS SA/2D"],
    )?;
    let column = |name: &str| bundle.h5.compound_number(STRUCTURES, name).ok();
    let (gates, culverts) = (column("Gate Groups"), column("Culvert Groups"));
    let at = |values: &Option<Vec<f64>>, i: usize| values.as_ref().and_then(|v| v.get(i).copied());
    Ok(fields
        .iter()
        .enumerate()
        .map(|(i, row)| classify_row(row, at(&gates, i), at(&culverts, i)))
        .collect())
}

/// Why the plan's structures keep rain or Courant stepping refused, or `None` when the plan has
/// no structures or every structure's cell for the plan's feature combination is `true`.
///
/// While every cell is `false` this is `Some(WITH_STRUCTURES)` for any plan with a structure row
/// and no bundle field beyond the row count is read.
pub fn structures_gap(
    bundle: &Bundle,
    features: (bool, bool, bool),
) -> Result<Option<&'static str>, String> {
    if rows(bundle, STRUCTURES)? == 0 {
        return Ok(None);
    }
    let Some(combo) = FeatureCombo::of(features) else {
        return Ok(Some(WITH_STRUCTURES));
    };
    if !StructureForm::ALL.iter().any(|&form| cell(form, combo)) {
        return Ok(Some(WITH_STRUCTURES));
    }
    let forms = structure_forms(bundle)?;
    Ok((!forms.iter().all(|&form| cell(form, combo))).then_some(WITH_STRUCTURES))
}

/// Why the plan's 2D flow area count keeps rain or Courant stepping refused, or `None` for one
/// area, or for two or more areas when the mesh-link cell of the plan's combination is `true`.
pub fn areas_gap(areas: u64, features: (bool, bool, bool)) -> Option<&'static str> {
    if areas == 1 {
        return None;
    }
    if areas >= 2
        && let Some(combo) = FeatureCombo::of(features)
        && cell(StructureForm::MeshLink, combo)
    {
        return None;
    }
    Some(MORE_THAN_ONE_AREA)
}

/// What a built route represents, by structure kind. A route sets the counts it knows; a count a
/// route has no notion of stays zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RouteCounts {
    /// Lateral structures between the reach and the mesh.
    pub laterals: u64,
    /// Bridges in the 1D reach.
    pub bridges: u64,
    /// Same-mesh SA/2D connections.
    pub same_mesh: u64,
    /// SA/2D connections between two 2D flow areas.
    pub mesh_links: u64,
    /// Gated storage-area connections (the connected pool).
    pub pools: u64,
}

impl RouteCounts {
    /// The number of `Geometry/Structures` rows the counts account for.
    pub const fn structures(&self) -> u64 {
        self.laterals + self.bridges + self.same_mesh + self.mesh_links + self.pools
    }

    /// Whether the counts account for every structure row of the bundle.
    pub const fn balances(&self, structure_rows: u64) -> bool {
        self.structures() == structure_rows
    }
}

/// Refusal key for an AMG solver (`amg`, `gpu-amg`) on a route it is not qualified for.
pub const AMG_ROUTE_UNQUALIFIED: &str = "solver.amg_route_unqualified";

/// CPU AMG runs without a feature key on these diffusion-wave engines. CUDA hybrid solves only
/// the 2D SPD system. The river keeps its own solver and retry checkpoints.
/// SWE additionally requires the GPU SWE opt-in in dispatch and solve_with.
const AMG_ADMITTED_ENGINES: [Engine; 2] = [Engine::DiffusionWave, Engine::CoupledDiffusionWave];

/// The default verdict for callers that have not opted in to experimental CPU SWE-ELM.
pub fn solver_refusal(engine: Engine, backend: Backend) -> Option<Refusal> {
    solver_refusal_with_amg_swe(engine, backend, false)
}

/// The CPU SWE-ELM opt-in waives only this engine/backend pair.
pub fn solver_refusal_with_amg_swe(
    engine: Engine,
    backend: Backend,
    allow_amg_swe: bool,
) -> Option<Refusal> {
    if backend == Backend::Amg && engine == Engine::SweElm {
        return (!allow_amg_swe).then(|| refusal(
            AMG_ROUTE_UNQUALIFIED,
            format!(
                "--solver amg on {} had a 0.371 ft stage error in a prior comparison. For experimental runs use --allow-unqualified-feature {}",
                engine.name(), super::UNQUALIFIED_AMG_SWE
            ),
            "P4b",
        ));
    }
    if backend == Backend::GpuAmg
        && matches!(
            engine,
            Engine::SweElm
                | Engine::SweLia
                | Engine::CoupledSweElm
                | Engine::CoupledFv1dDiffusionWave
                | Engine::DirectCoupledDiffusionWave
        )
    {
        return None;
    }
    // The VRAM-resident drivers step one standalone area only; the coupled engines the other
    // AMG solvers admit are outside their form. On the host the method decides.
    let method = backend.method();
    let admitted = match backend.target() {
        ExecutionTarget::CudaResident => engine.standalone(),
        ExecutionTarget::Host => !method.is_amg() || AMG_ADMITTED_ENGINES.contains(&engine),
    };
    if engine == Engine::CoupledFv1dDiffusionWave && !method.is_amg() && !method.available() {
        return Some(refusal(
            "route.backend_unavailable",
            format!("{} is unavailable for {}", backend.name(), engine.name()),
            "build",
        ));
    }
    (!admitted).then(|| {
        refusal(
            AMG_ROUTE_UNQUALIFIED,
            if backend.is_resident() {
                format!("--solver {} cannot run {}. The resident driver has no reach exchange or coupling retries. Use gpu-amg, mkl or faer", backend.name(), engine.name())
            } else {
                format!("--solver {} is not qualified on {}. Use mkl or faer", backend.name(), engine.name())
            },
            "P4b",
        )
    })
}

/// Key of the [`straddling_step`] refusal.
pub const STRADDLING_STEP: &str = crate::precipitation::STRADDLING_STEP;

/// The refusal for a fixed computation step that straddles an interior time where the rain
/// rate changes, in the rain-with-structures cell: a plan with gridded rain and structure rows
/// whose rain and Courant scope `gap` is `None` or only [`WITH_STRUCTURES`].
///
/// HEC-RAS confirms the split at the leading and trailing edges. An interior rate change
/// still requires the caller to opt in by the same key
/// ([`Gate::RainStraddlingStep`]). Under Courant stepping the steps are known only at run time,
/// where `GriddedRain::step_rates` stops the run (exit 3, nothing written) unless the caller
/// opted in. Plans without structures keep their behaviour.
pub fn straddling_step(
    bundle: &Bundle,
    rain: bool,
    courant: bool,
    gap: Option<&str>,
) -> Result<Option<Refusal>, String> {
    if !rain
        || courant
        || gap.is_some_and(|gap| gap != WITH_STRUCTURES)
        || rows(bundle, STRUCTURES)? == 0
    {
        return Ok(None);
    }
    let plan = &bundle.summary.plan;
    // A plan window or interval that does not parse is refused by the run.
    let (Ok(start), Ok(end), Ok(step)) = (
        parse_datetime(&plan.simulation_start),
        parse_datetime(&plan.simulation_end),
        StepInterval::parse(&plan.computation_interval),
    ) else {
        return Ok(None);
    };
    let found =
        crate::precipitation::fixed_step_straddle(&bundle.h5, start, step.seconds(), end - start)?;
    Ok(found.map(|(begin, end, record)| {
        super::refusal_gated(
            STRADDLING_STEP,
            format!(
                "2D gridded rainfall with structures: the {step} s computation step from \
                 {begin} h to {end} h straddles the interior rain record time {record} h, where the rate \
                 changes (no HEC-RAS run with structures confirms the split of such a step)"
            ),
            "P4",
            Gate::RainStraddlingStep,
        )
    }))
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    const COMBOS: [FeatureCombo; 5] = [
        FeatureCombo::Rain,
        FeatureCombo::Courant,
        FeatureCombo::RainCourant,
        FeatureCombo::RainCurveNumber,
        FeatureCombo::RainCourantCurveNumber,
    ];

    fn row(parts: [&str; 5]) -> Vec<String> {
        parts.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn gate_names_are_unique_and_parse_back() {
        for gate in Gate::ALL {
            assert_eq!(Gate::parse(gate.name()), Some(gate));
        }
        let mut names: Vec<_> = Gate::ALL.iter().map(|g| g.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Gate::ALL.len());
        assert_eq!(Gate::parse("plan.breach"), None);
        assert_eq!(Gate::parse("geometry.2d_infiltration"), None);
    }

    #[test]
    fn gate_names_are_the_contract() {
        assert_eq!(Gate::CoupledBridges.name(), "geometry.coupled_bridges");
        assert_eq!(
            Gate::DirectInterface.name(),
            "geometry.direct_1d_2d_interface"
        );
        assert_eq!(
            Gate::InfiltrationCourant.name(),
            "geometry.2d_infiltration.courant"
        );
        assert_eq!(
            Gate::ImperviousCourant.name(),
            "geometry.2d_percent_impervious.courant"
        );
        assert!(Gate::CoupledBridges.applies_to_coupled());
        assert!(Gate::DirectInterface.applies_to_coupled());
        assert!(!Gate::InfiltrationCourant.applies_to_coupled());
        assert!(!Gate::ImperviousCourant.applies_to_coupled());
        assert_eq!(
            Gate::RainStraddlingStep.name(),
            "event.2d_rainfall.straddling_step"
        );
        assert!(!Gate::RainStraddlingStep.applies_to_coupled());
        assert_eq!(
            Gate::LateralCulvert2d.name(),
            "structure.lateral_culvert_to_2d"
        );
        assert_eq!(Gate::LateralGate2d.name(), "structure.lateral_gate_to_2d");
        assert!(Gate::LateralCulvert2d.applies_to_coupled());
        assert!(Gate::LateralGate2d.applies_to_coupled());
        assert_eq!(Gate::Bridges2d.name(), "geometry.2d_bridges");
        assert_eq!(Gate::parse("geometry.2d_bridges"), Some(Gate::Bridges2d));
        assert!(!Gate::Bridges2d.applies_to_coupled());
    }

    #[test]
    fn a_gate_set_holds_only_the_gates_added() {
        let none = GateSet::default();
        for gate in Gate::ALL {
            assert!(!none.contains(gate));
            let one = none.with(gate);
            for other in Gate::ALL {
                assert_eq!(one.contains(other), gate == other);
            }
        }
        let two = none
            .with(Gate::DirectInterface)
            .with(Gate::ImperviousCourant);
        assert!(two.contains(Gate::DirectInterface) && two.contains(Gate::ImperviousCourant));
        assert!(!two.contains(Gate::CoupledBridges) && !two.contains(Gate::InfiltrationCourant));
    }

    #[test]
    fn combos_follow_the_scope_arms() {
        assert_eq!(FeatureCombo::of((false, false, false)), None);
        assert_eq!(FeatureCombo::of((false, false, true)), None);
        assert_eq!(
            FeatureCombo::of((true, false, false)),
            Some(FeatureCombo::Rain)
        );
        assert_eq!(
            FeatureCombo::of((false, true, false)),
            Some(FeatureCombo::Courant)
        );
        assert_eq!(
            FeatureCombo::of((false, true, true)),
            Some(FeatureCombo::Courant)
        );
        assert_eq!(
            FeatureCombo::of((true, true, false)),
            Some(FeatureCombo::RainCourant)
        );
        assert_eq!(
            FeatureCombo::of((true, false, true)),
            Some(FeatureCombo::RainCurveNumber)
        );
        assert_eq!(
            FeatureCombo::of((true, true, true)),
            Some(FeatureCombo::RainCourantCurveNumber)
        );
    }

    /// A combined cell may be `true` only when its components are.
    #[test]
    fn a_combined_cell_implies_its_components() {
        use FeatureCombo as C;
        for form in StructureForm::ALL {
            if cell(form, C::RainCourant) {
                assert!(cell(form, C::Rain) && cell(form, C::Courant), "{form:?}");
            }
            if cell(form, C::RainCourantCurveNumber) {
                assert!(
                    cell(form, C::RainCourant) && cell(form, C::RainCurveNumber),
                    "{form:?}"
                );
            }
            if cell(form, C::RainCurveNumber) {
                assert!(cell(form, C::Rain), "{form:?}");
            }
        }
    }

    /// Nothing is admitted until a slot flips its own cell with a passing native comparison: only
    /// the gated same-mesh cells, and rain or Courant steps on a weir-only one, have it. The pooled forms and every
    /// other structure have no cell at all.
    #[test]
    fn only_the_compared_same_mesh_cells_are_on() {
        for form in StructureForm::ALL {
            for combo in COMBOS {
                assert_eq!(
                    cell(form, combo),
                    form == StructureForm::SameMeshGated
                        || (form == StructureForm::SameMeshWeirOnly
                            && matches!(combo, FeatureCombo::Rain | FeatureCombo::Courant)),
                    "{form:?} {combo:?}"
                );
            }
        }
        assert!(areas_gap(1, (true, true, true)).is_none());
        for combo in [
            (true, false, false),
            (false, true, false),
            (true, true, false),
        ] {
            assert_eq!(areas_gap(2, combo), Some(MORE_THAN_ONE_AREA));
        }
        assert_eq!(areas_gap(0, (false, true, false)), Some(MORE_THAN_ONE_AREA));
        assert_eq!(areas_gap(3, (true, true, true)), Some(MORE_THAN_ONE_AREA));
    }

    #[test]
    fn structure_rows_are_classified_by_their_fields() {
        let same = row(["Connection", "2D", "Area 1", "2D", "Area 1"]);
        assert_eq!(
            classify_row(&same, Some(0.0), Some(0.0)),
            StructureForm::SameMeshWeirOnly
        );
        assert_eq!(
            classify_row(&same, Some(2.0), Some(0.0)),
            StructureForm::SameMeshGated
        );
        // A culvert group, or a bundle without the group columns, is not a known form.
        assert_eq!(
            classify_row(&same, Some(0.0), Some(1.0)),
            StructureForm::Other
        );
        assert_eq!(
            classify_row(&same, Some(1.0), Some(1.0)),
            StructureForm::Other
        );
        assert_eq!(classify_row(&same, None, Some(0.0)), StructureForm::Other);
        assert_eq!(classify_row(&same, Some(0.0), None), StructureForm::Other);
        let link = row(["Connection", "2D", "Area 1", "2D", "Area 2"]);
        assert_eq!(
            classify_row(&link, Some(0.0), Some(0.0)),
            StructureForm::MeshLink
        );
        let pool = row(["Connection", "2D", "Area 1", "SA", "Pool"]);
        assert_eq!(
            classify_row(&pool, Some(1.0), Some(0.0)),
            StructureForm::PoolConnection
        );
        let back = row(["Connection", "SA", "Pool", "2D", "Area 1"]);
        assert_eq!(
            classify_row(&back, None, None),
            StructureForm::PoolConnection
        );
        for other in [
            row(["Lateral", "XS", "", "2D", "Area 1"]),
            row(["Bridge", "XS", "", "XS", ""]),
            row(["Inline", "XS", "", "XS", ""]),
        ] {
            assert_eq!(
                classify_row(&other, Some(0.0), Some(0.0)),
                StructureForm::Other
            );
        }
        assert_eq!(classify_row(&[], None, None), StructureForm::Other);
    }

    #[test]
    fn route_counts_balance_against_the_structure_rows() {
        let none = RouteCounts::default();
        assert!(none.balances(0));
        assert!(!none.balances(1));
        let counts = RouteCounts {
            laterals: 3,
            bridges: 1,
            same_mesh: 0,
            mesh_links: 0,
            pools: 1,
        };
        assert_eq!(counts.structures(), 5);
        assert!(counts.balances(5) && !counts.balances(4));
    }

    #[test]
    fn legacy_routes_do_not_check_mkl_and_faer_availability_here() {
        for engine in [
            Engine::DiffusionWave,
            Engine::SweElm,
            Engine::SweLia,
            Engine::CoupledDiffusionWave,
            Engine::DirectCoupledDiffusionWave,
        ] {
            for backend in [Backend::Faer, Backend::Mkl] {
                assert_eq!(solver_refusal(engine, backend), None);
            }
        }
    }
}

#[cfg(test)]
mod rain_cell_tests {
    use super::*;

    /// The cell that the fixture's rain reads (one same-mesh weir-only row) is the switch of this
    /// route. The weir-only form has no switch for rain with a curve-number layer.
    #[test]
    fn the_weir_only_rain_cell_has_its_own_switch() {
        use FeatureCombo as C;
        let weir_only = StructureForm::SameMeshWeirOnly;
        assert_eq!(cell(weir_only, C::Rain), structures::SAME_MESH_WEIR_RAIN);
        assert!(!cell(weir_only, C::RainCurveNumber));
        assert!(!cell(weir_only, C::RainCourantCurveNumber));
    }

    /// Rain beside a mesh link, a pool connection or any other structure has no switch.
    #[test]
    fn rain_beside_other_structure_forms_has_no_switch() {
        use FeatureCombo as C;
        use StructureForm as F;
        for form in [F::MeshLink, F::PoolConnection, F::Other] {
            for combo in [
                C::Rain,
                C::RainCourant,
                C::RainCurveNumber,
                C::RainCourantCurveNumber,
            ] {
                assert!(!cell(form, combo), "{form:?} {combo:?}");
            }
        }
    }

    /// The straddling-step refusal is waived by its own gate only, never by one of the legacy
    /// opt-in keys (the dispatcher waives by exact key or by gate).
    #[test]
    fn only_its_own_gate_waives_the_straddling_step() {
        assert_eq!(STRADDLING_STEP, "event.2d_rainfall.straddling_step");
        assert_eq!(Gate::parse(STRADDLING_STEP), Some(Gate::RainStraddlingStep));
        for key in [
            super::super::UNQUALIFIED_RAIN,
            super::super::UNQUALIFIED_ADAPTIVE,
            super::super::UNQUALIFIED_BREACH,
            crate::same_mesh::UNQUALIFIED_KEY,
        ] {
            assert_ne!(STRADDLING_STEP, key);
        }
    }
}

#[cfg(test)]
mod amg_solver_tests {
    use super::{AMG_ROUTE_UNQUALIFIED, solver_refusal};
    use crate::route::{Backend, Engine};

    const AMG: [Backend; 2] = [Backend::Amg, Backend::GpuAmg];
    const ENGINES: [Engine; 7] = [
        Engine::DiffusionWave,
        Engine::SweElm,
        Engine::SweLia,
        Engine::CoupledDiffusionWave,
        Engine::CoupledSweElm,
        Engine::CoupledFv1dDiffusionWave,
        Engine::DirectCoupledDiffusionWave,
    ];

    /// CPU AMG stays within the original qualification boundary.
    #[test]
    fn amg_is_admitted_on_the_diffusion_wave_engines_only() {
        {
            let backend = Backend::Amg;
            for engine in [Engine::DiffusionWave, Engine::CoupledDiffusionWave] {
                assert_eq!(
                    solver_refusal(engine, backend),
                    None,
                    "{} on {}",
                    backend.name(),
                    engine.name()
                );
            }
            for engine in [
                Engine::SweElm,
                Engine::SweLia,
                Engine::CoupledSweElm,
                Engine::CoupledFv1dDiffusionWave,
                Engine::DirectCoupledDiffusionWave,
            ] {
                let refused = solver_refusal(engine, backend).unwrap_or_else(|| {
                    panic!("{} must be refused on {}", backend.name(), engine.name())
                });
                assert_eq!(refused.key, AMG_ROUTE_UNQUALIFIED);
                assert_eq!(refused.planned, "P4b");
                assert_eq!(refused.gate, None);
                assert!(
                    refused.detail.contains(backend.name()),
                    "{}",
                    refused.detail
                );
                assert!(refused.detail.contains(engine.name()), "{}", refused.detail);
            }
        }
    }

    #[test]
    fn cpu_swe_opt_in_only_changes_standalone_elm() {
        for engine in ENGINES {
            for backend in [
                Backend::Mkl,
                Backend::Faer,
                Backend::Amg,
                Backend::GpuAmg,
                Backend::GpuAmgVram,
            ] {
                let before = solver_refusal(engine, backend);
                let after = super::solver_refusal_with_amg_swe(engine, backend, true);
                if (engine, backend) == (Engine::SweElm, Backend::Amg) {
                    assert!(
                        before
                            .unwrap()
                            .detail
                            .contains(crate::route::UNQUALIFIED_AMG_SWE)
                    );
                    assert!(after.is_none());
                } else {
                    assert_eq!(before, after);
                }
            }
        }
    }

    /// Every engine is covered: no engine is neither admitted nor refused for an AMG solver.
    #[test]
    fn every_engine_has_a_verdict_for_both_amg_solvers() {
        for engine in ENGINES {
            for backend in AMG {
                let admitted = solver_refusal(engine, backend).is_none();
                assert_eq!(
                    admitted,
                    backend == Backend::GpuAmg
                        || matches!(engine, Engine::DiffusionWave | Engine::CoupledDiffusionWave),
                    "{} on {}",
                    backend.name(),
                    engine.name()
                );
            }
        }
    }

    /// The VRAM-resident backend admits the standalone diffusion-wave and SWE engines (the SWE
    /// engines under their own opt-in, which `solve` and the dispatcher check) and refuses every
    /// coupled engine.
    #[test]
    fn vram_backend_admits_the_standalone_engines_only() {
        for engine in ENGINES {
            let admitted = solver_refusal(engine, Backend::GpuAmgVram).is_none();
            assert_eq!(
                admitted,
                matches!(
                    engine,
                    Engine::DiffusionWave | Engine::SweElm | Engine::SweLia
                ),
                "{}",
                engine.name()
            );
            if !admitted {
                let refused = solver_refusal(engine, Backend::GpuAmgVram).unwrap();
                assert_eq!(refused.key, AMG_ROUTE_UNQUALIFIED);
            }
        }
    }

    /// Method and target are independent choices, and a name is one pair of them. The verdict of
    /// every engine and backend is written out, so the two cannot trade places unnoticed.
    #[test]
    fn a_backend_is_one_method_on_one_target() {
        use crate::route::{ExecutionTarget as Target, LinearMethod as Method};
        const ADMITTED: [(Backend, Method, Target, [bool; 7]); 5] = {
            // In the order of `ENGINES`: DW, SWE-ELM, SWE-LIA, DW and SWE coupled to FD 1D, DW
            // coupled to FV 1D, direct 1D/2D.
            const ALL: [bool; 7] = [true; 7];
            const DW: [bool; 7] = [true, false, false, true, false, false, false];
            const STANDALONE: [bool; 7] = [true, true, true, false, false, false, false];
            [
                (Backend::Faer, Method::Faer, Target::Host, ALL),
                (Backend::Mkl, Method::Mkl, Target::Host, ALL),
                (Backend::Amg, Method::Amg, Target::Host, DW),
                (Backend::GpuAmg, Method::GpuAmg, Target::Host, ALL),
                (
                    Backend::GpuAmgVram,
                    Method::GpuAmg,
                    Target::CudaResident,
                    STANDALONE,
                ),
            ]
        };
        for (i, (backend, method, target, admitted)) in ADMITTED.into_iter().enumerate() {
            assert_eq!((backend.method(), backend.target()), (method, target));
            assert_eq!(backend.is_resident(), target == Target::CudaResident);
            assert_eq!(backend.available(), method.available());
            for (other, ..) in &ADMITTED[..i] {
                assert_ne!((other.method(), other.target()), (method, target));
            }
            for (engine, admitted) in ENGINES.into_iter().zip(admitted) {
                let refused = solver_refusal(engine, backend).map(|r| r.key);
                let expected = if !admitted {
                    Some(AMG_ROUTE_UNQUALIFIED)
                } else {
                    (engine == Engine::CoupledFv1dDiffusionWave
                        && !method.is_amg()
                        && !method.available())
                    .then_some("route.backend_unavailable")
                };
                assert_eq!(refused, expected, "{} on {}", backend.name(), engine.name());
            }
        }
    }

    /// The FV lateral route checks that the selected backend was compiled in.
    #[test]
    fn fv_lateral_requires_an_available_mkl_or_faer_backend() {
        for backend in [Backend::Mkl, Backend::Faer] {
            let refusal = solver_refusal(Engine::CoupledFv1dDiffusionWave, backend);
            if backend.available() {
                assert_eq!(refusal, None);
            } else {
                assert_eq!(refusal.unwrap().key, "route.backend_unavailable");
            }
        }
    }

    #[test]
    fn amg_backend_names_round_trip_and_are_never_the_default() {
        for backend in AMG {
            assert_eq!(Backend::parse(backend.name()), Some(backend));
            assert!(backend.is_amg());
        }
        assert!(!Backend::Mkl.is_amg() && !Backend::Faer.is_amg());
        assert!(Backend::Amg.available());
        assert_eq!(Backend::GpuAmg.available(), cfg!(feature = "gpu-amg"));
        assert!(!matches!(
            Backend::default_available(),
            Some(Backend::Amg | Backend::GpuAmg)
        ));
    }

    /// The library entry point refuses before it reads the model, so any pre-solve 2D plan HDF
    /// will do. Run with `--ignored` and `FAST_UNSTEADY_ANY_2D_BUNDLE` set to one.
    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    #[test]
    #[ignore = "needs FAST_UNSTEADY_ANY_2D_BUNDLE, a pre-solve 2D plan HDF"]
    fn library_solve_refuses_amg_outside_diffusion_wave_before_reading_the_model() {
        use crate::route::solve;
        use fast_unsteady_bundle::Bundle;
        use std::path::Path;

        let path = std::env::var("FAST_UNSTEADY_ANY_2D_BUNDLE")
            .expect("set FAST_UNSTEADY_ANY_2D_BUNDLE to a pre-solve 2D plan HDF");
        let bundle = Bundle::open(Path::new(&path), None).expect("bundle opens");
        for engine in [
            Engine::SweElm,
            Engine::SweLia,
            Engine::CoupledSweElm,
            Engine::DirectCoupledDiffusionWave,
        ] {
            {
                let backend = Backend::Amg;
                let err = solve(
                    &bundle,
                    engine,
                    backend,
                    1,
                    Default::default(),
                    Default::default(),
                )
                .err()
                .unwrap_or_else(|| {
                    panic!("{} must be refused on {}", backend.name(), engine.name())
                });
                assert!(err.starts_with(AMG_ROUTE_UNQUALIFIED), "{err}");
            }
        }
    }
}
