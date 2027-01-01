//! Production routing of 2D plans (the `fast-unsteady solve` path).
//!
//! [`precheck`] and [`build`] classify a bundle that carries `Geometry/2D Flow Areas` into one
//! of the qualified engine paths, or into typed refusals with stable keys. [`solve`] then runs
//! the path with the same model construction, PARDISO settings and result-tree assembly as the
//! parity oracles:
//!
//! | Engine | Oracle | Construction |
//! |---|---|---|
//! | 2D diffusion wave | `dw_trial`, `pool_connection_oracle` | [`Model::read`], fixed-step outputs, [`Model::fixed_step_result_tree`] (placeholder reach included) |
//! | 2D SWE-ELM | `swe_trial`, `p19_swe_oracle` | [`swe_elm::model::fixed_step_results`] |
//! | 2D SWE-LIA | none; graded by whole-plan comparison ([`lia`]) | the SWE-ELM engine without advection |
//! | 1D finite difference + 2D diffusion wave | `lateral_coupling_oracle` | [`LateralCoupledModel::read`], `run`, `fixed_step_result_tree` |
//!
//! Backends: MKL uses [`dw::mkl_solver`] (PARDISO `NativeSpd::Direct`, fixed pattern) for DW
//! and `PardisoSolver::native_spd(partial)` for SWE-ELM, exactly as the oracles; faer uses
//! [`dw::faer_solver`].

use crate::adaptive::NativeCourantControls;
use crate::mesh_connection::CREST_BELOW_CELLS_KEY;
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use crate::model::LateralCoupledModel;
use crate::model::Model;
use fast_unsteady_bundle::capability::{Admissions, initial_conditions_members};
use fast_unsteady_bundle::{
    Bundle,
    hdf::{H5, Value},
    ruleset::RuleSet,
    units::UnitSystem,
};
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::ResultsTree;
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use fast_unsteady_results::twod::DssIntervals;
use std::collections::{BTreeMap, BTreeSet};

pub mod admission;
mod coupled;
mod direct;
pub mod early;
pub mod lia;
mod physics;

pub use crate::restart_output::RestartOutput;
use admission::{BuildOptions, Gate, RouteCounts};
pub use direct::drains_into_area;

/// Opt-out switch for 2D reference-location output.
pub const REFERENCE_OUTPUT_ENV: &str = crate::reference_output::SWITCH;

/// Whether 2D reference line and point output is enabled for this run (default-on, opt-out via
/// `FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT=0`).
pub fn reference_output_requested() -> Result<bool, String> {
    crate::reference_output::requested()
}

const AREAS: &str = "Geometry/2D Flow Areas/Attributes";
const CENTERLINES: &str = "Geometry/River Centerlines/Attributes";
const STRUCTURES: &str = "Geometry/Structures/Attributes";
const STORAGE: &str = "Geometry/Storage Areas/Attributes";
const REACH_CONNECTIONS: &str = "Geometry/GeomPreprocess/Reach Connections";
const COUPLED_MULTI_AREA: &str = "geometry.coupled_2d_multiple_areas";
/// Opt-in key of a culvert group through a finite-difference lateral structure into a
/// diffusion-wave area ([`admission::Gate::LateralCulvert2d`]).
pub const LATERAL_CULVERT_2D: &str = "structure.lateral_culvert_to_2d";
/// Opt-in key of a prescribed sluice-gate group through a finite-difference lateral structure
/// into a diffusion-wave area ([`admission::Gate::LateralGate2d`]).
pub const LATERAL_GATE_2D: &str = "structure.lateral_gate_to_2d";
/// Land-cover calibration regions; one row per region.
const CALIBRATION_REGIONS: &str = "Geometry/Land Cover (Manning's n)/Attributes";

pub use physics::{
    PHYSICS_NOT_WIRED, PHYSICS_RAS2025_EXPLICIT, PHYSICS_SWE_HLL_TSG, PHYSICS_SWE_SX, PhysicsMode,
};

/// A qualified 2D engine path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// 2D-only plan, diffusion wave, optionally one gated storage-area connection.
    DiffusionWave,
    /// 2D-only plan, SWE-ELM, optionally one gated storage-area connection.
    SweElm,
    /// 2D-only plan, SWE-LIA (local inertia approximation), one area without structures.
    SweLia,
    /// One classic finite-difference reach linked to one DW mesh by lateral structures.
    CoupledDiffusionWave,
    /// One classic finite-difference reach linked to one SWE-ELM mesh by lateral structures.
    CoupledSweElm,
    /// One finite-volume reach linked to one DW mesh by lateral structures.
    CoupledFv1dDiffusionWave,
    /// One classic finite-difference reach attached directly to a DW mesh's perimeter faces,
    /// without lateral structures. Declared by the integration scaffold; not built yet.
    DirectCoupledDiffusionWave,
}

impl Engine {
    /// Stable engine name reported by the CLI.
    pub fn name(self) -> &'static str {
        match self {
            Self::DiffusionWave => "2d_diffusion_wave",
            Self::SweElm => "2d_swe_elm",
            Self::SweLia => "2d_swe_lia",
            Self::CoupledDiffusionWave => "1d_2d_coupled_diffusion_wave",
            Self::CoupledSweElm => "1d_2d_coupled_swe_elm",
            Self::CoupledFv1dDiffusionWave => "fv1d_2d_coupled_diffusion_wave",
            Self::DirectCoupledDiffusionWave => "1d_2d_direct_diffusion_wave",
        }
    }

    /// The engine of a 2D-only plan. The time loops of these alone record their steps, stop early
    /// and book a water balance.
    pub fn standalone(self) -> bool {
        matches!(self, Self::DiffusionWave | Self::SweElm | Self::SweLia)
    }
}

/// How the linear systems of a 2D run are solved. Where the run steps is [`ExecutionTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearMethod {
    /// faer sparse Cholesky.
    Faer,
    /// oneMKL PARDISO.
    Mkl,
    /// CPU pairwise-aggregation AMG-FCG.
    Amg,
    /// CUDA AGMG-FCG.
    GpuAmg,
}

impl LinearMethod {
    pub fn name(self) -> &'static str {
        match self {
            Self::Faer => "faer",
            Self::Mkl => "mkl",
            Self::Amg => "amg",
            Self::GpuAmg => "gpu-amg",
        }
    }

    /// Whether this build has the method.
    pub fn available(self) -> bool {
        match self {
            Self::Faer => cfg!(feature = "faer"),
            Self::Mkl => cfg!(feature = "mkl-link"),
            Self::Amg => true,
            Self::GpuAmg => cfg!(feature = "gpu-amg"),
        }
    }

    /// An iterative AMG method (opt-in, never the default, never a fallback).
    pub fn is_amg(self) -> bool {
        matches!(self, Self::Amg | Self::GpuAmg)
    }
}

/// Where a 2D run keeps its state and steps it, whatever solves its linear systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTarget {
    /// The host steps the run. A device method solves single systems for it.
    Host,
    /// The run steps in the memory of a CUDA device and the host reads the output back.
    CudaResident,
}

impl ExecutionTarget {
    pub fn name(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::CudaResident => "cuda-resident",
        }
    }
}

/// A `--solver` choice: a linear method and an execution target under one name. Only the pairs
/// listed here exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Faer,
    Mkl,
    /// CPU pairwise-aggregation AMG-FCG (`--solver amg`). Opt-in and experimental: L2 at most,
    /// standalone SWE-ELM requires [`UNQUALIFIED_AMG_SWE`].
    Amg,
    /// CUDA AGMG hybrid (`--solver gpu-amg`). SWE requires a separate opt-in and
    /// remains unqualified. This backend needs a build with the `gpu-amg` feature and the plugin at run time.
    GpuAmg,
    /// Experimental resident CUDA engine for standalone DW or SWE with its equation-specific
    /// opt-in and a plugin with the corresponding device entry points.
    GpuAmgVram,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Self::Faer => "faer",
            Self::Mkl => "mkl",
            Self::Amg => "amg",
            Self::GpuAmg => "gpu-amg",
            Self::GpuAmgVram => "gpu-amg-vram",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "faer" => Some(Self::Faer),
            "mkl" => Some(Self::Mkl),
            "amg" => Some(Self::Amg),
            "gpu-amg" => Some(Self::GpuAmg),
            "gpu-amg-vram" => Some(Self::GpuAmgVram),
            _ => None,
        }
    }

    /// What solves the linear systems.
    pub fn method(self) -> LinearMethod {
        match self {
            Self::Faer => LinearMethod::Faer,
            Self::Mkl => LinearMethod::Mkl,
            Self::Amg => LinearMethod::Amg,
            Self::GpuAmg | Self::GpuAmgVram => LinearMethod::GpuAmg,
        }
    }

    /// Where the run steps.
    pub fn target(self) -> ExecutionTarget {
        match self {
            Self::GpuAmgVram => ExecutionTarget::CudaResident,
            Self::Faer | Self::Mkl | Self::Amg | Self::GpuAmg => ExecutionTarget::Host,
        }
    }

    /// Whether the run steps on the device.
    pub fn is_resident(self) -> bool {
        self.target() == ExecutionTarget::CudaResident
    }

    /// Whether this build can run the backend.
    pub fn available(self) -> bool {
        self.method().available()
    }

    /// One of the opt-in AMG solvers (never the default, never a fallback).
    pub fn is_amg(self) -> bool {
        self.method().is_amg()
    }

    /// The parity backend (linked oneMKL) when built, otherwise faer.
    pub fn default_available() -> Option<Self> {
        [Self::Mkl, Self::Faer].into_iter().find(|b| b.available())
    }

    /// The backend of a run that names none. faer solves the standalone diffusion wave several
    /// times faster than oneMKL at the same L2 parity, so it comes first there; every other
    /// engine keeps the parity backend.
    pub fn default_for(engine: Engine) -> Option<Self> {
        match engine {
            Engine::DiffusionWave => [Self::Faer, Self::Mkl].into_iter().find(|b| b.available()),
            _ => Self::default_available(),
        }
    }
}

/// A typed refusal: stable key, human detail, planned phase.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub key: &'static str,
    pub detail: String,
    pub planned: &'static str,
    /// The opt-in that waives this refusal, if it has one. A refusal without a gate is waived only
    /// by the legacy per-key opt-ins of the dispatcher, or not at all.
    pub gate: Option<Gate>,
}

fn refusal(key: &'static str, detail: impl Into<String>, planned: &'static str) -> Refusal {
    Refusal {
        key,
        detail: detail.into(),
        planned,
        gate: None,
    }
}

/// A refusal that the caller can waive by opting in to `gate`.
fn refusal_gated(
    key: &'static str,
    detail: impl Into<String>,
    planned: &'static str,
    gate: Gate,
) -> Refusal {
    Refusal {
        gate: Some(gate),
        ..refusal(key, detail, planned)
    }
}

fn texts(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::Texts(v)) => v.clone(),
        Some(Value::Text(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
}

/// Refusal key for a SWE-ELM plan that switches the Coriolis term on.
pub const SWE_CORIOLIS: &str = "plan.2d_coriolis";

/// float32 maximum, the value HEC-RAS 7.0.2 stores in `2D Latitude for Coriolis` when no
/// latitude is set.
const LATITUDE_UNSET: f64 = 3.0e38;

fn latitude_text(value: Option<&Value>) -> String {
    let show = |v: f64| {
        if v >= LATITUDE_UNSET {
            "unset".to_owned()
        } else {
            v.to_string()
        }
    };
    match value {
        None => "absent".to_owned(),
        Some(Value::Float(v)) => show(*v),
        Some(Value::Floats(v)) => v.iter().map(|&x| show(x)).collect::<Vec<_>>().join(", "),
        Some(_) => "unreadable".to_owned(),
    }
}

/// Refuses a SWE-ELM plan whose Coriolis setting the engine cannot apply.
///
/// `2D Coriolis` is a plan-wide `Plan Data/Plan Parameters` attribute, and a missing attribute
/// means off. With `True` and one latitude in [-90, 90] degrees, the standalone SWE-ELM engine
/// applies the Coriolis term `f = 2 Omega sin(latitude)` in the face momentum step
/// ([`crate::swe_elm::coriolis_normal_velocity`]), graded against HEC-RAS 7.0.2 Chippewa_2D
/// natives at 30 and 45 degrees. Refused: `True` with the unset latitude sentinel (float32
/// maximum) or an out-of-range latitude, any value other than `True` or `False` (including one
/// that cannot be read), and Coriolis on a SWE-ELM area coupled to 1D reaches (`coupled`), which
/// no native grades. `2D Latitude for Coriolis` alone never refuses: with Coriolis off the
/// latitude has no effect, and the qualified Chippewa p02 and BaldEagle p19 bundles store the
/// unset sentinel.
///
/// A request for `HDF Additional Output Variables` does not refuse here: the omitted-outputs
/// record reports any name the engine did not write as `hdf_additional_output`.
pub(crate) fn swe_coriolis_refusals(
    parameters: &BTreeMap<String, Value>,
    coupled: bool,
) -> Vec<Refusal> {
    let shown = || {
        let value = match parameters.get("2D Coriolis") {
            Some(Value::Text(s)) => s.trim().to_owned(),
            Some(other) => format!("{other:?}"),
            None => "absent".to_owned(),
        };
        format!(
            "2D Coriolis = {value} (2D Latitude for Coriolis = {})",
            latitude_text(parameters.get("2D Latitude for Coriolis"))
        )
    };
    match crate::swe_elm::coriolis_setting(parameters) {
        crate::swe_elm::CoriolisSetting::Off => Vec::new(),
        crate::swe_elm::CoriolisSetting::On { .. } if !coupled => Vec::new(),
        crate::swe_elm::CoriolisSetting::On { .. } => vec![refusal(
            SWE_CORIOLIS,
            format!(
                "{}; Coriolis on a SWE-ELM area coupled to 1D reaches is not graded",
                shown()
            ),
            "P4b",
        )],
        crate::swe_elm::CoriolisSetting::Unusable(why) => {
            vec![refusal(SWE_CORIOLIS, format!("{}; {why}", shown()), "P4b")]
        }
    }
}

pub(crate) fn rows(bundle: &Bundle, path: &str) -> Result<u64, String> {
    Ok(bundle
        .h5
        .shape(path)?
        .and_then(|s| s.first().copied())
        .unwrap_or(0))
}

/// Physical cells of every 2D flow area (the `Cell Count` attribute column).
pub fn physical_cells(bundle: &Bundle) -> Result<u64, String> {
    let counts = bundle
        .h5
        .compound_number(AREAS, "Cell Count")
        .map_err(|e| e.to_string())?;
    Ok(counts.iter().map(|&c| c.max(0.0) as u64).sum())
}

/// Refusal key for a plan HDF flag that adds rows or datasets the 2D result writer does not
/// produce.
pub const HDF_OUTPUT_FLAG: &str = "plan.hdf_output_flag";

/// Plan HDF flags that change which rows or datasets native writes. The 2D writer produces the
/// standard result set only, so a plan that switches one on would get a result that lacks what
/// it asked for.
///
/// `HDF Write Time Slices` is not listed: `plan.time_slicing` refuses it. A request for
/// additional output variables (`HDF Additional Output Variables`) does not refuse either: the
/// engine writes the names it has writers for, and the omitted-outputs record reports any other
/// as `hdf_additional_output` (exit 4).
///
/// HEC-RAS 7.0.2 neither stores `HDF Face Node Velocities` in the plan HDF nor changes its result
/// when the plan text sets it (Chippewa_2D p02, diffusion wave, all 84 result datasets bitwise),
/// so the attribute appears only in a file written by another release and stays refused there.
const HDF_OUTPUT_FLAGS: [&str; 2] = [HDF_WRITE_WARMUP, "HDF Face Node Velocities"];

const HDF_WRITE_WARMUP: &str = "HDF Write Warmup";

/// Refuses a 2D plan that switches on a plan HDF output flag.
///
/// The off forms are an absent attribute, the text `False` or `0`, and the integer 0. Every other
/// value refuses, including one that cannot be read, so an unfamiliar storage form fails closed.
/// The layout flags (`HDF Chunk Size`, `HDF Compression`, `HDF Fixed Rows`, `HDF Flush`,
/// `HDF Spatial Parts`, `HDF Use Max Rows`) change storage, not content, and do not refuse.
///
/// `HDF Write Warmup = True` is admitted when `1D-2D Number of Warmup Steps` is 0 or absent:
/// HEC-RAS 7.0.2 writes warm-up rows only for those steps, so the result is the standard set
/// (Chippewa_2D p02, diffusion wave and SWE-ELM: every result dataset bitwise against the
/// flag-off native). With warm-up steps it puts one Base Output row per step in front of the
/// others; a 2D-only plan gets them too (`model::warmup_rows`, whose
/// `Model::warmup_rows_blocker` names the forms that still refuse), a coupled 1D-2D plan does
/// not.
pub(crate) fn hdf_output_flag_refusals(
    parameters: &BTreeMap<String, Value>,
    two_d_only: bool,
) -> Vec<Refusal> {
    let warmup_steps = match parameters.get("1D-2D Number of Warmup Steps") {
        None => Some(0),
        Some(value) => value.as_i64(),
    };
    HDF_OUTPUT_FLAGS
        .iter()
        .filter_map(|&name| {
            let shown = match parameters.get(name)? {
                Value::Text(s) if s.trim().eq_ignore_ascii_case("False") || s.trim() == "0" => {
                    return None;
                }
                Value::Int(0) => return None,
                Value::Text(s)
                    if name == HDF_WRITE_WARMUP
                        && warmup_steps.is_some_and(|n| n == 0 || (n > 0 && two_d_only))
                        && s.trim().eq_ignore_ascii_case("True") =>
                {
                    return None;
                }
                Value::Text(s) => s.trim().to_owned(),
                other => format!("{other:?}"),
            };
            let why = match (name == HDF_WRITE_WARMUP, warmup_steps) {
                (true, Some(n)) if n != 0 => format!(
                    "the plan has {n} warm-up step(s), whose rows HEC-RAS prepends to Base Output; the result writer of a coupled 1D-2D plan does not produce them"
                ),
                (true, None) => "the warm-up step count cannot be read".to_owned(),
                _ => "the 2D result writer produces the standard result set only".to_owned(),
            };
            Some(refusal(
                HDF_OUTPUT_FLAG,
                format!("{name} = {shown}; {why}"),
                "P4b",
            ))
        })
        .collect()
}

/// Refusal for a wind record. Outside the experimental form (one 2D-only SWE-ELM area without
/// structures, a uniform record, the Eulerian frame and a known drag law,
/// [`crate::wind::Wind::read`]) it refuses under `event.meteorology`, which no opt-in waives.
/// Inside it, it refuses under [`crate::wind::WIND_KEY`] unless the caller opted in: the stress
/// rule is not at L2 against HEC-RAS 7.0.2 for every wind speed. Nothing when the plan has no
/// wind record.
fn wind_refusal(
    bundle: &Bundle,
    equations: &[String],
    two_d_only: bool,
    areas: u64,
    admitted: bool,
) -> Result<Option<Refusal>, String> {
    if !bundle.h5.exists("Event Conditions/Meteorology/Wind")? {
        return Ok(None);
    }
    let shown = |why: &str| {
        Some(refusal(
            "event.meteorology",
            format!("2D wind: {why}"),
            "P4",
        ))
    };
    if !matches!(equations, [e] if e == "SWE-ELM") {
        return Ok(shown(
            "wind on a diffusion-wave area is not graded against HEC-RAS",
        ));
    }
    if !two_d_only || areas != 1 || rows(bundle, STRUCTURES)? != 0 {
        return Ok(shown(
            "wind is supported on one 2D-only SWE-ELM area without structures",
        ));
    }
    Ok(match crate::wind::Wind::read(&bundle.h5) {
        Ok(_) if admitted => None,
        Ok(_) => Some(refusal(
            crate::wind::WIND_KEY,
            "2D wind forcing is experimental (L2 against HEC-RAS 7.0.2 at 10 ft/s, not at 30 ft/s); --allow-unqualified-feature event.wind runs it",
            "P4",
        )),
        Err(why) => shown(&why),
    })
}

/// Why an evapotranspiration record stays refused (`event.meteorology`), or `None` when the plan
/// has none or is in the graded form ([`admitted::EVAPOTRANSPIRATION_DEFICIT_CONSTANT`]): a
/// constant in in/hr on a HEC-RAS 7.0 2D-only diffusion-wave plan with one area, no structures or
/// storage areas, a fixed step, gridded rain, a computed start and the qualified
/// deficit-and-constant layer without percent impervious.
fn evapotranspiration_refusal(
    bundle: &Bundle,
    context: &InfiltrationContext,
    layers: &[AreaInfiltration],
) -> Result<Option<Refusal>, String> {
    if !bundle.h5.exists(crate::evapotranspiration::ROOT)? {
        return Ok(None);
    }
    let attribute = |name: &str| -> Result<Option<String>, String> {
        Ok(bundle
            .h5
            .attrs("Event Conditions/Unsteady/Initial Conditions")?
            .get(name)
            .and_then(Value::as_text)
            .map(str::to_owned))
    };
    if let Err(why) = crate::evapotranspiration::Evapotranspiration::read(&bundle.h5) {
        return Ok(Some(refusal("event.meteorology", why, "P4")));
    }
    let parameters = &bundle.summary.plan_parameters;
    let plan = has_gridded_rain(bundle)?
        && rows(bundle, STRUCTURES)? == 0
        && rows(bundle, "Geometry/Storage Areas/Attributes")? == 0
        && bundle.summary.ruleset == Some(RuleSet::Hecras70)
        && attribute("Startup Mode")?.as_deref() == Some("Computed")
        && zero_or_absent(parameters.get("1D-2D Number of Warmup Steps"));
    Ok(evapotranspiration_reason(plan, context, layers)
        .map(|why| refusal("event.meteorology", why, "P4")))
}

/// Whether a plan parameter is missing or zero in every entry.
fn zero_or_absent(value: Option<&Value>) -> bool {
    match value {
        None => true,
        Some(Value::Floats(v)) => v.iter().all(|&v| v == 0.0),
        Some(Value::Ints(v)) => v.iter().all(|&v| v == 0),
        Some(v) => v.as_f64() == Some(0.0) || v.as_i64() == Some(0),
    }
}

/// The part of [`evapotranspiration_refusal`] outside the record itself. `plan` says that the
/// plan, rain and start are the graded form.
fn evapotranspiration_reason(
    plan: bool,
    context: &InfiltrationContext,
    layers: &[AreaInfiltration],
) -> Option<&'static str> {
    if !admitted::EVAPOTRANSPIRATION_DEFICIT_CONSTANT {
        Some("evapotranspiration is not modeled")
    } else if !plan
        || !context.two_d_only
        || !context.diffusion_wave
        || context.areas != 1
        || context.courant
    {
        Some(
            "evapotranspiration is graded only on a HEC-RAS 7.0 2D-only diffusion-wave plan with \
             one area, a fixed step, gridded rain, a computed start without 1D-2D warm-up steps \
             and no structures or storage areas",
        )
    } else if !matches!(layers, [layer]
        if layer.is_qualified_deficit_constant() && layer.impervious.is_none())
    {
        Some(
            "evapotranspiration is graded only beside a deficit-and-constant loss layer without \
             percent impervious",
        )
    } else {
        None
    }
}

/// Refusal for "2D Advanced Convergence" turned on for any 2D area: HEC-RAS then also ends
/// iterations when they stall, which is not implemented. A missing attribute means off; a value
/// that is neither off nor on in a known form is refused.
pub(crate) fn advanced_convergence_refusal(
    parameters: &BTreeMap<String, Value>,
) -> Option<Refusal> {
    let value = parameters.get("2D Advanced Convergence")?;
    let off = match value {
        Value::Int(v) => *v == 0,
        Value::Ints(v) => v.iter().all(|&v| v == 0),
        _ => false,
    };
    (!off).then(|| {
        refusal(
            ADVANCED_CONVERGENCE,
            format!(
                "2D Advanced Convergence = {value:?}; the stalled-iteration test it turns on is not implemented"
            ),
            "unowned",
        )
    })
}

#[cfg(test)]
mod advanced_convergence_tests {
    use super::{ADVANCED_CONVERGENCE, advanced_convergence_refusal};
    use fast_unsteady_bundle::hdf::Value;
    use std::collections::BTreeMap;

    fn refused(value: Option<Value>) -> Option<&'static str> {
        let parameters: BTreeMap<String, Value> = value
            .into_iter()
            .map(|v| ("2D Advanced Convergence".to_owned(), v))
            .collect();
        advanced_convergence_refusal(&parameters).map(|r| r.key)
    }

    #[test]
    fn a_missing_or_zero_flag_is_admitted() {
        assert_eq!(refused(None), None);
        assert_eq!(refused(Some(Value::Int(0))), None);
        assert_eq!(refused(Some(Value::Ints(vec![0, 0]))), None);
    }

    #[test]
    fn a_flag_on_in_any_area_is_refused_under_its_own_key() {
        assert_eq!(ADVANCED_CONVERGENCE, "plan.2d_advanced_convergence");
        for value in [
            Value::Int(1),
            Value::Int(-1),
            Value::Ints(vec![1]),
            Value::Ints(vec![0, -1]),
        ] {
            assert_eq!(refused(Some(value)), Some(ADVANCED_CONVERGENCE));
        }
    }

    #[test]
    fn a_flag_in_an_unknown_form_is_refused() {
        assert_eq!(
            refused(Some(Value::Other("short".into()))),
            Some(ADVANCED_CONVERGENCE)
        );
    }
}

#[cfg(test)]
mod output_flag_tests {
    use super::{HDF_OUTPUT_FLAG, hdf_output_flag_refusals};
    use fast_unsteady_bundle::hdf::Value;
    use std::collections::BTreeMap;

    fn flag_text(s: &str) -> Value {
        Value::Text(s.to_owned())
    }

    fn flag_details(entries: &[(&str, Value)]) -> Vec<String> {
        details(entries, true)
    }

    fn details(entries: &[(&str, Value)], two_d_only: bool) -> Vec<String> {
        let parameters: BTreeMap<String, Value> = entries
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect();
        hdf_output_flag_refusals(&parameters, two_d_only)
            .into_iter()
            .inspect(|r| assert_eq!(r.key, HDF_OUTPUT_FLAG))
            .map(|r| r.detail)
            .collect()
    }

    #[test]
    fn output_flags_that_are_off_do_not_refuse() {
        assert!(flag_details(&[]).is_empty(), "absent attributes mean off");
        let off = [
            ("HDF Write Warmup", flag_text("False")),
            ("HDF Face Node Velocities", Value::Int(0)),
        ];
        assert!(flag_details(&off).is_empty());
        let off_text = [
            ("HDF Write Warmup", flag_text("0")),
            ("HDF Face Node Velocities", flag_text("false")),
        ];
        assert!(flag_details(&off_text).is_empty());
    }

    #[test]
    fn attributes_this_key_does_not_own_do_not_refuse() {
        let others = [
            // Layout flags change storage, not content.
            ("HDF Flush", flag_text("True")),
            ("HDF Use Max Rows", flag_text("True")),
            ("HDF Chunk Size", Value::Int(4)),
            // `plan.time_slicing` refuses this one.
            ("HDF Write Time Slices", flag_text("True")),
            // Reported as an omitted output, not refused.
            (
                "HDF Additional Output Variables",
                Value::Texts(vec!["Face Flow".into()]),
            ),
        ];
        assert!(flag_details(&others).is_empty());
    }

    #[test]
    fn output_flags_that_are_on_refuse_and_name_the_flag() {
        let warm = ("1D-2D Number of Warmup Steps", Value::Int(20));
        for name in ["HDF Write Warmup", "HDF Face Node Velocities"] {
            let details = details(&[(name, flag_text("True")), warm.clone()], false);
            assert_eq!(details.len(), 1, "{name}");
            assert!(
                details[0].starts_with(&format!("{name} = True")),
                "{details:?}"
            );
        }
        let both = [
            ("HDF Write Warmup", flag_text("True")),
            ("HDF Face Node Velocities", Value::Int(-1)),
            warm,
        ];
        let two = details(&both, false);
        assert_eq!(two.len(), 2);
        assert!(two[0].contains("20 warm-up step(s)"), "{two:?}");
        // A 2D-only plan gets its warm-up rows; a negative count is no count.
        let one = flag_details(&both);
        assert_eq!(one.len(), 1);
        assert!(one[0].starts_with("HDF Face Node Velocities"), "{one:?}");
        let negative = ("1D-2D Number of Warmup Steps", Value::Int(-1));
        assert_eq!(flag_details(&[both[0].clone(), negative]).len(), 1);
    }

    #[test]
    fn write_warmup_without_warmup_steps_is_the_standard_result() {
        for steps in [None, Some(Value::Int(0))] {
            let mut entries = vec![("HDF Write Warmup", flag_text("True"))];
            entries.extend(steps.map(|v| ("1D-2D Number of Warmup Steps", v)));
            assert!(flag_details(&entries).is_empty(), "{entries:?}");
        }
        // The node-velocity flag still refuses on its own.
        assert_eq!(
            flag_details(&[
                ("HDF Write Warmup", flag_text("True")),
                ("HDF Face Node Velocities", flag_text("True")),
            ])
            .len(),
            1
        );
        // An unreadable step count fails closed.
        assert_eq!(
            flag_details(&[
                ("HDF Write Warmup", flag_text("True")),
                ("1D-2D Number of Warmup Steps", Value::Other("short".into())),
            ])
            .len(),
            1
        );
    }

    #[test]
    fn output_flags_in_an_unfamiliar_form_fail_closed() {
        assert_eq!(
            flag_details(&[("HDF Write Warmup", flag_text("-1"))]).len(),
            1
        );
        assert_eq!(
            flag_details(&[("HDF Write Warmup", Value::Int(1))]).len(),
            1
        );
        assert_eq!(
            flag_details(&[("HDF Face Node Velocities", Value::Other("short".into()))]).len(),
            1
        );
    }
}

/// Plan-level checks that need no model construction. An empty result means the plan may be
/// built by [`build`].
pub fn precheck(bundle: &Bundle) -> Result<Vec<Refusal>, String> {
    precheck_with(bundle, Admissions::default())
}

/// [`precheck`] with the caller's input opt-ins.
pub fn precheck_with(bundle: &Bundle, admit: Admissions) -> Result<Vec<Refusal>, String> {
    let parameters = &bundle.summary.plan_parameters;
    let mut out = Vec::new();
    let two_d_only = parameters.get("2D Only").and_then(Value::as_text) == Some("True");
    let direct = if two_d_only {
        None
    } else {
        direct::refusal(bundle)?
    };
    let attached = direct.is_some();
    out.extend(direct);
    let finite_volume =
        parameters.get("1D Methodology").and_then(Value::as_text) == Some("Finite Volume");
    if !two_d_only && finite_volume {
        let key = Gate::CoupledFv1d.name();
        let detail = "1D finite-volume reaches coupled to 2D flow areas";
        let lateral_dw = texts(parameters.get("2D Equation Set")).as_slice() == ["Diffusion Wave"]
            && out.is_empty();
        out.push(if lateral_dw {
            refusal_gated(key, detail, "P3", Gate::CoupledFv1d)
        } else {
            refusal(key, detail, "P3")
        });
    }
    let areas = rows(bundle, AREAS)?;
    let two_mesh = areas != 1 && two_mesh_candidate(bundle, areas, two_d_only)?;
    let independent = independent_dw(bundle, areas)?;
    if areas > 1 && !independent && fast_unsteady_bundle::precipitation_hydrograph::present(bundle)?
    {
        out.push(refusal(
            fast_unsteady_bundle::precipitation_hydrograph::OUT_OF_SCOPE,
            "multiple areas with precipitation hydrographs must be independent diffusion-wave meshes",
            "P4",
        ));
    }
    if two_mesh && areas > 2 {
        out.push(refusal_gated(
            Gate::MultipleAreas.name(),
            format!(
                "{areas} diffusion-wave 2D flow areas joined only by SA/2D connections; two areas are qualified, three or more have no HEC-RAS comparison"
            ),
            "P4",
            Gate::MultipleAreas,
        ));
    }
    if areas != 1 && !two_mesh && !independent {
        let lateral_dw = !two_d_only
            && !attached
            && !finite_volume
            && texts(parameters.get("2D Equation Set"))
                .iter()
                .all(|e| e == "Diffusion Wave");
        if lateral_dw && coupled_multi_area_candidate(bundle, areas)? {
            // The opt-in builds the lateral-coupled route; the reader still refuses the
            // 2D-to-storage connection of the stock topology.
            out.push(refusal_gated(
                COUPLED_MULTI_AREA,
                format!(
                    "{areas} coupled diffusion-wave areas with river laterals and a 2D-to-storage connection; mixed FD operators, connection exchange and combined results require qualification"
                ),
                "P4",
                Gate::CoupledMultipleAreas,
            ));
        } else if lateral_dw && areas > 1 {
            out.push(refusal_gated(
                COUPLED_MULTI_AREA,
                format!(
                    "one finite-difference reach and {areas} diffusion-wave areas reached by lateral weirs; the multi-area exchange is opt-in until graded"
                ),
                "P4",
                Gate::CoupledMultipleAreas,
            ));
        } else {
            out.push(refusal(
                "geometry.2d_multiple_areas",
                format!(
                    "{areas} 2D flow areas (qualified: one, independent 7.0 diffusion-wave areas, or diffusion-wave areas joined only by SA/2D connections)"
                ),
                "P4",
            ));
        }
    }
    if !two_d_only {
        // A culvert group or a gate group through a lateral structure into a 2D area is admitted
        // by default in the graded form only: one finite-difference reach and one
        // diffusion-wave area reached by its laterals (Muncie RS 7300 derived plans, L2 against
        // HEC-RAS 7.0.2). Every other route keeps it opt-in.
        let reaches = rows(bundle, CENTERLINES)?;
        let graded = lateral_controls_graded(areas, reaches, attached, finite_volume, parameters);
        for (column, key, gate, what) in [
            (
                "Culvert Groups",
                LATERAL_CULVERT_2D,
                Gate::LateralCulvert2d,
                "culvert",
            ),
            ("Gate Groups", LATERAL_GATE_2D, Gate::LateralGate2d, "gate"),
        ] {
            let count = lateral_controls_to_2d(bundle, column)?;
            if count > 0 && !graded {
                out.push(refusal_gated(
                    key,
                    format!(
                        "{count} lateral structure(s) with a {what} group into a 2D flow area outside the graded form (one finite-difference reach and one diffusion-wave area); the {what} exchange there is opt-in until graded"
                    ),
                    "P4C",
                    gate,
                ));
            }
        }
    }
    out.extend(hdf_output_flag_refusals(parameters, two_d_only));
    out.extend(advanced_convergence_refusal(parameters));
    let mut equations = texts(parameters.get("2D Equation Set"));
    equations.sort();
    equations.dedup();
    match equations.as_slice() {
        [e] if e == "Diffusion Wave" => {}
        [e] if e == "SWE-ELM" => {
            if !two_d_only {
                let fixed_lateral_shape = lateral_swe_shape(bundle, areas, attached);
                out.push(coupled_swe_refusal(fixed_lateral_shape));
            }
            out.extend(swe_coriolis_refusals(parameters, !two_d_only));
            // The model read asks the same of every plan without a storage connection.
            let storage_connection = rows(bundle, STRUCTURES)? != 0 && rows(bundle, STORAGE)? != 0;
            if two_d_only && !storage_connection && has_2d_normal_depth_line(&bundle.h5)? {
                out.push(refusal_gated(
                    Gate::SweNormalDepth.name(),
                    "standalone SWE-ELM normal-depth routing requires its experimental opt-in",
                    "P4",
                    Gate::SweNormalDepth,
                ));
            }
        }
        [e] if e == "SWE-LIA" => {
            out.extend(swe_coriolis_refusals(parameters, !two_d_only));
            out.extend(lia::refusal_of(bundle)?);
        }
        [e] => out.push(refusal(
            "plan.2d_equation_set",
            format!("2D Equation Set = {e}"),
            "unknown",
        )),
        [] => out.push(refusal(
            "plan.2d_equation_set",
            "Plan Parameters has no '2D Equation Set'",
            "unknown",
        )),
        many => out.push(refusal(
            "plan.2d_equation_set",
            format!("mixed per-area equation sets {many:?}"),
            "P4",
        )),
    }
    for solver in texts(parameters.get("2D Matrix Solver")) {
        if !(solver.eq_ignore_ascii_case("PARDISO")
            || solver.eq_ignore_ascii_case("PARDISO (Direct)"))
        {
            out.push(refusal(
                "plan.2d_matrix_solver",
                format!("2D Matrix Solver = {solver} (PARDISO only)"),
                "out of scope",
            ));
        }
    }
    out.extend(wind_refusal(
        bundle, &equations, two_d_only, areas, admit.wind,
    )?);
    let rain = has_gridded_rain(bundle)?;
    if normal_depth_under_ungridded_rain(&bundle.h5, rain)? {
        out.push(refusal(
            NORMAL_DEPTH_UNGRIDDED_RAIN,
            "a 2D normal-depth line in a plan with a Precipitation group but no gridded rainfall: \
             the group alone selects the line's written stage rule, which no HEC-RAS run confirms \
             for this case",
            "P4",
        ));
    }
    let controls = NativeCourantControls::read(&bundle.h5)?;
    let courant = controls.is_some();
    // HEC-RAS 7.0.2 computed nothing for these bounds; refused only under the Courant switch.
    // That switch also refuses the Courant assumption switches.
    let accept_native = courant_accept_native(bundle)?;
    if accept_native {
        out.extend(controls.and_then(courant_bounds_refusal));
        let rules = crate::assumed_rules::AssumedRules::from_env()?;
        out.extend(courant_switch_refusals(accept_native, rules));
    }
    let infiltration_layers = area_infiltration(&bundle.h5)?;
    let infiltration = infiltration_layers.iter().any(|a| a.layer.is_some());
    if independent && courant {
        out.push(refusal(
            "geometry.2d_multiple_areas",
            "independent areas require fixed steps: Courant face flows missed the native tolerance",
            "P4",
        ));
    }
    if infiltration && independent {
        out.push(refusal(
            "geometry.2d_multiple_areas",
            "infiltration on independent diffusion-wave areas has no native comparison",
            "P4",
        ));
    }
    let scope = rain_courant_scope(
        bundle,
        two_d_only,
        areas,
        &equations,
        (rain, courant, infiltration),
    )?;
    // A SWE-LIA plan gets one refusal for its rain and Courant form, from `lia::refusal_of`.
    let gap = scope.gap().filter(|_| equations != ["SWE-LIA"]);
    if courant && let Some(gap) = gap {
        out.push(refusal(
            UNQUALIFIED_ADAPTIVE,
            format!("Courant-controlled adaptive computation interval {gap} ({QUALIFIED_FORM})"),
            "P4",
        ));
    }
    if crate::breach::present(bundle)? {
        out.push(refusal(
            UNQUALIFIED_BREACH,
            "2D breach routing requires a qualified connection and executable breach record",
            "P4",
        ));
    }
    if rain && let Some(gap) = gap {
        out.push(refusal(
            UNQUALIFIED_RAIN,
            format!("2D gridded rainfall {gap} ({QUALIFIED_FORM})"),
            "P4",
        ));
    }
    // The dispatcher can admit the experimental form by `same_mesh::UNQUALIFIED_KEY`.
    // All other same-mesh forms are refused before model construction.
    for (key, detail) in crate::same_mesh::precheck(bundle)? {
        out.push(refusal(key, detail, "P4"));
    }
    // Mode-32 bridges inside one area: waived only by their own gate.
    let bridges = crate::bridge::refusal_details(bundle)?;
    let lines_supported =
        two_d_only && (equations == ["Diffusion Wave"] || equations == ["SWE-ELM"]);
    let conditions = if lines_supported || !bridges.is_empty() {
        crate::boundary::internal_conditions(bundle)?
    } else {
        Vec::new()
    };
    let collision = if bridges.is_empty() {
        None
    } else {
        crate::bridge::collision::precheck(bundle, &conditions)?
    };
    let blocked = collision.is_some();
    if let Some(detail) = collision {
        // No grant changes cell membership. Keep independent hard refusals,
        // but don't suggest opting in to a combination that cannot run.
        out.retain(|r| r.key != crate::same_mesh::UNQUALIFIED_KEY);
        out.insert(0, refusal(crate::bridge::KEY, detail, "P4"));
    } else {
        for detail in bridges {
            out.push(refusal_gated(
                crate::bridge::KEY,
                detail,
                "P4",
                Gate::Bridges2d,
            ));
        }
    }
    // Flow hydrographs on internal boundary-condition lines: waived only by their own gate, on
    // the standalone diffusion-wave and SWE-ELM routes. Any other condition on such a line, and
    // every other route, is refused by the model read.
    if lines_supported && !blocked {
        let lines: Vec<String> = conditions
            .into_iter()
            .filter(|[group, _, _]| group == "Flow Hydrographs")
            .map(|[_, area, line]| format!("{line:?} of {area:?}"))
            .collect();
        if !lines.is_empty() {
            out.push(refusal_gated(
                crate::boundary::INTERNAL_LINE_KEY,
                format!(
                    "{} flow hydrograph(s) on internal boundary-condition lines ({}): the line's \
                     flow enters the cells it crosses as volume sources",
                    lines.len(),
                    lines.join(", ")
                ),
                "P4",
                Gate::InternalLine2d,
            ));
        }
    }
    // A fixed rain step across a record time where the rate changes, with structures.
    out.extend(admission::straddling_step(bundle, rain, courant, gap)?);
    // An opted-in area precipitation record is the rain of the infiltration context when the
    // layers are the qualified curve-number form; the other layers keep their refusals.
    let area_rain = admit.precipitation_hydrograph
        && fast_unsteady_bundle::precipitation_hydrograph::present(bundle)?
        && infiltration_layers
            .iter()
            .all(|a| a.layer.is_none() || a.is_qualified_curve_number());
    let context = InfiltrationContext {
        two_d_only,
        diffusion_wave: equations == ["Diffusion Wave"],
        areas,
        courant,
        rain: rain || area_rain,
    };
    out.extend(evapotranspiration_refusal(
        bundle,
        &context,
        &infiltration_layers,
    )?);
    // Layers that are inert without precipitation are left out of the loss checks below.
    let dry = !context.rain && !precipitation_input(bundle)?;
    let infiltration_layers: Vec<AreaInfiltration> = infiltration_layers
        .into_iter()
        .filter(|layer| {
            !(dry
                && inert_without_precipitation(layer, &context, &equations, bundle.summary.ruleset))
        })
        .collect();
    let mut losses = infiltration_refusals_with(
        &infiltration_layers,
        &context,
        crate::infiltration::cn_rounding_native_from_env()?,
    );
    let hecras70 = bundle.summary.ruleset == Some(RuleSet::Hecras70);
    if equations == ["SWE-ELM"] && hecras70 {
        tag_swe_curve_number(&infiltration_layers, &context, &mut losses);
        if swe_courant_curve_number(bundle, &scope, &infiltration_layers)? {
            losses.retain(|loss| loss.gate != Some(Gate::SweCurveNumber));
        }
    }
    admit_deficit_constant(&mut losses, &context, hecras70, equations == ["SWE-ELM"]);
    admit_green_ampt(&mut losses, &context, hecras70, equations == ["SWE-ELM"]);
    out.extend(losses);
    out.extend(courant_reset_refusals(
        bundle,
        &infiltration_layers,
        &context,
    )?);
    let startup = bundle
        .h5
        .attrs("Event Conditions/Unsteady/Initial Conditions")?
        .get("Startup Mode")
        .and_then(Value::as_text)
        .map(str::to_owned);
    let prior_mode = startup.as_deref() == Some(PRIOR_WS_MODE);
    if startup.as_deref() != Some("Computed") && !prior_mode {
        out.push(refusal(
            UNQUALIFIED_DW_RESTART,
            format!("Startup Mode = {startup:?} with 2D flow areas"),
            "P5",
        ));
    }
    // The generic report already refuses finite per-cell values and unknown members by this key.
    // The 2D model read also refuses a `2D Flow Areas` group of NaN and the IC point datasets, so
    // they are refused here, by the same key, instead of surfacing as a model rejection.
    let mut members = initial_conditions_members(&bundle.h5)?;
    members.levels_admitted = admit.ic_point_levels;
    if prior_mode || members.prior_form() {
        let single_area = bundle.h5.members("Geometry/2D Flow Areas")?.0;
        let storage_rows = bundle
            .h5
            .shape("Geometry/Storage Areas/Attributes")?
            .and_then(|shape| shape.first().copied())
            .unwrap_or(0);
        let issue = prior_ws_issue(PriorWsPlan {
            prior_mode,
            prior_form: members.prior_form(),
            prior_areas: &members.prior_areas,
            areas: &single_area,
            two_d_only,
            equations: &equations,
            structures: rows(bundle, STRUCTURES)?,
            storage_areas: storage_rows,
            ic_points: members.ic_points,
            courant,
        });
        let switch = if equations == ["SWE-ELM"] {
            admitted::PRIOR_WATER_SURFACE_SWE_ELM
        } else {
            admitted::PRIOR_WATER_SURFACE_DIFFUSION_WAVE
        };
        if let Some(issue) = issue {
            out.push(refusal(PRIOR_WS_KEY, issue, "P5"));
        } else if !(switch && hecras70) {
            out.push(refusal_gated(
                PRIOR_WS_KEY,
                "Startup Mode = Prior WS: per-cell prior water surface requires its experimental \
                 opt-in",
                "P5",
                Gate::PriorWaterSurface,
            ));
        }
    }
    if members.shared_refusal().is_none()
        && let Some(detail) = members.two_d_refusal()
    {
        out.push(refusal(INITIAL_CONDITIONS, detail, "P5"));
    }
    Ok(out)
}

/// Refusal key for `Initial Conditions` content no 2D route applies (per-cell prior water
/// surface, IC points, unknown members).
pub const INITIAL_CONDITIONS: &str = fast_unsteady_bundle::capability::INITIAL_CONDITIONS_KEY;
/// Refusal key of a `Prior WS` startup outside the applied form.
pub const PRIOR_WS_KEY: &str = fast_unsteady_bundle::capability::PRIOR_WS_KEY;
const PRIOR_WS_MODE: &str = fast_unsteady_bundle::capability::PRIOR_WS_MODE;

/// What [`prior_ws_issue`] reads of a plan.
struct PriorWsPlan<'a> {
    prior_mode: bool,
    prior_form: bool,
    prior_areas: &'a [String],
    areas: &'a [String],
    two_d_only: bool,
    equations: &'a [String],
    structures: u64,
    storage_areas: u64,
    ic_points: bool,
    courant: bool,
}

/// Why a `Prior WS` startup (or a prior water surface without it) is outside the applied form,
/// or `None` inside it: a 2D-only plan with one area, no structures or storage areas, the
/// diffusion-wave or SWE-ELM equation set, and that area's prior water-surface group only.
fn prior_ws_issue(plan: PriorWsPlan<'_>) -> Option<String> {
    let equation_ok = matches!(plan.equations, [e] if e == "Diffusion Wave" || e == "SWE-ELM");
    if !plan.prior_mode {
        Some("a prior water-surface group without Startup Mode = Prior WS".into())
    } else if !plan.prior_form || plan.ic_points {
        Some(
            "Startup Mode = Prior WS without the per-area Water Surface and Face Velocity \
             datasets alone (re-run the preprocessor with the prior result HDF)"
                .into(),
        )
    } else if !plan.two_d_only
        || plan.areas.len() != 1
        || plan.structures != 0
        || plan.storage_areas != 0
        || !equation_ok
        || plan.courant
    {
        Some(
            "Startup Mode = Prior WS is applied only to one standalone 2D area (2D-only, no \
             structures or storage areas, diffusion wave or SWE-ELM, fixed step)"
                .into(),
        )
    } else if plan.prior_areas != plan.areas {
        Some(format!(
            "Startup Mode = Prior WS for areas {:?} on a plan with area {:?}",
            plan.prior_areas, plan.areas
        ))
    } else {
        None
    }
}

#[cfg(test)]
mod prior_ws_tests {
    use super::{PriorWsPlan, prior_ws_issue};

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| (*s).to_owned()).collect()
    }

    fn ok<'a>(equations: &'a [String], areas: &'a [String]) -> PriorWsPlan<'a> {
        PriorWsPlan {
            prior_mode: true,
            prior_form: true,
            prior_areas: areas,
            areas,
            two_d_only: true,
            equations,
            structures: 0,
            storage_areas: 0,
            ic_points: false,
            courant: false,
        }
    }

    #[test]
    fn prior_ws_is_applied_only_to_one_standalone_fixed_step_area() {
        let area = names(&["Perimeter 1"]);
        let two = names(&["A", "B"]);
        let dw_set = names(&["Diffusion Wave"]);
        let swe_set = names(&["SWE-ELM"]);
        let lia = names(&["SWE-LIA"]);
        let dw = || ok(&dw_set, &area);
        let swe = || ok(&swe_set, &area);
        assert_eq!(prior_ws_issue(dw()), None);
        assert_eq!(prior_ws_issue(swe()), None);
        for issue in [
            PriorWsPlan {
                prior_mode: false,
                ..dw()
            },
            PriorWsPlan {
                prior_form: false,
                ..dw()
            },
            PriorWsPlan {
                ic_points: true,
                ..dw()
            },
            PriorWsPlan {
                two_d_only: false,
                ..dw()
            },
            PriorWsPlan {
                structures: 1,
                ..swe()
            },
            PriorWsPlan {
                storage_areas: 1,
                ..dw()
            },
            PriorWsPlan {
                courant: true,
                ..dw()
            },
            PriorWsPlan {
                prior_areas: &[],
                ..dw()
            },
            ok(&dw_set, &two),
            ok(&lia, &area),
        ] {
            assert!(prior_ws_issue(issue).is_some());
        }
    }
}

/// Refusal key for a model construction error without a more specific key.
pub const MODEL_REJECTED: &str = "route.model_rejected";

/// A model-read error as a refusal. The reader's `Initial Conditions` error and the two-mesh
/// crest refusal carry their keys as a prefix and keep them; every other error is a
/// `route.model_rejected` refusal.
fn model_rejection(engine: Engine, error: String) -> Refusal {
    for (key, priority) in [
        (INITIAL_CONDITIONS, "P5"),
        (CREST_BELOW_CELLS_KEY, "P4"),
        (crate::boundary::INTERNAL_LINE_KEY, "P4"),
        (crate::bridge::KEY, "P4"),
    ] {
        if let Some(rest) = error.strip_prefix(&format!("{key}: ")) {
            return refusal(key, format!("{}: {rest}", engine.name()), priority);
        }
    }
    refusal(MODEL_REJECTED, format!("{}: {error}", engine.name()), "P4")
}

/// Refusal key for 2D infiltration outside the qualified SCS curve-number form.
pub const INFILTRATION: &str = "geometry.2d_infiltration";
/// Refusal key for the deficit-and-constant infiltration method.
pub const INFILTRATION_DEFICIT_CONSTANT: &str = "geometry.2d_infiltration_deficit_constant";
/// Refusal key for the Green-Ampt infiltration method.
pub const INFILTRATION_GREEN_AMPT: &str = "geometry.2d_infiltration_green_ampt";
/// Refusal key for a percent-impervious layer on a 2D area.
pub const PERCENT_IMPERVIOUS: &str = "geometry.2d_percent_impervious";

/// The infiltration and impervious layers of one 2D area, as stored in the bundle.
#[derive(Debug, Clone, Default)]
pub struct AreaInfiltration {
    pub area: String,
    /// Members (datasets and groups) of `Geometry/2D Flow Areas/<area>/Infiltration`, when
    /// the group exists.
    pub layer: Option<Vec<String>>,
    /// Names of the layer's `Properties` rows.
    pub properties: Vec<String>,
    /// Members of `Geometry/2D Flow Areas/<area>/Percent Impervious`, sorted, when the group
    /// exists.
    pub impervious: Option<Vec<String>>,
}

impl AreaInfiltration {
    /// The qualified curve-number form: exactly the native per-cell datasets and `Properties`,
    /// whose only row is the reset time.
    fn is_qualified_curve_number(&self) -> bool {
        use crate::infiltration::{CURVE_NUMBER_DATASETS, RESET_PROPERTY};
        let Some(members) = &self.layer else {
            return false;
        };
        let mut expected: Vec<&str> = CURVE_NUMBER_DATASETS.to_vec();
        expected.push("Properties");
        expected.sort();
        members.iter().map(String::as_str).eq(expected) && self.properties == [RESET_PROPERTY]
    }

    /// The qualified deficit-and-constant form: exactly the native per-cell datasets and no
    /// `Properties`.
    fn is_qualified_deficit_constant(&self) -> bool {
        self.layer.as_ref().is_some_and(|members| {
            members
                .iter()
                .map(String::as_str)
                .eq(crate::infiltration::DEFICIT_CONSTANT_DATASETS)
        }) && self.properties.is_empty()
    }

    /// The qualified Green-Ampt form: exactly the native per-cell datasets and no `Properties`.
    fn is_qualified_green_ampt(&self) -> bool {
        self.layer.as_ref().is_some_and(|members| {
            members
                .iter()
                .map(String::as_str)
                .eq(crate::infiltration::GREEN_AMPT_DATASETS)
        }) && self.properties.is_empty()
    }
}

/// The plan context in which infiltration is qualified (2D-only diffusion wave, one area,
/// fixed step, gridded rainfall).
#[derive(Debug, Clone, Copy)]
pub struct InfiltrationContext {
    pub two_d_only: bool,
    pub diffusion_wave: bool,
    pub areas: u64,
    pub courant: bool,
    pub rain: bool,
}

/// Read each 2D area's infiltration and impervious layers.
fn area_infiltration(h5: &H5) -> Result<Vec<AreaInfiltration>, String> {
    const ROOT: &str = "Geometry/2D Flow Areas";
    let (names, _) = h5.members(ROOT)?;
    let mut out = Vec::new();
    for area in names {
        let base = format!("{ROOT}/{area}");
        let (groups, sets) = h5.members(&base)?;
        let has = |name: &str| groups.iter().chain(&sets).any(|g| g == name);
        let mut entry = AreaInfiltration::default();
        if has("Percent Impervious") {
            let (groups, sets) = h5.members(&format!("{base}/Percent Impervious"))?;
            let mut members: Vec<_> = groups.into_iter().chain(sets).collect();
            members.sort();
            entry.impervious = Some(members);
        }
        if has("Infiltration") {
            let layer = format!("{base}/Infiltration");
            let (groups, sets) = h5.members(&layer)?;
            if sets.iter().any(|s| s == "Properties") {
                entry.properties = h5
                    .compound_strings(&format!("{layer}/Properties"), &["Name"])?
                    .into_iter()
                    .map(|row| row.into_iter().next().unwrap_or_default())
                    .collect();
            }
            let mut members: Vec<_> = groups.into_iter().chain(sets).collect();
            members.sort();
            entry.layer = Some(members);
        }
        entry.area = area;
        out.push(entry);
    }
    Ok(out)
}

/// Typed refusals for every infiltration layer outside the qualified forms: an SCS
/// curve-number layer with exactly the native per-cell datasets and the single
/// `SCS Initial Loss Reset Time` property; a percent-impervious layer only with exactly
/// its native members beside a qualified curve-number layer; on a 2D-only diffusion-wave plan
/// with one area, a fixed step and gridded rainfall. The deficit-and-constant opt-in covers
/// the same plan context, with the expected cell datasets and no percent-impervious layer.
///
/// Only with [`crate::infiltration::CN_ROUNDING_NATIVE_ENV`] on does a refusal under Courant
/// stepping carry a gate. A percent-impervious layer under Courant stepping has a refusal of
/// its own while [`admitted::RAIN_COURANT_PERCENT_IMPERVIOUS`] is off.
pub fn infiltration_refusals(
    areas: &[AreaInfiltration],
    context: &InfiltrationContext,
) -> Vec<Refusal> {
    // A value the switch does not accept reads as off here; `precheck` refuses it.
    let courant_gates = crate::infiltration::cn_rounding_native_from_env().unwrap_or(false);
    infiltration_refusals_with(areas, context, courant_gates)
}

/// [`infiltration_refusals`] with the switch already read.
fn infiltration_refusals_with(
    areas: &[AreaInfiltration],
    context: &InfiltrationContext,
    courant_gates: bool,
) -> Vec<Refusal> {
    use crate::infiltration::{
        CURVE_NUMBER_DATASETS, DEFICIT_CONSTANT_DATASETS, GREEN_AMPT_DATASETS,
        PERCENT_IMPERVIOUS_DATASETS, RESET_PROPERTY,
    };
    const COURANT_STEPPING: &str = "with Courant-controlled stepping";
    let mut out = Vec::new();
    for entry in areas {
        let area = &entry.area;
        if let Some(members) = &entry.impervious {
            let native = members
                .iter()
                .map(String::as_str)
                .eq(PERCENT_IMPERVIOUS_DATASETS);
            let issue = if !native {
                Some(format!(
                    "layer {members:?} (qualified: {PERCENT_IMPERVIOUS_DATASETS:?})"
                ))
            } else if entry.is_qualified_deficit_constant() {
                (!deficit_constant_context(context)).then(|| {
                    "beside deficit-and-constant infiltration outside the fixed-step one-area \
                     2D-only diffusion-wave rain context"
                        .into()
                })
            } else if !entry.is_qualified_curve_number() {
                Some(
                    "without a qualified curve-number or deficit-and-constant layer (qualified \
                     beside SCS curve number or deficit and constant only)"
                        .into(),
                )
            } else {
                None
            };
            if let Some(issue) = issue {
                out.push(refusal(
                    PERCENT_IMPERVIOUS,
                    format!("{area}: percent impervious {issue}"),
                    "P4",
                ));
            } else if entry.is_qualified_deficit_constant() {
                // Beside a qualified deficit-and-constant layer the layer runs through the same
                // loss routing and takes the deficit-and-constant gate in its qualified context;
                // [`admit_deficit_constant`] drops it under its switch.
                out.push(refusal_gated(
                    PERCENT_IMPERVIOUS,
                    format!(
                        "{area}: percent impervious beside deficit-and-constant infiltration \
                         requires its experimental opt-in"
                    ),
                    "P4",
                    Gate::DeficitConstant,
                ));
            } else if context.courant && !admitted::RAIN_COURANT_PERCENT_IMPERVIOUS {
                // The refusal stands with or without the rounding switch; only its gate needs it.
                let detail = format!(
                    "{area}: percent impervious with Courant-controlled stepping (not qualified)"
                );
                out.push(if courant_gates {
                    refusal_gated(PERCENT_IMPERVIOUS, detail, "P4", Gate::ImperviousCourant)
                } else {
                    refusal(PERCENT_IMPERVIOUS, detail, "P4")
                });
            }
        }
        let Some(members) = &entry.layer else {
            continue;
        };
        let has = |name: &str| members.iter().any(|m| m == name);
        let named = |words: &[&str]| members.iter().any(|m| words.iter().any(|w| m.contains(w)));
        let (key, method) = if has("Curve Number") {
            let mut expected: Vec<String> = CURVE_NUMBER_DATASETS
                .iter()
                .map(|s| s.to_string())
                .chain(["Properties".to_string()])
                .collect();
            expected.sort();
            if *members != expected || entry.properties != [RESET_PROPERTY] {
                out.push(refusal(
                    INFILTRATION,
                    format!(
                        "{area}: curve-number layer {members:?} with properties {:?} \
                         (qualified: {expected:?} with only {RESET_PROPERTY:?})",
                        entry.properties
                    ),
                    "P4",
                ));
                continue;
            }
            (INFILTRATION, "curve-number")
        } else if named(&["Deficit", "Percolation"]) {
            if *members != DEFICIT_CONSTANT_DATASETS || !entry.properties.is_empty() {
                out.push(refusal(
                    INFILTRATION_DEFICIT_CONSTANT,
                    format!(
                        "{area}: deficit-and-constant layer {members:?} (qualified: \
                         {DEFICIT_CONSTANT_DATASETS:?} with no Properties)"
                    ),
                    "P4",
                ));
                continue;
            }
            let mut blocked = refusal(
                INFILTRATION_DEFICIT_CONSTANT,
                format!(
                    "{area}: deficit-and-constant infiltration (engine rules in place; \
                     admission waits for native 7.0.2 references)"
                ),
                "P4",
            );
            // A percent-impervious layer beside it carries its own refusal (gated when native).
            if deficit_constant_context(context) {
                blocked.gate = Some(Gate::DeficitConstant);
                blocked.detail = format!(
                    "{area}: deficit-and-constant infiltration requires its experimental opt-in"
                );
            }
            out.push(blocked);
            continue;
        } else if named(&["Suction", "Conductivity", "Soil Water"]) {
            if !entry.is_qualified_green_ampt() {
                out.push(refusal(
                    INFILTRATION_GREEN_AMPT,
                    format!(
                        "{area}: Green-Ampt infiltration layer {members:?} (qualified: \
                         {GREEN_AMPT_DATASETS:?} with no Properties)"
                    ),
                    "P4",
                ));
                continue;
            }
            // The gate marks the graded context; [`admit_green_ampt`] drops the refusal there.
            let mut blocked = refusal(
                INFILTRATION_GREEN_AMPT,
                format!(
                    "{area}: Green-Ampt infiltration outside the fixed-step one-area 2D-only \
                     rain context, or beside percent impervious (not qualified)"
                ),
                "P4",
            );
            if context.two_d_only
                && context.diffusion_wave
                && context.areas == 1
                && !context.courant
                && context.rain
                && entry.impervious.is_none()
            {
                blocked.gate = Some(Gate::GreenAmpt);
                blocked.detail =
                    format!("{area}: Green-Ampt infiltration requires its experimental opt-in");
            }
            out.push(blocked);
            continue;
        } else {
            out.push(refusal(
                INFILTRATION,
                format!("{area}: unrecognized infiltration layer {members:?}"),
                "P4",
            ));
            continue;
        };
        let context_issue = if !context.two_d_only {
            Some("with 1D reaches")
        } else if !context.diffusion_wave {
            Some("outside the diffusion-wave equation set")
        } else if context.areas != 1 {
            Some("with more than one 2D flow area")
        } else if context.courant && (key != INFILTRATION || !admitted::RAIN_COURANT_CURVE_NUMBER) {
            Some(COURANT_STEPPING)
        } else if !context.rain {
            Some("without gridded rainfall")
        } else {
            None
        };
        if let Some(issue) = context_issue {
            let detail = format!("{area}: {method} infiltration {issue} (not qualified)");
            // The gate waives the curve-number refusal only when Courant stepping is the plan's
            // only issue: the rain check comes after it, so a dry plan keeps an untagged refusal.
            out.push(
                if courant_gates && key == INFILTRATION && issue == COURANT_STEPPING && context.rain
                {
                    refusal_gated(key, detail, "P4", Gate::InfiltrationCourant)
                } else {
                    refusal(key, detail, "P4")
                },
            );
        }
    }
    out
}

/// The plan context in which a qualified deficit-and-constant layer (with or without a native
/// percent-impervious layer beside it) takes [`Gate::DeficitConstant`]: 2D-only diffusion wave,
/// one area, a fixed step and gridded rainfall.
fn deficit_constant_context(context: &InfiltrationContext) -> bool {
    context.two_d_only
        && context.diffusion_wave
        && context.areas == 1
        && !context.courant
        && context.rain
}

/// Only the equation-set refusal is experimental. Malformed layers and missing rain
/// must still refuse, even with every opt-in enabled.
fn tag_swe_curve_number(
    areas: &[AreaInfiltration],
    context: &InfiltrationContext,
    losses: &mut [Refusal],
) {
    let rain = context.two_d_only && context.areas == 1 && context.rain;
    let fixed_step_rain = rain && !context.courant;
    if rain
        && matches!(areas, [area] if area.is_qualified_curve_number())
        && let [loss] = losses
        && loss.key == INFILTRATION
    {
        loss.gate = Some(Gate::SweCurveNumber);
        loss.detail = format!(
            "{} SWE-ELM curve-number infiltration requires its experimental opt-in",
            if context.courant {
                "Courant-stepped"
            } else {
                "fixed-step"
            }
        );
    }
    // A qualified Green-Ampt layer without percent impervious takes its own gate under SWE-ELM, as
    // on the diffusion-wave route; `admitted::GREEN_AMPT_SWE_ELM` drops it on a 7.0 plan (L2).
    if fixed_step_rain
        && let [area] = areas
        && area.is_qualified_green_ampt()
        && area.impervious.is_none()
        && let [loss] = losses
        && loss.key == INFILTRATION_GREEN_AMPT
    {
        loss.gate = Some(Gate::GreenAmpt);
        loss.detail = format!(
            "{}: fixed-step SWE-ELM Green-Ampt infiltration requires its experimental opt-in",
            area.area
        );
    }
    // A qualified deficit-and-constant layer, with or without a native percent-impervious
    // layer, runs through the same loss routing as on the diffusion-wave route; under SWE-ELM it
    // takes the deficit-and-constant gate, which `admitted::DEFICIT_CONSTANT_SWE_ELM` and
    // `admitted::DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_SWE_ELM` drop on a 7.0 plan (L2).
    if fixed_step_rain
        && let [area] = areas
        && area.is_qualified_deficit_constant()
        && area.impervious.as_ref().is_none_or(|members| {
            members
                .iter()
                .map(String::as_str)
                .eq(crate::infiltration::PERCENT_IMPERVIOUS_DATASETS)
        })
        && losses
            .iter()
            .all(|loss| loss.key == INFILTRATION_DEFICIT_CONSTANT || loss.key == PERCENT_IMPERVIOUS)
    {
        for loss in losses.iter_mut() {
            loss.gate = Some(Gate::DeficitConstant);
            loss.detail = if loss.key == PERCENT_IMPERVIOUS {
                format!(
                    "{}: percent impervious beside fixed-step SWE-ELM deficit-and-constant \
                     infiltration requires its experimental opt-in",
                    area.area
                )
            } else {
                format!(
                    "{}: fixed-step SWE-ELM deficit-and-constant infiltration requires its \
                     experimental opt-in",
                    area.area
                )
            };
        }
    }
}

/// Refusals for a curve-number run under Courant stepping that lasts as long as the layer's
/// `SCS Initial Loss Reset Time` or longer, so a dry cell can reset its initial loss, while
/// [`admitted::RAIN_COURANT_CURVE_NUMBER_RESET`] is off. Tagged [`Gate::InfiltrationCourant`].
/// Nothing is read while [`admitted::RAIN_COURANT_CURVE_NUMBER`] is off: [`infiltration_refusals`]
/// then refuses every such plan already. A run or reset time that cannot be read refuses.
fn courant_reset_refusals(
    bundle: &Bundle,
    areas: &[AreaInfiltration],
    context: &InfiltrationContext,
) -> Result<Vec<Refusal>, String> {
    let switches = (
        admitted::RAIN_COURANT_CURVE_NUMBER,
        admitted::RAIN_COURANT_CURVE_NUMBER_RESET,
    );
    if !courant_reset_applies(context, switches) {
        return Ok(Vec::new());
    }
    Ok(areas
        .iter()
        .filter(|entry| entry.is_qualified_curve_number())
        .filter_map(|entry| layer_reset_refusal(bundle, entry))
        .collect())
}

/// [`courant_reset_refusal`] for one curve-number layer and the plan's simulation window.
fn layer_reset_refusal(bundle: &Bundle, entry: &AreaInfiltration) -> Option<Refusal> {
    let plan = &bundle.summary.plan;
    let run_seconds = match (
        fast_unsteady_results::time::parse_datetime(&plan.simulation_start),
        fast_unsteady_results::time::parse_datetime(&plan.simulation_end),
    ) {
        (Ok(start), Ok(end)) => (end - start) as f64,
        _ => f64::INFINITY,
    };
    let layer = format!("Geometry/2D Flow Areas/{}/Infiltration", entry.area);
    let reset_seconds = crate::infiltration::reset_hours(&bundle.h5, &layer)
        .map_or(0.0, |hours| f64::from(hours) * 3600.0);
    courant_reset_refusal(&entry.area, run_seconds, reset_seconds)
}

/// Whether a curve-number layer runs by default on this SWE-ELM plan
/// ([`admitted::SWE_RAIN_COURANT_CURVE_NUMBER`]): inside [`SWE_QUALIFIED_FORM`] with gridded
/// rainfall, the qualified layer without percent impervious, and a run shorter than the layer's
/// reset time, which no SWE-ELM reference reaches.
fn swe_courant_curve_number(
    bundle: &Bundle,
    scope: &RainCourantScope,
    layers: &[AreaInfiltration],
) -> Result<bool, String> {
    let [area] = layers else {
        return Ok(false);
    };
    Ok(admitted::SWE_RAIN_COURANT_CURVE_NUMBER
        && (scope.swe && scope.rain && scope.courant && scope.gap().is_none())
        && area.is_qualified_curve_number()
        && area.impervious.is_none()
        && layer_reset_refusal(bundle, area).is_none())
}

/// [`swe_courant_curve_number`] for the SWE-ELM driver, which checks its own preconditions.
pub(crate) fn swe_courant_curve_number_admitted(bundle: &Bundle) -> Result<bool, String> {
    swe_courant_curve_number(
        bundle,
        &plan_scope(bundle)?,
        &area_infiltration(&bundle.h5)?,
    )
}

/// Whether [`courant_reset_refusals`] has anything to check: a curve-number plan whose only
/// other infiltration context is qualified, under Courant stepping, with the curve-number
/// switch on and the reset switch off (`switches` = `(curve number, reset)`).
fn courant_reset_applies(
    context: &InfiltrationContext,
    (curve_number, reset): (bool, bool),
) -> bool {
    curve_number
        && !reset
        && context.courant
        && context.rain
        && context.two_d_only
        && context.diffusion_wave
        && context.areas == 1
}

/// The reset refusal for one area: a run as long as the reset time or longer can reset a dry
/// cell (the native trigger is the strict `dry + dt > reset`). A time that is not finite refuses.
fn courant_reset_refusal(area: &str, run_seconds: f64, reset_seconds: f64) -> Option<Refusal> {
    // An infinite reset time (the layer's no-data value under the assumption switch) is never
    // reached by a finite run.
    let unreached = run_seconds.is_finite()
        && !reset_seconds.is_nan()
        && reset_seconds > 0.0
        && run_seconds < reset_seconds;
    (!unreached).then(|| {
        refusal_gated(
            INFILTRATION,
            format!(
                "{area}: curve-number infiltration with Courant-controlled stepping over a run of \
                 {run_seconds} s, as long as the {reset_seconds} s initial-loss reset time or \
                 longer (not qualified)"
            ),
            "P4",
            Gate::InfiltrationCourant,
        )
    })
}

/// Refusal key for Courant-controlled 2D stepping until it is qualified.
pub const UNQUALIFIED_ADAPTIVE: &str = "plan.2d_adaptive_time_step";
/// Run-time stop key for a Courant step of 0.288 s or less. The rule that decides which steps
/// write an output row is confirmed by HEC-RAS results only at the steps those runs take, and no
/// HEC-RAS run held has a step this short, so `solve` stops before the first one unless this key
/// is given, and then marks the run unqualified. It is not a gate, and the
/// [`UNQUALIFIED_ADAPTIVE`] opt-in does not waive it.
pub const UNQUALIFIED_SHORT_STEP: &str = "plan.2d_adaptive_time_step.short_step";

/// The key and detail of a run-time stop in a `solve` error: a plan `capabilities` admits whose
/// run reached a state no HEC-RAS run has confirmed. Other errors return `None`.
pub fn run_time_stop(error: &str) -> Option<(&'static str, &str)> {
    [UNQUALIFIED_SHORT_STEP].into_iter().find_map(|key| {
        let detail = error.strip_prefix(key)?.strip_prefix(": ")?;
        Some((key, detail))
    })
}

/// Refusal key for Courant bounds that HEC-RAS 7.0.2 did not run
/// ([`crate::adaptive::HALF_MAX_MESSAGE`]). No opt-in waives it: HEC-RAS 7.0.2 computed nothing
/// for such a plan, so no result exists to compare against.
pub const COURANT_BOUNDS: &str = "plan.2d_adaptive_time_step.courant_bounds";

/// The refusal for Courant bounds that fail our assumed check, or `None` when the check passes
/// ([`NativeCourantControls::passes_half_max_check`]). The detail prints the bounds as
/// single-precision values.
fn courant_bounds_refusal(controls: NativeCourantControls) -> Option<Refusal> {
    (!controls.passes_half_max_check()).then(|| {
        refusal(
            COURANT_BOUNDS,
            format!(
                "Min Courant {} is not below half of Max Courant {}; HEC-RAS 7.0.2 computed \
                 nothing for such a plan: \"{}\"",
                controls.minimum as f32,
                controls.maximum as f32,
                crate::adaptive::HALF_MAX_MESSAGE
            ),
            "out of scope",
        )
    })
}

/// Whether this plan's Courant run takes the native acceptance rules
/// ([`crate::adaptive::courant_accept_native`]).
pub fn courant_accept_native(bundle: &Bundle) -> Result<bool, String> {
    let same_mesh =
        NativeCourantControls::read(&bundle.h5)?.is_some() && crate::same_mesh::present(bundle)?;
    crate::adaptive::courant_accept_native(same_mesh)
}

/// The refusals for the Courant acceptance switch
/// ([`crate::adaptive::COURANT_ACCEPT_NATIVE_ENV`]) set together with a Courant assumption switch
/// of [`crate::assumed_rules`]. Both change the Courant stepping and no test covers them together,
/// so each pair refuses under a key that names both switches. It covers every 2D plan, and no
/// opt-in waives it. The two rain switches are not Courant switches.
fn courant_switch_refusals(
    accept_native: bool,
    rules: crate::assumed_rules::AssumedRules,
) -> Vec<Refusal> {
    use crate::assumed_rules::{COURANT_VELOCITY_ENV, LADDER_EDGES_ENV, STEP_FROM_HOURS_ENV};
    [
        (
            rules.courant_velocity,
            COURANT_VELOCITY_ENV,
            "switch_conflict.FAST_UNSTEADY_COURANT_ACCEPT_NATIVE+FAST_UNSTEADY_2D_COURANT_FACE_VELOCITY",
        ),
        (
            rules.step_from_hours,
            STEP_FROM_HOURS_ENV,
            "switch_conflict.FAST_UNSTEADY_COURANT_ACCEPT_NATIVE+FAST_UNSTEADY_2D_COURANT_STEP_FROM_HOURS",
        ),
        (
            rules.ladder_edges,
            LADDER_EDGES_ENV,
            "switch_conflict.FAST_UNSTEADY_COURANT_ACCEPT_NATIVE+FAST_UNSTEADY_2D_COURANT_LADDER_EDGES",
        ),
    ]
    .into_iter()
    .filter(|(on, ..)| accept_native && *on)
    .map(|(_, other, key)| {
        refusal(
            key,
            format!(
                "{}=1 (the default on a Courant plan with a same-mesh connection) and {other}=1 \
                 both change the 2D Courant stepping and are not tested together; set one to 0",
                crate::adaptive::COURANT_ACCEPT_NATIVE_ENV
            ),
            "out of scope",
        )
    })
    .collect()
}

/// Opt-in key that admits a non-default 1D-2D weir submergence decay exponent on a plan whose
/// structures [`weir_decay_connections`] accepts. Every weir law those connections can reach
/// raises its submergence factor to the exponent: the two-mesh crest, the same-mesh weir and a
/// breach opening. A storage-area pool crest and its sluice gates run only in free flow, where
/// there is no factor. Graded on BaldEagle p18 with the exponent at 3 against HEC-RAS 7.0.2.
pub const UNQUALIFIED_WEIR_DECAY: &str = "plan.weir_submergence_decay_exponent";

/// The structure rows of a plan [`UNQUALIFIED_WEIR_DECAY`] can admit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeirDecayConnections {
    /// Every row is a connection between 2D flow areas with `Use 2D for Overflow = 1`.
    Mesh,
    /// The rows also hold one or more storage-area-to-2D connections. Only the level-pool
    /// coupling honours the exponent on those, so the plan is admitted only when its build
    /// takes that path.
    WithPool,
}

/// Which connections a 2D-only diffusion-wave plan with at least one structure row holds, when
/// every row is a connection [`WeirDecayConnections`] describes; `None` otherwise.
pub fn weir_decay_connections(bundle: &Bundle) -> Result<Option<WeirDecayConnections>, String> {
    let parameters = &bundle.summary.plan_parameters;
    let mut equations = texts(parameters.get("2D Equation Set"));
    equations.dedup();
    if parameters.get("2D Only").and_then(Value::as_text) != Some("True")
        || equations != ["Diffusion Wave"]
        || rows(bundle, STRUCTURES)? == 0
    {
        return Ok(None);
    }
    let fields = bundle
        .h5
        .compound_strings(STRUCTURES, &["Type", "US Type", "DS Type"])?;
    let overflow = bundle
        .h5
        .compound_number(STRUCTURES, "Use 2D for Overflow")
        .ok();
    Ok(classify_weir_decay_rows(&fields, overflow.as_deref()))
}

/// The structure-table half of [`weir_decay_connections`]: `fields` holds each row's `Type`,
/// `US Type` and `DS Type`, `overflow` its `Use 2D for Overflow` column.
fn classify_weir_decay_rows(
    fields: &[Vec<String>],
    overflow: Option<&[f64]>,
) -> Option<WeirDecayConnections> {
    let overflow = overflow.filter(|overflow| overflow.len() == fields.len())?;
    let mut pool = false;
    for (row, &through_mesh) in fields.iter().zip(overflow) {
        let row = row.iter().map(String::as_str);
        if row.clone().eq(["Connection", "2D", "2D"]) && through_mesh == 1.0 {
            continue;
        }
        if row.eq(["Connection", "SA", "2D"]) {
            pool = true;
            continue;
        }
        return None;
    }
    match (fields.is_empty(), pool) {
        (true, _) => None,
        (false, false) => Some(WeirDecayConnections::Mesh),
        (false, true) => Some(WeirDecayConnections::WithPool),
    }
}

#[cfg(test)]
mod weir_decay_tests {
    use super::{WeirDecayConnections, classify_weir_decay_rows};

    #[test]
    fn every_structure_must_be_a_mesh_overflow_or_storage_to_2d_connection() {
        let row = |parts: [&str; 3]| parts.map(str::to_owned).to_vec();
        let mesh = row(["Connection", "2D", "2D"]);
        let pool = row(["Connection", "SA", "2D"]);
        let two = [mesh.clone(), mesh.clone()];
        assert_eq!(
            classify_weir_decay_rows(&two, Some(&[1.0, 1.0])),
            Some(WeirDecayConnections::Mesh)
        );
        assert_eq!(
            classify_weir_decay_rows(&[mesh.clone(), pool.clone()], Some(&[1.0, 0.0])),
            Some(WeirDecayConnections::WithPool)
        );
        assert_eq!(
            classify_weir_decay_rows(std::slice::from_ref(&pool), Some(&[0.0])),
            Some(WeirDecayConnections::WithPool)
        );
        // One weir-equation 2D connection, a missing column or no structure at all.
        assert_eq!(classify_weir_decay_rows(&two, Some(&[1.0, 0.0])), None);
        assert_eq!(classify_weir_decay_rows(&two, Some(&[1.0])), None);
        assert_eq!(classify_weir_decay_rows(&two, None), None);
        assert_eq!(classify_weir_decay_rows(&[], Some(&[])), None);
        for other in [["Connection", "2D", "SA"], ["Lateral", "XS", "2D"]] {
            let fields = [mesh.clone(), row(other)];
            assert_eq!(
                classify_weir_decay_rows(&fields, Some(&[1.0, 1.0])),
                None,
                "{other:?}"
            );
        }
    }
}

/// Precheck key for a 2D start other than computed initial conditions.
pub const UNQUALIFIED_DW_RESTART: &str = "ic.2d_startup_mode";
/// Refusal key for 2D gridded rainfall until it is qualified.
pub const UNQUALIFIED_RAIN: &str = "event.2d_rainfall";
/// Experimental 7.0 diffusion-wave breach of a storage-to-2D, same-mesh or two-mesh connection.
pub const UNQUALIFIED_BREACH: &str = crate::breach::CAPABILITY_KEY;

/// What [`fixed_step_gap`] reads of a plan.
#[derive(Debug, Clone, Copy)]
struct FixedStepPlan<'a> {
    two_d_only: bool,
    ruleset: Option<RuleSet>,
    us_customary: bool,
    equations: &'a [String],
    areas: u64,
    courant: bool,
    precipitation: bool,
    bridges: bool,
    computed_start: bool,
}

/// Why an active breach, or a same-mesh connection without gates, needs its opt-in, or `None` for
/// the plan form in which both run without it (a connection in more forms, see
/// [`connection_plan_gap`]): a fixed-step HEC-RAS 7.0 plan in US Customary units with one diffusion-wave area, no 1D reach,
/// no precipitation, no 2D bridge and a computed start. With one 2D area the breach is of a
/// connection inside the area or from the storage area into it; the model read refuses any other
/// record. The form of the connection itself keeps its own admission ([`crate::same_mesh`]).
fn fixed_step_gap(plan: FixedStepPlan) -> Option<&'static str> {
    if !plan.two_d_only {
        Some("with 1D elements")
    } else if plan.ruleset != Some(RuleSet::Hecras70) {
        Some("outside the HEC-RAS 7.0 rule set")
    } else if !plan.us_customary {
        Some("outside US Customary units")
    } else if plan.equations != ["Diffusion Wave"] {
        Some("outside the diffusion-wave equation set")
    } else if plan.areas != 1 {
        Some("with more than one 2D flow area")
    } else if plan.courant {
        Some("with Courant-controlled steps")
    } else if plan.precipitation {
        Some("with precipitation")
    } else if plan.bridges {
        Some("beside a 2D bridge")
    } else if !plan.computed_start {
        Some("from a start other than computed initial conditions")
    } else {
        None
    }
}

/// Whether the plan has an active breach that runs without `plan.breach` on the CPU solvers
/// ([`fixed_step_gap`]; docs/2d-breach.md). The caller excludes the GPU solvers.
pub fn breach_by_default(bundle: &Bundle) -> Result<bool, String> {
    Ok(crate::breach::present(bundle)? && breach_plan_gap(bundle)?.is_none())
}

/// Whether a same-mesh connection without gates was compared with HEC-RAS in this rain: one
/// precipitation input, gridded rain (`gridded`) without a loss layer, or area precipitation
/// hydrographs (`record`) without one or with the qualified curve-number layer, which may have a
/// percent-impervious layer beside it.
fn connection_rain_compared(gridded: bool, record: bool, areas: &[AreaInfiltration]) -> bool {
    gridded != record
        && areas.iter().all(|a| {
            (a.layer.is_none() && a.impervious.is_none())
                || (record && a.is_qualified_curve_number())
        })
}

/// Why a breach needs its opt-in in the plan of `bundle`, or `None` ([`fixed_step_gap`]).
fn breach_plan_gap(bundle: &Bundle) -> Result<Option<&'static str>, String> {
    let courant = NativeCourantControls::read(&bundle.h5)?.is_some();
    plan_gap(bundle, courant, precipitation_input(bundle)?)
}

/// Why a same-mesh connection without gates needs its opt-in in the plan of `bundle`, or `None`.
/// Beyond the form of a breach ([`fixed_step_gap`]) it was compared with one precipitation input
/// ([`connection_rain_compared`]): gridded rain on fixed steps, or area precipitation
/// hydrographs, whose own opt-in stays, on fixed and Courant steps; and with Courant steps from
/// the start of the run, not after an initial-condition ramp-up (`ramp`).
pub(crate) fn connection_plan_gap(
    bundle: &Bundle,
    ramp: bool,
) -> Result<Option<&'static str>, String> {
    let courant = NativeCourantControls::read(&bundle.h5)?.is_some();
    let gridded = has_gridded_rain(bundle)?;
    let record = fast_unsteady_bundle::precipitation_hydrograph::present(bundle)?;
    let rain = precipitation_input(bundle)?;
    let compared =
        !rain || connection_rain_compared(gridded, record, &area_infiltration(&bundle.h5)?);
    Ok(plan_gap(bundle, false, !compared)?.or(courant_connection_gap(courant, ramp, gridded)))
}

/// The Courant plans in which no same-mesh connection without gates was compared with HEC-RAS.
fn courant_connection_gap(courant: bool, ramp: bool, gridded: bool) -> Option<&'static str> {
    if courant && ramp {
        Some("under Courant-controlled steps after an initial-condition ramp-up")
    } else if courant && gridded {
        Some("under Courant-controlled steps with gridded rain")
    } else {
        None
    }
}

/// [`fixed_step_gap`] of the plan in `bundle`, with the steps and the rain the caller counts.
fn plan_gap(
    bundle: &Bundle,
    courant: bool,
    precipitation: bool,
) -> Result<Option<&'static str>, String> {
    let parameters = &bundle.summary.plan_parameters;
    Ok(fixed_step_gap(FixedStepPlan {
        two_d_only: parameters.get("2D Only").and_then(Value::as_text) == Some("True"),
        ruleset: bundle.summary.ruleset,
        us_customary: UnitSystem::of(&bundle.summary.units_system) == Some(UnitSystem::UsCustomary),
        equations: &texts(parameters.get("2D Equation Set")),
        areas: rows(bundle, AREAS)?,
        courant,
        precipitation,
        bridges: !crate::bridge::refusal_details(bundle)?.is_empty(),
        computed_start: bundle
            .h5
            .attrs("Event Conditions/Unsteady/Initial Conditions")?
            .get("Startup Mode")
            .and_then(Value::as_text)
            == Some("Computed"),
    }))
}
/// Refusal key for a 2D normal-depth line in a plan that holds a `Precipitation` group without
/// gridded rain. The line's written stage rule follows the group, not the rain; no HEC-RAS run
/// confirms that case, so it has no opt-in.
pub const NORMAL_DEPTH_UNGRIDDED_RAIN: &str = "event.2d_rainfall.normal_depth_without_gridded_rain";

/// Whether the plan has a normal-depth line on a 2D flow area (a reach boundary has no
/// `2D Flow Area` attribute).
fn has_2d_normal_depth_line(h5: &H5) -> Result<bool, String> {
    const GROUP: &str = "Event Conditions/Unsteady/Boundary Conditions/Normal Depths";
    if !h5.exists(GROUP)? {
        return Ok(false);
    }
    let (_, datasets) = h5.members(GROUP)?;
    for dataset in datasets {
        if h5
            .attrs(&format!("{GROUP}/{dataset}"))?
            .contains_key("2D Flow Area")
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the plan holds an active `Precipitation` group (`Mode != "None"`) without gridded
/// rain (`gridded_rain` is [`has_gridded_rain`]) beside a 2D normal-depth line.
fn normal_depth_under_ungridded_rain(h5: &H5, gridded_rain: bool) -> Result<bool, String> {
    Ok(!gridded_rain
        && crate::precipitation::has_active_group(h5)?
        && has_2d_normal_depth_line(h5)?)
}

/// Opt-in solve limit for diffusion-wave steps (see [`crate::dw::StepControls`]). It changes how
/// a plan is solved and waives no refusal. Static-confirmed, ungraded.
pub const UNQUALIFIED_ITERATION_CAP: &str = "native_iteration_cap";
/// Opt-in structure seeds for diffusion-wave local re-solve grids (see
/// [`crate::dw::StepControls`]). It changes how a plan is solved and waives no refusal.
/// Static-confirmed, ungraded.
pub const UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS: &str = "dw.native_partial_structure_seeds";
/// Opt-in key for the experimental VRAM-resident diffusion-wave backend
/// (`--solver gpu-amg-vram`). It waives no refusal: without it that solver value is refused
/// (`solver.vram_resident_unavailable`), and with it the resident driver still admits only
/// qualifying standalone forms. Unqualified: no accuracy tier is claimed.
pub const UNQUALIFIED_GPU_DW_VRAM: &str = "solver.gpu_dw_vram";

/// Refusal key of a plan, build or request the VRAM-resident path does not take.
pub const VRAM_RESIDENT_UNAVAILABLE: &str = "solver.vram_resident_unavailable";
/// Opt-in key of the stricter volume test of a diffusion-wave step, which
/// [`crate::dw::STRICT_VOLUME_ENV`] asks for: its dry cells count too. It waives no refusal. The
/// test changes results, so the variable alone is refused, and a run with both records the key.
pub const UNQUALIFIED_STRICT_VOLUME: &str = "solver.strict_volume";
/// The refusal key of a plan or a setting that [`probe`] cannot take steps of.
pub const PROBE_ROUTE_KEY: &str = "run.probe_unsupported";
/// The keys that open an error of [`refuse_diagnostics`] or [`probe`].
pub const DIAGNOSTIC_KEYS: [&str; 6] = [
    crate::dw_substep::KEY,
    UNQUALIFIED_STRICT_VOLUME,
    crate::volume_balance::VOLUME_BALANCE_KEY,
    crate::step_stats::PROBE_SETTING_KEY,
    PROBE_ROUTE_KEY,
    crate::bench_window::STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY,
];
/// Opt-in for unqualified GPU SWE pressure solves. The hybrid solver keeps
/// the existing physics on the host, including FD lateral exchange. The resident
/// solver additionally checks its single-area and plugin requirements.
pub const UNQUALIFIED_GPU_SWE: &str = "solver.gpu_swe";
/// Experimental CPU AMG pressure solves on standalone SWE-ELM only.
pub const UNQUALIFIED_AMG_SWE: &str = "solver.amg_swe_elm";
/// The environment switch that is the same opt-in as [`UNQUALIFIED_GPU_SWE`].
pub const GPU_SWE_ENV: &str = "FAST_UNSTEADY_GPU_SWE";

/// Whether `FAST_UNSTEADY_GPU_SWE=1` opts in to GPU SWE.
pub fn gpu_swe_env() -> bool {
    std::env::var(GPU_SWE_ENV).is_ok_and(|v| v.trim() == "1")
}
/// Marks a run that an opt-in slab checkpoint (`model::slab`: a slab started from or ended at
/// a state file, or a state injected mid-run) altered.
pub const UNQUALIFIED_SLAB_CHECKPOINT: &str = "run.slab_checkpoint";

/// The setting that makes this process's diffusion-wave run a slab or replaces its state on the
/// way, when one is set: such a run needs [`UNQUALIFIED_SLAB_CHECKPOINT`]. A state dump alone
/// changes nothing and is not one.
pub fn slab_setting_from_env() -> Result<Option<&'static str>, String> {
    let checkpoints = crate::model::slab::Checkpoints::from_env()?;
    Ok(if checkpoints.slab.is_some() {
        Some(crate::model::slab::STATE_OUT_ENV)
    } else {
        (!checkpoints.inject.is_empty()).then_some(crate::model::slab::INJECT_ENV)
    })
}
/// Refusal key for "2D Advanced Convergence" turned on.
pub const ADVANCED_CONVERGENCE: &str = "plan.2d_advanced_convergence";

/// Whether the plan carries enabled gridded precipitation.
pub(crate) fn has_gridded_rain(bundle: &Bundle) -> Result<bool, String> {
    const PRECIP: &str = "Event Conditions/Meteorology/Precipitation";
    if !bundle.h5.exists(PRECIP)? {
        return Ok(false);
    }
    Ok(bundle
        .h5
        .attrs(PRECIP)?
        .get("Mode")
        .and_then(Value::as_text)
        == Some("Gridded"))
}

/// Whether the plan holds any active precipitation input: an active `Precipitation` group
/// (`Mode != "None"`) or an area precipitation record.
pub(crate) fn precipitation_input(bundle: &Bundle) -> Result<bool, String> {
    Ok(crate::precipitation::has_active_group(&bundle.h5)?
        || fast_unsteady_bundle::precipitation_hydrograph::present(bundle)?)
}

/// Whether a plan with no precipitation input runs as if `layer` were not there. HEC-RAS 7.0.2
/// computes no loss from a curve-number layer in such a plan and writes no loss series, and the
/// engine never reads it without rain (`Model::read_with_options`). The same holds for a
/// percent-impervious layer with no loss layer beside it.
fn inert_without_precipitation(
    layer: &AreaInfiltration,
    context: &InfiltrationContext,
    equations: &[String],
    ruleset: Option<RuleSet>,
) -> bool {
    curve_number_without_precipitation_admitted(layer, context, equations, ruleset)
        || impervious_without_loss_admitted(layer, context, equations, ruleset)
}

/// Whether [`admitted::CURVE_NUMBER_WITHOUT_PRECIPITATION`] leaves `layer` out of the loss
/// checks of a plan without precipitation input: a qualified SCS curve-number layer, with no
/// percent-impervious layer or one with exactly its native members, in a 2D-only plan with one
/// diffusion-wave area (or, under the HEC-RAS 7.0 rule set, one SWE-ELM area), on a fixed or a
/// Courant step. The caller has established that the plan has no precipitation input.
fn curve_number_without_precipitation_admitted(
    layer: &AreaInfiltration,
    context: &InfiltrationContext,
    equations: &[String],
    ruleset: Option<RuleSet>,
) -> bool {
    admitted::CURVE_NUMBER_WITHOUT_PRECIPITATION
        && layer.is_qualified_curve_number()
        && layer.impervious.as_ref().is_none_or(|members| {
            members
                .iter()
                .map(String::as_str)
                .eq(crate::infiltration::PERCENT_IMPERVIOUS_DATASETS)
        })
        && context.two_d_only
        && context.areas == 1
        && !context.rain
        && match ruleset {
            Some(RuleSet::Hecras70) => {
                matches!(equations, [e] if e == "Diffusion Wave" || e == "SWE-ELM")
            }
            // Graded against HEC-RAS 6.6 on BaldEagle p03 (docs/rulesets.md).
            Some(RuleSet::Hecras66) => matches!(equations, [e] if e == "Diffusion Wave"),
            None => false,
        }
}

/// Whether [`admitted::IMPERVIOUS_WITHOUT_LOSS_OR_PRECIPITATION`] leaves `layer` out of the loss
/// checks of a plan without precipitation input: a percent-impervious layer of exactly its native
/// members and no infiltration layer in that area, in a 2D-only plan with one diffusion-wave area
/// (or, under the HEC-RAS 7.0 rule set, one SWE-ELM area), on a fixed or a Courant step. The
/// caller has established that the plan has no precipitation input.
fn impervious_without_loss_admitted(
    layer: &AreaInfiltration,
    context: &InfiltrationContext,
    equations: &[String],
    ruleset: Option<RuleSet>,
) -> bool {
    admitted::IMPERVIOUS_WITHOUT_LOSS_OR_PRECIPITATION
        && layer.layer.is_none()
        && layer.impervious.as_ref().is_some_and(|members| {
            members
                .iter()
                .map(String::as_str)
                .eq(crate::infiltration::PERCENT_IMPERVIOUS_DATASETS)
        })
        && context.two_d_only
        && context.areas == 1
        && !context.rain
        && match ruleset {
            Some(RuleSet::Hecras70) => {
                matches!(equations, [e] if e == "Diffusion Wave" || e == "SWE-ELM")
            }
            // Graded against HEC-RAS 6.6 on Chippewa_2D p02 (docs/2d-infiltration.md).
            Some(RuleSet::Hecras66) => matches!(equations, [e] if e == "Diffusion Wave"),
            None => false,
        }
}

/// The plan scope in which gridded rainfall and Courant-controlled stepping can be admitted by
/// default (qualified against HEC-RAS 7.0.2 on HEC example projects; see
/// `docs/2d-rain-adaptive.md`). Everything outside it keeps the typed refusals.
pub const QUALIFIED_FORM: &str = "qualified only on HEC-RAS 7.0 and 6.6 2D-only diffusion-wave plans with one 2D area, no structures other than qualified same-mesh connections, and no storage areas";

/// The SWE-ELM part of the default scope: Courant-controlled stepping of one standalone SWE-ELM
/// area, with or without gridded rainfall (`plan.2d_adaptive_time_step` in `docs/known-gaps.md`).
pub const SWE_QUALIFIED_FORM: &str = "qualified only on HEC-RAS 7.0 2D-only SWE-ELM plans under Courant stepping with one 2D area, no structures and no storage areas";

/// Default admission of each form inside [`QUALIFIED_FORM`]. A form set to `false` keeps its
/// refusal; `--allow-unqualified-feature` still admits it for qualification runs.
pub mod admitted {
    /// Gridded rainfall on a fixed step, no infiltration layer.
    pub const RAIN: bool = true;
    /// Courant-controlled stepping without rainfall.
    pub const COURANT: bool = true;
    /// The qualified SCS curve-number layer, alone or beside the native percent-impervious
    /// layer, in a plan with no precipitation input of any kind (2D-only, one diffusion-wave or
    /// SWE-ELM area, HEC-RAS 7.0 rule set, fixed or Courant step). HEC-RAS 7.0.2 computes no
    /// loss from the layers and writes no loss series: on derived BaldEagle p03 (one core) all
    /// 144 result datasets are bitwise between the native with both layers and the native
    /// without them. The engine never reads the layers without rain. See
    /// docs/2d-infiltration.md ("Curve number without precipitation").
    pub const CURVE_NUMBER_WITHOUT_PRECIPITATION: bool = true;
    /// The native percent-impervious layer with no infiltration layer beside it, in a plan with
    /// no precipitation input of any kind (the scope of [`CURVE_NUMBER_WITHOUT_PRECIPITATION`]).
    /// Without a loss layer and without rain the layer has nothing to act on: on Millstone River
    /// at Blackwells Mills p08 (SWE-ELM, one core, the first 0.5 h) all 164 result datasets are
    /// bitwise between the HEC-RAS 7.0.2 native with the layer and the native without it. Under
    /// the 6.6 rule set the diffusion-wave form only: on Chippewa_2D p02 (one core, 4 h) all 84
    /// result datasets on a fixed step and all 123 on Courant steps are bitwise between the two
    /// HEC-RAS 6.6 natives. The engine never reads the layer without rain. See
    /// docs/2d-infiltration.md ("Percent impervious without a loss layer").
    pub const IMPERVIOUS_WITHOUT_LOSS_OR_PRECIPITATION: bool = true;
    /// Gridded rainfall with Courant-controlled stepping, no infiltration layer.
    pub const RAIN_COURANT: bool = true;
    /// Gridded rainfall on a fixed step with the qualified SCS curve-number layer
    /// ([`super::infiltration_refusals`] guards the layer itself).
    pub const RAIN_CURVE_NUMBER: bool = true;
    /// Gridded rainfall with Courant-controlled stepping and the qualified SCS curve-number
    /// layer. The engine never repeats a Courant step (assumption, checked against HEC-RAS 7.0.2
    /// results), so the loss state advances once per accepted step exactly as on a fixed step.
    /// On: the Chippewa_2D p02 curve-number Courant reference (Courant 1.5 / 0.45, 4 h) is L2
    /// against its one-core HEC-RAS 7.0.2 native with water surface, flow and the three
    /// cumulative loss series bitwise ([`RAIN_COURANT_CURVE_NUMBER_EVIDENCE`]). A run that
    /// reaches the reset time and a percent-impervious layer keep their own switches.
    ///
    /// [`RAIN_COURANT_CURVE_NUMBER_EVIDENCE`]: super::RAIN_COURANT_CURVE_NUMBER_EVIDENCE
    pub const RAIN_COURANT_CURVE_NUMBER: bool = true;
    /// [`RAIN_COURANT_CURVE_NUMBER`] for a run as long as the layer's SCS initial-loss reset
    /// time or longer, where a dry cell can reset under a variable step. Requires
    /// [`RAIN_COURANT_CURVE_NUMBER`]. On: stock BaldEagle p06 (120 h run, 24 h reset, Courant
    /// stepping) and a derived Chippewa_2D p02 whose 0.5 h reset falls between its two bursts
    /// are L2 against their one-core HEC-RAS 7.0.2 natives, with the infiltration series bitwise
    /// (docs/2d-infiltration.md, "Courant stepping").
    pub const RAIN_COURANT_CURVE_NUMBER_RESET: bool = true;
    /// A percent-impervious layer beside the qualified curve-number layer under Courant
    /// stepping. Requires [`RAIN_COURANT_CURVE_NUMBER`]. On: stock BaldEagle p06 carries one, and
    /// so do two derived Chippewa_2D p02 plans without structures; all are L2 against their
    /// one-core HEC-RAS 7.0.2 natives.
    pub const RAIN_COURANT_PERCENT_IMPERVIOUS: bool = true;
    /// Courant-controlled stepping of one standalone SWE-ELM area without rainfall
    /// ([`super::SWE_COURANT_EVIDENCE`]).
    pub const SWE_COURANT: bool = true;
    /// [`SWE_COURANT`] with gridded rainfall and no infiltration layer.
    pub const SWE_RAIN_COURANT: bool = true;
    /// [`SWE_RAIN_COURANT`] with the qualified SCS curve-number layer, without percent
    /// impervious and for a run shorter than the layer's reset time. L2 against 7.0.2 one-core
    /// references of Chippewa p02 with every cell water surface bitwise
    /// (equivalence/evidence.json).
    pub const SWE_RAIN_COURANT_CURVE_NUMBER: bool = true;
    /// The qualified deficit-and-constant layer without percent impervious, on a HEC-RAS 7.0
    /// 2D-only diffusion-wave plan with one area, a fixed step and gridded rainfall: the refusal
    /// [`super::infiltration_refusals`] tags with [`super::Gate::DeficitConstant`] there is
    /// dropped. Six 7.0.2 one-core references (Chippewa p02 variants) match with zero WSE and
    /// flow differences and bitwise loss series (equivalence/evidence.json).
    pub const DEFICIT_CONSTANT_DIFFUSION_WAVE: bool = true;
    /// [`DEFICIT_CONSTANT_DIFFUSION_WAVE`] on the fixed-step SWE-ELM route (whose gridded rain
    /// keeps its own opt-in): L2 against a 7.0.2 one-core reference with bitwise loss series.
    pub const DEFICIT_CONSTANT_SWE_ELM: bool = true;
    /// A native percent-impervious layer beside the qualified deficit-and-constant layer, in the
    /// context of [`DEFICIT_CONSTANT_DIFFUSION_WAVE`]: the percent-impervious refusal tagged
    /// with [`super::Gate::DeficitConstant`] is dropped with the layer's own. Two 7.0.2
    /// one-core references (impervious fractions set per land-cover class, and varied) match
    /// with zero WSE and flow differences and bitwise loss series (equivalence/evidence.json).
    pub const DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_DIFFUSION_WAVE: bool = true;
    /// [`DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_DIFFUSION_WAVE`] on the fixed-step SWE-ELM route:
    /// L2 against a 7.0.2 one-core reference with bitwise loss series.
    pub const DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_SWE_ELM: bool = true;
    /// A constant evapotranspiration in in/hr beside the deficit-and-constant layer of
    /// [`DEFICIT_CONSTANT_DIFFUSION_WAVE`], without percent impervious: standing water gives up
    /// the potential first, and the soil the rest on steps without rain
    /// ([`crate::evapotranspiration`], docs/2d-infiltration.md).
    pub const EVAPOTRANSPIRATION_DEFICIT_CONSTANT: bool = true;
    /// The qualified Green-Ampt layer without percent impervious, on a HEC-RAS 7.0 2D-only
    /// diffusion-wave plan with one area, a fixed step and gridded rainfall: the refusal
    /// [`super::infiltration_refusals`] tags with [`super::Gate::GreenAmpt`] there is dropped.
    /// Every 7.0.2 one-core reference (Chippewa p02 variants), under continuous rain and with dry
    /// spells between bursts, is L2 with at most 0.00006 ft of WSE difference
    /// (docs/2d-infiltration.md, equivalence/evidence.json).
    pub const GREEN_AMPT_DIFFUSION_WAVE: bool = true;
    /// [`GREEN_AMPT_DIFFUSION_WAVE`] on the fixed-step SWE-ELM route (whose gridded rain keeps
    /// its own opt-in): L2 against two 7.0.2 one-core references, water surface and flow bitwise.
    pub const GREEN_AMPT_SWE_ELM: bool = true;
    /// A `Prior WS` startup on one standalone fixed-step diffusion-wave area of a HEC-RAS 7.0
    /// plan: the cells start from the preprocessed prior water surface. L2 against a 7.0.2
    /// one-core reference (Chippewa p02 from a p01 prior, equivalence/evidence.json). Off: the
    /// refusal carries [`super::Gate::PriorWaterSurface`].
    pub const PRIOR_WATER_SURFACE_DIFFUSION_WAVE: bool = true;
    /// [`PRIOR_WATER_SURFACE_DIFFUSION_WAVE`] on the fixed-step SWE-ELM route (faces start from
    /// the prior velocities). L2 against a 7.0.2 one-core reference with bitwise water surface
    /// and flow (equivalence/evidence.json). Gridded rain beside it keeps its own opt-in.
    pub const PRIOR_WATER_SURFACE_SWE_ELM: bool = true;
}

/// Drop the deficit-and-constant refusals that [`admitted::DEFICIT_CONSTANT_DIFFUSION_WAVE`] and
/// [`admitted::DEFICIT_CONSTANT_SWE_ELM`] admit: on a HEC-RAS 7.0 plan of that equation set,
/// the refusal tagged with [`Gate::DeficitConstant`] (only the qualified layer in the qualified
/// context carries it), unless a percent-impervious refusal stands beside it that
/// [`admitted::DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_DIFFUSION_WAVE`] or
/// [`admitted::DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_SWE_ELM`] does not admit (only one tagged with
/// the same gate can be).
fn admit_deficit_constant(
    losses: &mut Vec<Refusal>,
    context: &InfiltrationContext,
    hecras70: bool,
    swe: bool,
) {
    let (switch, impervious) = if swe {
        (
            admitted::DEFICIT_CONSTANT_SWE_ELM,
            admitted::DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_SWE_ELM,
        )
    } else {
        (
            admitted::DEFICIT_CONSTANT_DIFFUSION_WAVE && context.diffusion_wave,
            admitted::DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_DIFFUSION_WAVE,
        )
    };
    admit_deficit_constant_with(losses, switch && hecras70, impervious);
}

/// [`admit_deficit_constant`] with its switches read: `switch` for the layer, `impervious` for a
/// percent-impervious layer beside it.
fn admit_deficit_constant_with(losses: &mut Vec<Refusal>, switch: bool, impervious: bool) {
    let gated = |loss: &Refusal| loss.gate == Some(Gate::DeficitConstant);
    let blocked = losses
        .iter()
        .any(|loss| loss.key == PERCENT_IMPERVIOUS && !(impervious && gated(loss)));
    if switch && !blocked {
        losses.retain(|loss| {
            !((loss.key == INFILTRATION_DEFICIT_CONSTANT || loss.key == PERCENT_IMPERVIOUS)
                && gated(loss))
        });
    }
}

/// Drop the Green-Ampt refusal that [`admitted::GREEN_AMPT_DIFFUSION_WAVE`] and
/// [`admitted::GREEN_AMPT_SWE_ELM`] admit: on a HEC-RAS 7.0 plan of that equation set, the refusal
/// tagged with [`Gate::GreenAmpt`] (only the qualified layer without percent impervious, in the
/// fixed-step one-area rain context, carries it).
fn admit_green_ampt(
    losses: &mut Vec<Refusal>,
    context: &InfiltrationContext,
    hecras70: bool,
    swe: bool,
) {
    let switch = if swe {
        admitted::GREEN_AMPT_SWE_ELM
    } else {
        admitted::GREEN_AMPT_DIFFUSION_WAVE && context.diffusion_wave
    };
    if switch && hecras70 {
        losses.retain(|loss| {
            !(loss.key == INFILTRATION_GREEN_AMPT && loss.gate == Some(Gate::GreenAmpt))
        });
    }
}

/// Whether a fixed-step SWE-ELM Green-Ampt layer runs without its opt-in
/// ([`admitted::GREEN_AMPT_SWE_ELM`]; the route refuses it beside percent impervious).
pub(crate) fn swe_green_ampt_admitted() -> bool {
    admitted::GREEN_AMPT_SWE_ELM
}

/// Whether a fixed-step SWE-ELM loss layer runs without the opt-in of its method:
/// deficit and constant under [`admitted::DEFICIT_CONSTANT_SWE_ELM`], and with an impervious part
/// only under [`admitted::DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_SWE_ELM`] too.
pub(crate) fn swe_deficit_constant_admitted(impervious: bool) -> bool {
    admitted::DEFICIT_CONSTANT_SWE_ELM
        && (!impervious || admitted::DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_SWE_ELM)
}

/// Where a plan sits relative to [`QUALIFIED_FORM`] and the [`admitted`] forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RainCourantScope {
    /// The first plan-level condition outside the scope, if any.
    outside: Option<&'static str>,
    rain: bool,
    courant: bool,
    infiltration: bool,
    /// The plan's one equation set is SWE-ELM (inside the form only under Courant stepping).
    swe: bool,
    /// HEC-RAS 6.6 compiled the plan: the same form, graded against 6.6 natives.
    hecras66: bool,
}

impl RainCourantScope {
    /// Why the plan's rain or Courant feature stays refused, or `None` when its form is admitted.
    fn gap(&self) -> Option<&'static str> {
        if let Some(outside) = self.outside {
            return Some(outside);
        }
        if self.swe {
            // `rain_courant_scope` leaves a SWE-ELM plan inside the form only under Courant
            // stepping; an infiltration layer has its own check (`swe_courant_curve_number`).
            let (admitted, form) = if self.rain {
                (
                    admitted::SWE_RAIN_COURANT,
                    "as SWE-ELM rain with Courant stepping, not yet admitted by default",
                )
            } else {
                (
                    admitted::SWE_COURANT,
                    "as SWE-ELM Courant stepping, not yet admitted by default",
                )
            };
            return (!admitted).then_some(form);
        }
        let (admitted, form) = match (self.rain, self.courant, self.infiltration) {
            (true, false, false) => (admitted::RAIN, "as rain alone, not yet admitted by default"),
            (false, true, _) => (
                admitted::COURANT,
                "as Courant stepping alone, not yet admitted by default",
            ),
            (true, true, false) => (
                admitted::RAIN_COURANT,
                "as rain with Courant stepping, not yet admitted by default",
            ),
            (true, false, true) => (
                admitted::RAIN_CURVE_NUMBER,
                "as rain with infiltration, not yet admitted by default",
            ),
            // Infiltration with Courant stepping follows `admitted::RAIN_COURANT_CURVE_NUMBER`
            // in `infiltration_refusals`.
            (true, true, true) | (false, false, _) => (true, ""),
        };
        (!admitted).then_some(form)
    }

    /// The default admission this plan received through [`QUALIFIED_FORM`], or `None` when the
    /// plan has neither feature, sits outside the form, or its form's switch is off.
    fn admission(&self) -> Option<QualifiedAdmission> {
        if self.gap().is_some() {
            return None;
        }
        let (switch, evidence) = match (self.rain, self.courant, self.infiltration) {
            (true, true, true) if self.swe && admitted::SWE_RAIN_COURANT_CURVE_NUMBER => {
                (SWE_CURVE_NUMBER_SWITCH, SWE_COURANT_CURVE_NUMBER_EVIDENCE)
            }
            (true, true, false) if self.swe => ("SWE_RAIN_COURANT", SWE_COURANT_EVIDENCE),
            (false, true, _) if self.swe => ("SWE_COURANT", SWE_COURANT_EVIDENCE),
            _ if self.swe => return None,
            (true, false, false) => ("RAIN", QUALIFICATION_EVIDENCE),
            (false, true, _) => ("COURANT", QUALIFICATION_EVIDENCE),
            (true, true, false) => ("RAIN_COURANT", QUALIFICATION_EVIDENCE),
            (true, false, true) => ("RAIN_CURVE_NUMBER", CURVE_NUMBER_EVIDENCE),
            (true, true, true) if admitted::RAIN_COURANT_CURVE_NUMBER => (
                "RAIN_COURANT_CURVE_NUMBER",
                RAIN_COURANT_CURVE_NUMBER_EVIDENCE,
            ),
            _ => return None,
        };
        Some(QualifiedAdmission {
            switch,
            rule_set: if self.hecras66 {
                "HEC-RAS 6.6"
            } else {
                "HEC-RAS 7.0"
            },
            form: if self.swe {
                SWE_QUALIFIED_FORM
            } else {
                QUALIFIED_FORM
            },
            evidence: if self.hecras66 {
                HECRAS_66_EVIDENCE
            } else {
                evidence
            },
        })
    }
}

/// Qualification evidence behind the rain and Courant switches in [`admitted`].
pub const QUALIFICATION_EVIDENCE: &str =
    "Chippewa_2D p02, L2 against HEC-RAS 7.0.2 (docs/2d-rain-adaptive.md)";
/// Qualification evidence behind the rain and Courant switches on a HEC-RAS 6.6 plan.
pub const HECRAS_66_EVIDENCE: &str = "Chippewa_2D p02 (rain and Courant stepping, alone and together), L2 against HEC-RAS 6.6 one-core natives (docs/rulesets.md)";
/// Qualification evidence behind [`admitted::RAIN_CURVE_NUMBER`].
pub const CURVE_NUMBER_EVIDENCE: &str = "Chippewa_2D p02, L2 against HEC-RAS 7.0.2 (derived curve-number fixtures; docs/2d-infiltration.md)";
/// Qualification evidence behind [`admitted::RAIN_COURANT_CURVE_NUMBER`].
pub const RAIN_COURANT_CURVE_NUMBER_EVIDENCE: &str = "Chippewa_2D p02 with gridded rain, a curve-number layer and Courant stepping, L2 against a HEC-RAS 7.0.2 one-core native with water surface, flow and loss series bitwise (docs/2d-infiltration.md)";

/// Qualification evidence behind [`admitted::SWE_COURANT`] and [`admitted::SWE_RAIN_COURANT`].
pub const SWE_COURANT_EVIDENCE: &str = "Chippewa_2D p02 with SWE-ELM, Courant stepping without and with rain (dry, tight-bound and rain fixtures), L2 against HEC-RAS 7.0.2 with the native step count (docs/known-gaps.md)";

const SWE_CURVE_NUMBER_SWITCH: &str = "SWE_RAIN_COURANT_CURVE_NUMBER";
/// Qualification evidence behind [`admitted::SWE_RAIN_COURANT_CURVE_NUMBER`].
pub const SWE_COURANT_CURVE_NUMBER_EVIDENCE: &str = "Chippewa_2D p02 with SWE-ELM, rain, Courant stepping and a curve-number layer, L2 against HEC-RAS 7.0.2 (docs/known-gaps.md)";

/// Qualification evidence behind the gated same-mesh cells of [`admission::structures`].
pub const SAME_MESH_GATED_EVIDENCE: &str = "BaldEagleCrkMulti2D p06, stock and with its rain, loss layers or Courant stepping taken out, L2 against HEC-RAS 7.0.2 one-core natives (docs/same-mesh-connections.md)";
/// The same behind [`admission::structures::SAME_MESH_WEIR_COURANT`].
pub const SAME_MESH_WEIR_COURANT_EVIDENCE: &str = "derived Chippewa_2D p02 and BaldEagleCrkMulti2D p05 with ungated connections, L2 against HEC-RAS 7.0.2 one-core natives with the native step sequence (docs/same-mesh-connections.md)";
/// The same behind a plan with gated same-mesh connections under the HEC-RAS 6.6 rule set.
pub const HECRAS_66_GATED_EVIDENCE: &str = "BaldEagleCrkMulti2D p06 with its breach removed, L2 against a HEC-RAS 6.6 one-core native (docs/rulesets.md)";

/// Provenance of a plan admitted by default through [`QUALIFIED_FORM`], reported by `solve`.
/// It names the admission only; it changes nothing in the computed results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QualifiedAdmission {
    /// The [`admitted`] switch that admitted the plan, for example `RAIN_COURANT`, or its
    /// [`admission::structures`] cell beside a same-mesh connection.
    pub switch: &'static str,
    /// The rule set the plan ran under, as in [`QUALIFIED_FORM`].
    pub rule_set: &'static str,
    /// The admitted form: the HEC-RAS 7.0 or 6.6 rule set, 2D only, one 2D area, diffusion wave, no
    /// structures other than gated same-mesh connections and no storage areas
    /// ([`QUALIFIED_FORM`]).
    pub form: &'static str,
    /// The qualification evidence for that switch.
    pub evidence: &'static str,
}

fn plan_scope(bundle: &Bundle) -> Result<RainCourantScope, String> {
    let parameters = &bundle.summary.plan_parameters;
    let two_d_only = parameters.get("2D Only").and_then(Value::as_text) == Some("True");
    let mut equations = texts(parameters.get("2D Equation Set"));
    equations.sort();
    equations.dedup();
    let rain = has_gridded_rain(bundle)?;
    let courant = NativeCourantControls::read(&bundle.h5)?.is_some();
    let infiltration = area_infiltration(&bundle.h5)?
        .iter()
        .any(|a| a.layer.is_some());
    rain_courant_scope(
        bundle,
        two_d_only,
        rows(bundle, AREAS)?,
        &equations,
        (rain, courant, infiltration),
    )
}

/// The default admission through [`QUALIFIED_FORM`] that this plan receives, if any. A plan
/// run outside the form with `--allow-unqualified-feature` has none.
pub fn qualified_admission(bundle: &Bundle) -> Result<Option<QualifiedAdmission>, String> {
    if lia::selected(bundle) {
        return lia::admission(bundle);
    }
    let scope = plan_scope(bundle)?;
    let mut admission = scope.admission();
    // Structures inside the form are same-mesh connections. One that runs only with its opt-in
    // leaves the plan without this provenance.
    if let Some(admission) = &mut admission
        && rows(bundle, STRUCTURES)? != 0
    {
        if !crate::same_mesh::classify(bundle)?.is_empty() {
            return Ok(None);
        }
        if scope.courant && !scope.rain && crate::same_mesh::has_only_ungated_connections(bundle)? {
            admission.switch = "SAME_MESH_WEIR_COURANT";
            admission.evidence = SAME_MESH_WEIR_COURANT_EVIDENCE;
            return Ok(Some(*admission));
        }
        admission.switch = match (scope.rain, scope.courant, scope.infiltration) {
            (true, false, false) => "SAME_MESH_GATED_RAIN",
            (true, true, false) => "SAME_MESH_GATED_RAIN_COURANT",
            (true, false, true) => "SAME_MESH_GATED_RAIN_CURVE_NUMBER",
            (true, true, true) => "SAME_MESH_GATED_RAIN_COURANT_CURVE_NUMBER",
            (false, _, _) => "SAME_MESH_GATED_COURANT",
        };
        admission.evidence = if scope.hecras66 {
            HECRAS_66_GATED_EVIDENCE
        } else {
            SAME_MESH_GATED_EVIDENCE
        };
    }
    // A curve-number plan under Courant stepping carries this provenance only when the precheck
    // leaves no infiltration refusal (the reset and percent-impervious guards): a run admitted
    // through a gate has none.
    if admission.is_some()
        && (scope.rain && scope.courant && scope.infiltration)
        && precheck(bundle)?
            .iter()
            .any(|r| r.key == INFILTRATION || r.key == PERCENT_IMPERVIOUS)
    {
        return Ok(None);
    }
    Ok(admission)
}

/// Whether a plan whose structures have open cells in the switch matrix is the graded form behind
/// them: diffusion wave, no active breach record, and no loss layer other than the qualified
/// curve number.
fn gated_scope(bundle: &Bundle, swe: bool) -> Result<bool, String> {
    Ok(!swe
        && !crate::breach::present(bundle)?
        && area_infiltration(&bundle.h5)?
            .iter()
            .all(|a| a.layer.is_none() || a.is_qualified_curve_number()))
}

fn rain_courant_scope(
    bundle: &Bundle,
    two_d_only: bool,
    areas: u64,
    equations: &[String],
    (rain, courant, infiltration): (bool, bool, bool),
) -> Result<RainCourantScope, String> {
    let swe = equations == ["SWE-ELM"];
    let hecras66 = bundle.summary.ruleset == Some(RuleSet::Hecras66);
    let outside = if bundle.summary.ruleset.is_none() {
        Some("outside the HEC-RAS 7.0 and 6.6 rule sets")
    } else if hecras66 && equations != ["Diffusion Wave"] {
        Some("outside the diffusion-wave equation set under the HEC-RAS 6.6 rule set")
    } else if !two_d_only {
        Some("with 1D elements")
    } else if let Some(gap) = admission::areas_gap(areas, (rain, courant, infiltration)) {
        Some(gap)
    } else if equations != ["Diffusion Wave"] && !(swe && courant) {
        // A standalone SWE-ELM area is inside the form only under Courant stepping, which is
        // graded with and without rain; SWE-ELM rain on a fixed step is not.
        Some("outside the diffusion-wave equation set")
    } else if let Some(gap) = admission::structures_gap(bundle, (rain, courant, infiltration))? {
        Some(gap)
    } else if rows(bundle, STRUCTURES)? != 0 && !gated_scope(bundle, swe)? {
        Some(admission::WITH_STRUCTURES)
    } else if rows(bundle, STORAGE)? != 0 {
        Some("with storage areas")
    } else {
        None
    };
    Ok(RainCourantScope {
        outside,
        rain,
        courant,
        infiltration,
        swe,
        hecras66,
    })
}

/// Whether gridded rainfall and Courant stepping are admitted by default for this plan, as
/// `(rain_admitted, courant_admitted)`. Reported by the CLI as supported features.
pub fn rain_courant_admitted(bundle: &Bundle) -> Result<(bool, bool), String> {
    let scope = plan_scope(bundle)?;
    let inside = if lia::selected(bundle) {
        lia::admission(bundle)?.is_some()
    } else {
        scope.gap().is_none()
    };
    Ok((scope.rain && inside, scope.courant && inside))
}

/// With no exchange structure, all meshes advance on the same plan clock.
fn independent_dw(bundle: &Bundle, areas: u64) -> Result<bool, String> {
    Ok(areas >= 2
        && fast_unsteady_bundle::precipitation_hydrograph::multi_area_dw(bundle)
        && rows(bundle, STRUCTURES)? == 0
        && rows(bundle, STORAGE)? == 0
        && !crate::precipitation::has_active_group(&bundle.h5)?)
}

/// Two or more 2D areas joined only by SA/2D connections between different areas, in a
/// 2D-only diffusion-wave plan. Such a plan goes on to [`build`], where `MeshLink::read_all`
/// admits only the qualified connection forms; the model steps any number of areas and links
/// (each link moves water between its own two areas). Any other multi-area plan keeps the
/// `geometry.2d_multiple_areas` refusal; same-mesh connections (BaldEagle p03/p04) are refused
/// by [`crate::same_mesh`] with `geometry.same_mesh_connection`.
fn two_mesh_candidate(bundle: &Bundle, areas: u64, two_d_only: bool) -> Result<bool, String> {
    let mut equations = texts(bundle.summary.plan_parameters.get("2D Equation Set"));
    equations.dedup();
    if areas < 2 || !two_d_only || equations != ["Diffusion Wave"] {
        return Ok(false);
    }
    if rows(bundle, STRUCTURES)? == 0 {
        return Ok(false);
    }
    let fields = bundle.h5.compound_strings(
        STRUCTURES,
        &["Type", "US Type", "US SA/2D", "DS Type", "DS SA/2D"],
    )?;
    Ok(fields
        .iter()
        .all(|row| row[0] == "Connection" && row[1] == "2D" && row[3] == "2D" && row[2] != row[4]))
}

/// Whether lateral culvert and gate groups into a 2D area run in their graded form: one 2D flow
/// area, solved by diffusion wave, reached by the laterals of one finite-difference reach that is
/// not also attached to it directly.
fn lateral_controls_graded(
    areas: u64,
    reaches: u64,
    attached: bool,
    finite_volume: bool,
    parameters: &BTreeMap<String, Value>,
) -> bool {
    areas == 1
        && reaches == 1
        && !attached
        && !finite_volume
        && texts(parameters.get("2D Equation Set")).as_slice() == ["Diffusion Wave"]
}

#[cfg(test)]
mod lateral_controls_graded_tests {
    use super::lateral_controls_graded;
    use fast_unsteady_bundle::hdf::Value;
    use std::collections::BTreeMap;

    fn equations(set: &str) -> BTreeMap<String, Value> {
        BTreeMap::from([("2D Equation Set".to_owned(), Value::Text(set.to_owned()))])
    }

    #[test]
    fn one_reach_into_one_diffusion_wave_area_is_graded() {
        assert!(lateral_controls_graded(
            1,
            1,
            false,
            false,
            &equations("Diffusion Wave")
        ));
    }

    #[test]
    fn every_other_form_stays_opt_in() {
        let dw = equations("Diffusion Wave");
        assert!(!lateral_controls_graded(2, 1, false, false, &dw));
        assert!(!lateral_controls_graded(1, 2, false, false, &dw));
        assert!(!lateral_controls_graded(1, 1, true, false, &dw));
        assert!(!lateral_controls_graded(1, 1, false, true, &dw));
        assert!(!lateral_controls_graded(
            1,
            1,
            false,
            false,
            &equations("SWE-ELM")
        ));
        assert!(!lateral_controls_graded(
            1,
            1,
            false,
            false,
            &BTreeMap::new()
        ));
    }
}

/// The number of lateral structures into a 2D area that carry a group of the given column
/// (`Culvert Groups` or `Gate Groups`).
fn lateral_controls_to_2d(bundle: &Bundle, column: &str) -> Result<usize, String> {
    if rows(bundle, STRUCTURES)? == 0 {
        return Ok(0);
    }
    let h = &bundle.h5;
    let kinds = h.compound_strings(STRUCTURES, &["Type", "DS Type"])?;
    let Ok(groups) = h.compound_number(STRUCTURES, column) else {
        return Ok(0);
    };
    Ok(kinds
        .iter()
        .zip(groups)
        .filter(|(row, groups)| row[0] == "Lateral" && row[1] == "2D" && *groups != 0.0)
        .count())
}

/// Recognize the first coupled multi-area topology for diagnostics. Hydraulic operator,
/// face-map and skyline validation belong to their respective model readers.
fn coupled_multi_area_candidate(bundle: &Bundle, areas: u64) -> Result<bool, String> {
    let p = &bundle.summary.plan_parameters;
    if areas != 3
        || rows(bundle, STORAGE)? != 3
        || bundle.summary.file_version.split_whitespace().nth(1) != Some("7.0.2")
        || p.get("1D Methodology").and_then(Value::as_text) != Some("Finite Difference")
        || p.get("1D-2D Maximum Iterations").and_then(Value::as_i64) != Some(0)
        || p.get("1D-2D Number of Warmup Steps")
            .and_then(Value::as_i64)
            != Some(0)
        || p.get("1D Theta").and_then(Value::as_f64) != Some(1.0)
        || !matches!(p.get("2D Theta"), Some(Value::Floats(v)) if v == &[1.0; 3])
        || !matches!(p.get("2D Number of Time Slices"), Some(Value::Ints(v)) if v == &[1; 3])
        || texts(p.get("2D Equation Set")) != ["Diffusion Wave"; 3]
        || NativeCourantControls::read(&bundle.h5)?.is_some()
        || rows(bundle, STRUCTURES)? == 0
    {
        return Ok(false);
    }

    for field in ["IUSTYP", "IDSTYP"] {
        let path = format!("{REACH_CONNECTIONS}/{field}");
        if bundle.h5.shape(&path)?.is_none() || bundle.h5.i32_array(&path)?.1 != [0] {
            return Ok(false);
        }
    }
    let read_names = |path| -> Result<BTreeSet<String>, String> {
        Ok(bundle
            .h5
            .compound_strings(path, &["Name"])?
            .into_iter()
            .flatten()
            .collect())
    };
    let meshes = read_names(AREAS)?;
    let storage = read_names(STORAGE)?;
    if meshes.len() != 3
        || storage.len() != 3
        || meshes.contains("")
        || storage.contains("")
        || !meshes.is_disjoint(&storage)
    {
        return Ok(false);
    }

    let structures = bundle.h5.compound_strings(
        STRUCTURES,
        &["Type", "US Type", "US SA/2D", "DS Type", "DS SA/2D"],
    )?;
    let mut mesh_receivers = BTreeSet::new();
    let mut pool_receivers = BTreeSet::new();
    let mut mesh_to_pool = 0;
    for s in &structures {
        match (s[0].as_str(), s[1].as_str(), s[3].as_str()) {
            ("Bridge" | "Inline", "XS", "XS") => {}
            ("Lateral", "XS", "2D") if meshes.contains(&s[4]) => {
                mesh_receivers.insert(s[4].as_str());
            }
            ("Lateral", "XS", "SA") if storage.contains(&s[4]) => {
                pool_receivers.insert(s[4].as_str());
            }
            ("Connection", "2D", "SA") if meshes.contains(&s[2]) && storage.contains(&s[4]) => {
                mesh_to_pool += 1;
                pool_receivers.insert(s[4].as_str());
            }
            _ => return Ok(false),
        }
    }
    Ok(mesh_to_pool == 1
        && mesh_receivers.len() == meshes.len()
        && pool_receivers.len() == storage.len())
}

/// The qualified path a 2D plan takes, and which 1D geometry groups its model accounts for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Route {
    pub engine: Engine,
    /// The model represents every `Geometry/Structures` row (the gated storage connection, or
    /// every lateral structure into the mesh).
    pub accounts_structures: bool,
    /// The model represents every `Geometry/Storage Areas` row (the connected pool).
    pub accounts_storage_areas: bool,
    /// Every lateral inflow hydrograph in the boundary sidecar enters the connected pool, which
    /// the storage connection reads (`Lateral Inflow Time Series - SA: <pool> BCLine:`).
    pub accounts_lateral_inflows: bool,
    /// The engine writes the `Calibration Regions` output of land-cover calibration regions.
    pub accounts_calibration_regions: bool,
    /// The model binds and routes the executable breach record.
    pub accounts_breach: bool,
    /// What the route represents, by structure kind.
    pub counts: RouteCounts,
    pub detail: String,
}

impl Engine {
    /// Whether the engine writes `Calibration Regions` output by default. The coupled
    /// diffusion-wave path does (for a dry mesh; it fails the solve otherwise). The 2D-only
    /// diffusion-wave engine does when its model books the plan's connections
    /// ([`Model::writes_calibration_regions`]). The SWE-ELM writer needs its opt-in.
    pub fn writes_calibration_regions(self) -> bool {
        matches!(self, Self::CoupledDiffusionWave | Self::DiffusionWave)
    }
}

/// Number of land-cover calibration regions in the bundle.
pub fn calibration_regions(bundle: &Bundle) -> Result<u64, String> {
    rows(bundle, CALIBRATION_REGIONS)
}

/// Whether every sidecar lateral inflow series is a storage-area inflow into `pool`.
fn inflows_enter_pool(bundle: &Bundle, pool: &str) -> bool {
    let Ok(bytes) = std::fs::read(&bundle.summary.boundary_sidecar.path) else {
        return false;
    };
    let text = String::from_utf8_lossy(&bytes);
    let marker = format!("Lateral Inflow Time Series - SA: {pool} BCLine:");
    let all = text
        .lines()
        .filter(|l| l.starts_with("Lateral Inflow Time Series"))
        .count();
    let pooled = text.lines().filter(|l| l.starts_with(&marker)).count();
    all == pooled
}

/// Construct the model the solve would use and report the path. A construction error is a
/// `route.model_rejected` refusal.
pub fn build(bundle: &Bundle) -> Result<Result<Route, Refusal>, String> {
    build_with(bundle, &BuildOptions::default())
}

/// Construct a route with optional experimental breach physics for qualification runs.
pub fn build_with_breach(
    bundle: &Bundle,
    allow_breach: bool,
) -> Result<Result<Route, Refusal>, String> {
    build_with(
        bundle,
        &BuildOptions {
            allow_breach,
            ..BuildOptions::default()
        },
    )
}

/// Construct a route with the caller's build options: the breach opt-in and the gates it opted
/// in to. A gate waives its refusal in the dispatcher; here it selects the route that the waived
/// refusal stood in front of. A plan whose gated route cannot be built gets that route's typed
/// refusal, never a run on another route.
pub fn build_with(
    bundle: &Bundle,
    options: &BuildOptions,
) -> Result<Result<Route, Refusal>, String> {
    build_with_startup(bundle, options, false)
}

/// Build with the experimental standalone diffusion-wave replay form enabled.
pub fn build_with_restart(
    bundle: &Bundle,
    options: &BuildOptions,
) -> Result<Result<Route, Refusal>, String> {
    build_with_startup(bundle, options, true)
}

fn build_with_startup(
    bundle: &Bundle,
    options: &BuildOptions,
    allow_dw_restart: bool,
) -> Result<Result<Route, Refusal>, String> {
    let allow_breach = options.allow_breach;
    let parameters = &bundle.summary.plan_parameters;
    let two_d_only = parameters.get("2D Only").and_then(Value::as_text) == Some("True");
    let local_inertia = lia::selected(bundle);
    let swe = local_inertia
        || texts(parameters.get("2D Equation Set"))
            .first()
            .is_some_and(|e| e == "SWE-ELM");
    let structures = rows(bundle, STRUCTURES)?;
    let storage = rows(bundle, STORAGE)?;
    // The restart reader prefixes its errors with the key they belong to.
    let rejected = |engine: Engine, e: String| {
        if let Some(detail) = e.strip_prefix("ic.restart_file: ") {
            return Ok(Err(refusal("ic.restart_file", detail, "P5")));
        }
        Ok(Err(model_rejection(engine, e)))
    };
    if two_d_only {
        let (engine, equation) = if local_inertia {
            (Engine::SweLia, "SWE-LIA")
        } else if swe {
            (Engine::SweElm, "SWE-ELM")
        } else {
            (Engine::DiffusionWave, "Diffusion Wave")
        };
        let found = if local_inertia {
            lia::refusal_of(bundle)?
                .filter(|found| !found.gate.is_some_and(|g| options.gates.contains(g)))
        } else if swe {
            swe_rain_refusal(
                has_gridded_rain(bundle)?,
                options.allow_swe_rain || rain_courant_admitted(bundle)?.0,
            )
        } else {
            None
        };
        if let Some(found) = found {
            return Ok(Err(found));
        }
        let admit = Admissions {
            ic_point_levels: options.ic_point_levels && !allow_breach,
            precipitation_hydrograph: options.precipitation_hydrograph
                || fast_unsteady_bundle::precipitation_hydrograph::multi_area_dw(bundle),
            same_mesh_connections: options.same_mesh_connections,
            same_mesh_above_last_knot: options.same_mesh_above_last_knot,
            advanced_convergence: options.advanced_convergence,
            // Wind is admitted at the precheck; the model read does not consult it.
            wind: false,
            internal_lines: options.gates.contains(Gate::InternalLine2d) && !local_inertia,
        };
        // Opted-in mode-32 bridges: a single-mesh plan whose structures are bridges and
        // same-mesh connections (the connections keep their own refusals and opt-in).
        let bridges = options.gates.contains(Gate::Bridges2d)
            && !crate::bridge::refusal_details(bundle)?.is_empty();
        let read = if bridges {
            if local_inertia || allow_dw_restart {
                Err("2D bridges need diffusion wave or SWE-ELM from a computed start".into())
            } else {
                // Bridge mode changes the structure reader, not the independent input gates.
                Model::read_bridges_admitting(bundle, equation, true, admit)
            }
        } else {
            Model::read_admitting(
                bundle,
                equation,
                allow_breach && !allow_dw_restart,
                admit,
                allow_dw_restart,
            )
        };
        let mut model = match read {
            Ok(m) => m,
            Err(e) => return rejected(engine, e),
        };
        // The caller's opt-in: split a rain step across a record time instead of stopping there.
        // `solve` runs the stashed model; a model it reads itself keeps the stop.
        if options.gates.contains(Gate::RainStraddlingStep)
            && let Some(rain) = model.precipitation.as_mut()
        {
            rain.split_straddling_steps();
        }
        // Rainfall outside QUALIFIED_FORM is refused by `precheck` (UNQUALIFIED_RAIN) unless
        // the caller opts in.
        if crate::reference_output::requested()?
            && let Err(detail) = model.enable_reference_output_if_supported(
                bundle,
                crate::reference_output::explicitly_requested()?,
            )
        {
            return Ok(Err(refusal("geometry.2d_reference_output", detail, "P4")));
        }
        if swe && let Err(e) = crate::swe_elm::model::preconditions(bundle, &model, options.gates) {
            return rejected(engine, e);
        }
        let outcome = two_d_route(
            bundle,
            engine,
            swe,
            &model,
            structures,
            storage,
            // The diffusion-wave writer is the default; SWE-ELM regions keep their opt-in.
            !swe || options.gates.contains(Gate::SweRegions),
        );
        if !swe && matches!(outcome, Ok(Ok(_))) {
            stash_model(bundle, model);
        }
        outcome
    } else if local_inertia {
        // Coupled SWE-LIA has no engine path; its refusal carries no gate.
        Ok(Err(lia::refusal_of(bundle)?.unwrap_or_else(|| {
            refusal(Gate::CoupledSweElm.name(), "SWE-LIA with 1D reaches", "P4b")
        })))
    } else if swe && options.gates.contains(Gate::CoupledSweElm) {
        if lateral_swe_shape(
            bundle,
            rows(bundle, AREAS)?,
            direct::refusal(bundle)?.is_some(),
        ) {
            return Ok(coupled::swe_route(bundle, structures));
        }
        Ok(Err(coupled_swe_refusal(false)))
    } else if parameters.get("1D Methodology").and_then(Value::as_text) == Some("Finite Volume")
        && options.gates.contains(Gate::CoupledFv1d)
    {
        coupled::fv_route(bundle, structures, storage)
    } else if options.gates.contains(Gate::DirectInterface) && direct::refusal(bundle)?.is_some() {
        direct::route(bundle)
    } else {
        coupled::route(bundle, structures, allow_breach)
    }
}

fn lateral_swe_shape(bundle: &Bundle, areas: u64, attached: bool) -> bool {
    let parameters = &bundle.summary.plan_parameters;
    !attached
        && areas == 1
        && bundle.summary.ruleset == Some(RuleSet::Hecras70)
        && texts(parameters.get("2D Equation Set")) == ["SWE-ELM"]
        && parameters.get("1D Methodology").and_then(Value::as_text) == Some("Finite Difference")
}

fn coupled_swe_refusal(lateral_swe: bool) -> Refusal {
    let gate = Gate::CoupledSweElm;
    let detail = "SWE-ELM with 1D reaches (coupled SWE-ELM is not qualified)";
    if lateral_swe {
        refusal_gated(gate.name(), detail, "P4b", gate)
    } else {
        refusal(gate.name(), detail, "P4b")
    }
}

thread_local! {
    /// The diffusion-wave model `build` read to route a bundle, kept for `solve` on the same
    /// bundle so a 2D plan is read once (review item P10). The model is not modified by `build`.
    /// It is keyed by the open bundle's [`Bundle::instance`], not its path: a bundle reopened
    /// from the same path (whose files may have changed) never receives the earlier model.
    static ROUTED_MODEL: std::cell::RefCell<Option<(u64, Model)>> =
        const { std::cell::RefCell::new(None) };
}

fn stash_model(bundle: &Bundle, model: Model) {
    ROUTED_MODEL.with(|m| *m.borrow_mut() = Some((bundle.instance(), model)));
}

/// The restart output `solve` will report for a standalone diffusion-wave plan that `build`
/// routed, planned on the model `build` read (left in place for `solve`): the request, the
/// refusal if any, and the outputs it will write. `None` for another engine, a plan without a
/// restart request, or a bundle `build` did not read. A refusal only the run can find (a
/// missing checkpoint) is reported by `solve`.
pub fn planned_restart_write(
    bundle: &Bundle,
    engine: Engine,
    backend: Option<Backend>,
) -> Result<Option<RestartOutput>, String> {
    if engine != Engine::DiffusionWave {
        return Ok(None);
    }
    let rules = crate::assumed_rules::AssumedRules::from_env()?;
    ROUTED_MODEL.with(|m| {
        let mut slot = m.borrow_mut();
        let Some((instance, model)) = slot.as_mut() else {
            return Ok(None);
        };
        if *instance != bundle.instance() {
            return Ok(None);
        }
        // The rules `solve` applies; the stashed model is restored as `build` left it.
        let built = std::mem::replace(&mut model.rules, rules);
        let report = crate::restart_output::Writer::planned(bundle, model);
        model.rules = built;
        // Every backend captures the planned checkpoints (the VRAM-resident drivers read the
        // state back at each save), so the plan does not depend on it.
        let _ = backend;
        Ok(report)
    })
}

/// Why `solve` would refuse the standalone diffusion-wave plan `build` routed on the
/// VRAM-resident backend, asked of the model `build` read under the switches `solve` applies to
/// it, so `capabilities` and `solve` agree. `None` when the plan form qualifies, for another
/// engine, or for a bundle `build` did not read. A build or card without the engine is the
/// backend's own refusal and is not asked here.
pub fn planned_resident_refusal(
    bundle: &Bundle,
    engine: Engine,
    corrections: crate::corrections::Corrections,
    dw_opt_ins: crate::dw::DwOptIns,
) -> Result<Option<String>, String> {
    if engine != Engine::DiffusionWave {
        return Ok(None);
    }
    let rules = crate::assumed_rules::AssumedRules::from_env()?;
    Ok(ROUTED_MODEL.with(|m| {
        let mut slot = m.borrow_mut();
        let (instance, model) = slot.as_mut()?;
        if *instance != bundle.instance() {
            return None;
        }
        // The stashed model is restored as `build` left it.
        let caps: Vec<_> = model.areas.iter().map(|area| area.step).collect();
        let built = (model.rules, model.corrections);
        (model.rules, model.corrections) = (rules, corrections);
        model.set_dw_opt_ins(dw_opt_ins);
        let refusal = model.resident_plan_refusal();
        (model.rules, model.corrections) = built;
        for (area, step) in model.areas.iter_mut().zip(caps) {
            area.step = step;
        }
        refusal
    }))
}

/// Fail closed on the same model the dispatcher built, before any output.
pub fn planned_substep(bundle: &Bundle) -> Result<(), String> {
    ROUTED_MODEL.with(|slot| {
        let borrow = slot.borrow();
        let (_, model) = borrow
            .as_ref()
            .filter(|(id, _)| *id == bundle.instance())
            .ok_or("local refinement requires a routed standalone diffusion-wave model")?;
        if crate::model::slab::Checkpoints::from_env()?.alters_results() {
            return Err("local refinement cannot restore slope history from a slab".into());
        }
        model.check_substep()
    })
}

/// The model `build` read for this bundle, if any (taken: each is used once).
#[cfg(any(feature = "faer", feature = "mkl-link"))]
fn take_model(bundle: &Bundle) -> Option<Model> {
    ROUTED_MODEL.with(|m| {
        let mut slot = m.borrow_mut();
        match slot.take() {
            Some((instance, model)) if instance == bundle.instance() => Some(model),
            _ => None,
        }
    })
}

/// The route of a 2D-only plan once its model has been read.
fn two_d_route(
    bundle: &Bundle,
    engine: Engine,
    swe: bool,
    model: &Model,
    structures: u64,
    storage: u64,
    allow_calibration_regions: bool,
) -> Result<Result<Route, Refusal>, String> {
    let rejected = |engine: Engine, e: String| Ok(Err(model_rejection(engine, e)));
    if model.native_courant.is_some()
        && let Err(e) = model.courant_connection_refusal()
    {
        return rejected(engine, e);
    }
    if model.write_warmup
        && let Some(what) = model.warmup_rows_blocker()
    {
        return Ok(Err(refusal(
            HDF_OUTPUT_FLAG,
            format!(
                "{HDF_WRITE_WARMUP} = True; the plan has {} warm-up step(s) and {what}, a form whose warm-up output rows have no HEC-RAS result to compare",
                model.plan_warmup_count
            ),
            "P4b",
        )));
    }
    let links = model.mesh_link_count() as u64;
    let areas = rows(bundle, AREAS)?;
    if areas >= 2 {
        if !swe && links == 0 && independent_dw(bundle, areas)? {
            return Ok(Ok(Route {
                engine,
                accounts_structures: false,
                accounts_storage_areas: false,
                accounts_lateral_inflows: false,
                accounts_calibration_regions: model.writes_calibration_regions(),
                accounts_breach: false,
                counts: RouteCounts::default(),
                detail: format!("{areas} independent diffusion-wave 2D flow areas"),
            }));
        }
        if swe || links == 0 || links != structures {
            return rejected(
                engine,
                format!(
                    "{areas} 2D flow areas need every structure to be a qualified SA/2D \
                     connection between two of them ({links} of {structures} admitted)"
                ),
            );
        }
        return Ok(Ok(Route {
            engine,
            accounts_structures: true,
            accounts_storage_areas: false,
            accounts_lateral_inflows: false,
            accounts_calibration_regions: model.writes_calibration_regions(),
            accounts_breach: model.has_breach(),
            counts: RouteCounts {
                mesh_links: links,
                ..RouteCounts::default()
            },
            detail: format!(
                "{areas} 2D flow areas joined by {links} qualified SA/2D connection(s)"
            ),
        }));
    }
    if links != 0 {
        return rejected(
            engine,
            "SA/2D two-mesh links need two or more 2D flow areas".into(),
        );
    }
    let connection = model.pool_connection.is_some();
    let same_mesh = model.same_mesh_count() as u64;
    let bridges = model.bridge_count() as u64;
    if bridges != 0 {
        // `Model::read_bridges` admits a plan only when every structure is a mode-32 bridge or a
        // same-mesh connection.
        return Ok(Ok(Route {
            engine,
            accounts_structures: bridges + same_mesh == structures,
            accounts_storage_areas: false,
            accounts_lateral_inflows: false,
            accounts_calibration_regions: allow_calibration_regions
                && model.writes_calibration_regions(),
            accounts_breach: model.has_breach(),
            counts: RouteCounts {
                same_mesh,
                ..RouteCounts::default()
            },
            detail: {
                let mut detail = format!("one 2D flow area with {bridges} mode-32 SA/2D bridge(s)");
                if same_mesh != 0 {
                    detail += &format!(" and {same_mesh} same-mesh SA/2D connection(s)");
                }
                for note in model.shared_bridge_cells() {
                    detail += &format!("; {note}");
                }
                detail
            },
        }));
    }
    let admitted = same_mesh + u64::from(connection);
    if same_mesh != 0 && admitted != structures {
        return rejected(
            engine,
            format!(
                "same-mesh connections need every structure to be one or the storage-area \
                 connection ({admitted} of {structures} admitted)"
            ),
        );
    }
    let pool = if connection && storage == 1 {
        bundle
            .h5
            .compound_strings(STORAGE, &["Name"])?
            .first()
            .and_then(|row| row.first())
            .cloned()
    } else {
        None
    };
    Ok(Ok(Route {
        engine,
        accounts_structures: admitted != 0 && admitted == structures,
        accounts_storage_areas: pool.is_some(),
        accounts_lateral_inflows: pool.is_some_and(|pool| inflows_enter_pool(bundle, &pool)),
        accounts_calibration_regions: allow_calibration_regions
            && model.writes_calibration_regions(),
        accounts_breach: model.has_breach(),
        counts: RouteCounts {
            same_mesh,
            pools: u64::from(connection),
            ..RouteCounts::default()
        },
        detail: if connection && same_mesh != 0 {
            format!(
                "one 2D flow area with one gated storage-area connection and {same_mesh} \
                 same-mesh SA/2D connection(s)"
            )
        } else if connection {
            "one 2D flow area with one gated storage-area connection".into()
        } else if same_mesh != 0 {
            format!("one 2D flow area with {same_mesh} same-mesh SA/2D connection(s)")
        } else {
            "one 2D flow area".into()
        },
    }))
}

/// The direct route builder and the SWE runner enforce the same opt-in.
pub(crate) fn swe_rain_refusal(gridded: bool, allowed: bool) -> Option<Refusal> {
    (gridded && !allowed).then(|| {
        refusal(
            UNQUALIFIED_RAIN,
            "SWE-ELM gridded rainfall requires --allow-unqualified-feature event.2d_rainfall",
            "P4",
        )
    })
}

/// The peak water surface and depth of one 2D area, in memory (`Switches::envelope_only`).
///
/// The arrays are shared, not copied, by every clone. A cell's values are those of the
/// `Maximum Water Surface` summary dataset, whose float32 records they hold exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct AreaEnvelope {
    pub area: String,
    /// Per physical cell: the highest recorded water surface, ft (the bed of a cell that
    /// stayed dry).
    pub maximum_water_surface: std::sync::Arc<[f64]>,
    /// Per physical cell: when, in days from the simulation start.
    pub maximum_days: std::sync::Arc<[f32]>,
    /// Per physical cell: that water surface above the cell's lowest point, ft; 0 when dry.
    pub maximum_depth: std::sync::Arc<[f64]>,
    /// Largest absolute incident face speed, ft/s, for campaign packs.
    pub maximum_incident_speed: Option<std::sync::Arc<[f32]>>,
}

/// What a run of [`solve_with`] ended with.
#[derive(Debug)]
pub enum Outcome {
    Solved(Box<Solved>),
    /// An opt-in slab run (`FAST_UNSTEADY_STATE_OUT`) wrote its state here. It covers a part of
    /// the window and has no result.
    SlabState(std::path::PathBuf),
}

impl From<Solved> for Outcome {
    fn from(solved: Solved) -> Self {
        Self::Solved(Box::new(solved))
    }
}

impl Outcome {
    /// The completed solve; a slab run is an error to a caller that needs a result.
    pub fn solved(self) -> Result<Solved, String> {
        match self {
            Self::Solved(solved) => Ok(*solved),
            Self::SlabState(path) => Err(format!(
                "{UNQUALIFIED_SLAB_CHECKPOINT}: the slab run wrote {} and has no result",
                path.display()
            )),
        }
    }
}

/// A completed 2D solve.
#[derive(Debug, Default)]
pub struct Solved {
    pub tree: ResultsTree,
    pub restart_output: Option<RestartOutput>,
    /// Engine (and, for SWE-ELM, result collection) wall time in seconds.
    pub run_s: f64,
    /// The correction solver used, as the oracles name it.
    pub linear_solver: &'static str,
    /// The native-defect corrections this run applied (a requested correction that the route
    /// never exercises is not listed).
    pub corrections: Vec<&'static str>,
    /// Warnings about written outputs that rest on an assumption no HEC-RAS run has confirmed
    /// (today: the normal-depth line `Stage` under rain, when a flow threshold decided it).
    pub warnings: Vec<String>,
    /// The assumption switches in force (`crate::assumed_rules`); only the diffusion-wave
    /// 2D engine reads them.
    pub assumption_switches: Vec<&'static str>,
    /// Same-mesh crest tables read above their last knot; `None` without a same-mesh
    /// connection.
    pub same_mesh_cap_rows: Option<crate::same_mesh_link::CapRowReads>,
    /// Unqualified features the run itself reached, which `capabilities` cannot predict (a
    /// Courant step of 0.288 s or less, [`UNQUALIFIED_SHORT_STEP`], under the Courant switch).
    pub unqualified_used: Vec<&'static str>,
    /// The hours of [`crate::bench_window::STOP_AFTER_HOURS_ENV`] when it cut the run short.
    pub truncated_hours: Option<f64>,
    /// What this solve's own linear solvers reused, whatever ran beside it.
    pub spd_reuse: fast_unsteady_linalg::spd_reuse::CacheStats,
    /// The direct solver's analyses, factorizations and solves.
    pub solver_work: fast_unsteady_linalg::spd_reuse::WorkStats,
    /// The peak of each area, in an envelope-only run (else empty).
    pub envelopes: Vec<AreaEnvelope>,
    /// How the run came by its warmed-up state; `None` without [`Switches::warmup_fork`].
    pub warmup: Option<crate::swe_elm::warmup_fork::Warmup>,
    /// The steps that did not converge at first; `None` on a 1D-2D coupled route, which always
    /// accepts them as HEC-RAS does.
    pub redone: Option<crate::RedoneSteps>,
    pub substep: Option<(crate::dw_substep::Config, crate::dw_substep::Stats)>,
}

/// The line-stage warnings of every 2D area of a run.
#[cfg(any(feature = "faer", feature = "mkl-link"))]
fn line_stage_warnings(areas: &[crate::model::AreaOutput]) -> Vec<String> {
    areas
        .iter()
        .flat_map(crate::model::AreaOutput::line_stage_warnings)
        .collect()
}

/// The warnings of a standalone diffusion-wave run: [`line_stage_warnings`], the areas whose
/// water balance is off, and the steps that did not converge; and the record of those steps.
#[cfg(any(feature = "faer", feature = "mkl-link"))]
fn area_warnings(
    model: &Model,
    areas: &[crate::model::AreaOutput],
) -> (Vec<String>, Option<crate::RedoneSteps>) {
    let mut warnings = line_stage_warnings(areas);
    let named = model.geometry.areas.iter().zip(areas);
    warnings.extend(named.filter_map(|(area, output)| output.volume_warning(&area.name)));
    let redone = redone_steps(model, areas);
    warnings.extend(redone.as_ref().and_then(crate::RedoneSteps::warning));
    (warnings, redone)
}

/// The record of the steps that did not converge at first: every area steps with the others and
/// holds the same one.
pub(crate) fn redone_steps(
    model: &Model,
    areas: &[crate::model::AreaOutput],
) -> Option<crate::RedoneSteps> {
    let mut redone = areas.first()?.redone.clone();
    redone.follows_ras = model.redo_halvings == 0;
    Some(redone)
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
type MakeSolver = fn() -> Box<dyn LinearSolver>;

#[cfg(feature = "mkl-link")]
#[link(name = "mkl_rt")]
unsafe extern "C" {
    fn MKL_Set_Num_Threads_Local(n: i32) -> i32;
}

/// Holds oneMKL at a fixed thread count on the calling thread for a 2D MKL solve, as the
/// parity runs do (the native baselines are one-core, and 2D results are bitwise only at a
/// fixed core count). The DW and SWE-ELM PARDISO modes do not pin threads themselves, so without
/// this the result would depend on `MKL_NUM_THREADS` in the caller's environment.
#[cfg(feature = "mkl-link")]
struct FixedMklThreads(i32);

#[cfg(feature = "mkl-link")]
impl FixedMklThreads {
    fn new(threads: usize) -> Self {
        fast_unsteady_linalg::mkl_sequential_layer();
        let threads = i32::try_from(threads).unwrap_or(1);
        // SAFETY: plain oneMKL service call; the previous thread-local value is restored on drop.
        Self(unsafe { MKL_Set_Num_Threads_Local(threads) })
    }
}

#[cfg(feature = "mkl-link")]
impl Drop for FixedMklThreads {
    fn drop(&mut self) {
        // SAFETY: restores the value returned by the call in `new`.
        unsafe { MKL_Set_Num_Threads_Local(self.0) };
    }
}

/// oneMKL threads a 2D MKL solve of `engine` on a mesh of `cells` cells uses (the CLI reports
/// it): the count the process asked for ([`fast_unsteady_linalg::request_mkl_threads`]) on the
/// standalone diffusion-wave engine, at most [`DW_SMALL_MESH_THREADS`] below
/// [`DW_THREADS_MIN_CELLS`] cells, and, from [`SWE_MKL_THREADS_MIN_CELLS`] cells, on the standalone
/// SWE-ELM and SWE-LIA engines. One on every other engine.
///
/// [`SWE_MKL_THREADS_ENV`] overrides the mesh rule of the SWE engines. The requested count is one
/// by default (`--threads 1`), so a default run keeps one-thread oneMKL everywhere.
pub fn mkl_threads(engine: Engine, cells: Option<u64>) -> usize {
    mkl_threads_for(
        engine,
        cells,
        fast_unsteady_linalg::mkl_threads(),
        std::env::var(SWE_MKL_THREADS_ENV).ok().as_deref(),
    )
}

/// The SWE oneMKL solves under `--threads N`: `0`, `off`, `false` or `no` keeps them on one
/// thread, `1`, `on`, `true` or `yes` gives them the N threads on a mesh of any size.
pub const SWE_MKL_THREADS_ENV: &str = "FAST_UNSTEADY_2D_SWE_MKL_THREADS";

/// Smallest mesh whose SWE oneMKL solves follow `--threads N`. On the 4,026-cell BaldEagle p19
/// eight threads were 1.3 times slower than one.
pub const SWE_MKL_THREADS_MIN_CELLS: u64 = 50_000;

/// Smallest mesh whose diffusion-wave loops and oneMKL solves take more than
/// [`DW_SMALL_MESH_THREADS`] threads.
pub const DW_THREADS_MIN_CELLS: u64 = 10_000;

/// Most threads of the diffusion-wave loops and oneMKL solves below [`DW_THREADS_MIN_CELLS`] cells. BaldEagle p19 took
/// longer on eight threads than on four: a loop over a few thousand cells is shorter than the time
/// the last workers take to wake.
pub const DW_SMALL_MESH_THREADS: usize = 4;

/// Threads the loops of a standalone diffusion-wave solve on `cells` cells use when `requested`
/// are asked for. The results do not depend on them.
pub fn dw_loop_threads(cells: usize, requested: usize) -> usize {
    if (cells as u64) < DW_THREADS_MIN_CELLS {
        requested.min(DW_SMALL_MESH_THREADS)
    } else {
        requested
    }
}

fn mkl_threads_for(
    engine: Engine,
    cells: Option<u64>,
    requested: usize,
    swe_switch: Option<&str>,
) -> usize {
    let swe = || match swe_switch.map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => cells.is_some_and(|n| n >= SWE_MKL_THREADS_MIN_CELLS),
    };
    match engine {
        Engine::DiffusionWave => {
            cells.map_or(requested, |n| dw_loop_threads(n as usize, requested))
        }
        Engine::SweElm | Engine::SweLia if swe() => requested,
        _ => 1,
    }
}

#[cfg(test)]
mod mkl_threads_tests {
    use super::{
        DW_THREADS_MIN_CELLS, Engine, SWE_MKL_THREADS_MIN_CELLS, dw_loop_threads, mkl_threads_for,
    };

    const LARGE: Option<u64> = Some(SWE_MKL_THREADS_MIN_CELLS);
    const SMALL: Option<u64> = Some(SWE_MKL_THREADS_MIN_CELLS - 1);

    #[test]
    fn large_standalone_2d_meshes_take_the_requested_count() {
        for engine in [Engine::DiffusionWave, Engine::SweElm, Engine::SweLia] {
            assert_eq!(mkl_threads_for(engine, LARGE, 1, None), 1);
            assert_eq!(mkl_threads_for(engine, LARGE, 8, None), 8);
        }
    }

    #[test]
    fn small_swe_meshes_stay_on_one_thread() {
        for cells in [SMALL, None] {
            assert_eq!(mkl_threads_for(Engine::SweElm, cells, 8, None), 1);
            assert_eq!(mkl_threads_for(Engine::SweLia, cells, 8, None), 1);
            assert_eq!(mkl_threads_for(Engine::DiffusionWave, cells, 8, None), 8);
        }
    }

    #[test]
    fn small_diffusion_wave_meshes_take_few_threads() {
        let cells = DW_THREADS_MIN_CELLS;
        for (cells, expected) in [(cells - 1, 4), (cells, 8)] {
            let mkl = |asked| mkl_threads_for(Engine::DiffusionWave, Some(cells), asked, None);
            assert_eq!(mkl(8), expected);
            assert_eq!(mkl(2), 2);
            assert_eq!(dw_loop_threads(cells as usize, 8), expected);
            assert_eq!(dw_loop_threads(cells as usize, 2), 2);
        }
    }

    #[test]
    fn the_switch_overrides_the_mesh_rule_of_the_swe_engines_only() {
        for off in ["0", "off", "FALSE", "no"] {
            assert_eq!(mkl_threads_for(Engine::SweElm, LARGE, 8, Some(off)), 1);
            assert_eq!(mkl_threads_for(Engine::SweLia, LARGE, 8, Some(off)), 1);
            assert_eq!(
                mkl_threads_for(Engine::DiffusionWave, LARGE, 8, Some(off)),
                8
            );
        }
        assert_eq!(mkl_threads_for(Engine::SweElm, SMALL, 8, Some("on")), 8);
        assert_eq!(mkl_threads_for(Engine::SweElm, SMALL, 1, Some("on")), 1);
    }
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
fn dw_solver(backend: Backend) -> Result<(MakeSolver, &'static str), String> {
    match backend.method() {
        #[cfg(feature = "mkl-link")]
        LinearMethod::Mkl => Ok((crate::dw::mkl_solver, "mkl-pardiso-native-spd")),
        #[cfg(feature = "faer")]
        LinearMethod::Faer => Ok((crate::dw::faer_mesh_solver, "faer-sparse-cholesky")),
        LinearMethod::Amg => Ok((crate::dw::amg_solver, "amg-spd")),
        #[cfg(feature = "gpu-amg")]
        LinearMethod::GpuAmg => Ok((
            crate::dw::gpu_amg_solver,
            match backend.target() {
                ExecutionTarget::Host => "gpu-amg-spd",
                ExecutionTarget::CudaResident => "gpu-amg-dw-vram",
            },
        )),
        #[allow(unreachable_patterns)]
        _ => Err(format!(
            "2D backend {} is unavailable in this build",
            backend.name()
        )),
    }
}

/// The key a run with the CPU Jacobi solver lists among its unqualified features.
pub const UNQUALIFIED_CPU_JACOBI: &str = "solver.cpu_swe_jacobi";

/// Certified PCG is the default on standalone CPU SWE-ELM. Other forms retain their
/// original backend unless the experimental solver is explicitly requested.
#[cfg(any(feature = "faer", feature = "mkl-link"))]
fn cpu_jacobi(
    engine: Engine,
    backend: Backend,
    threads: usize,
    direct: bool,
) -> Result<Option<fast_unsteady_linalg::jacobi::JacobiOptions>, String> {
    use fast_unsteady_linalg::jacobi::{self, Scope};
    let cpu = matches!(backend, Backend::Faer | Backend::Mkl);
    if direct {
        return if cpu {
            Ok(None)
        } else {
            Err("--linear-solver direct requires faer or mkl".into())
        };
    }
    let default = cpu && engine == Engine::SweElm;
    let Some((scope, options)) = jacobi::request(
        |name| {
            std::env::var(name)
                .ok()
                .or_else(|| (name == jacobi::SWE_JACOBI_ENV && default).then(|| "1".into()))
        },
        threads,
    )?
    else {
        return Ok(None);
    };
    let on = match engine {
        Engine::SweElm | Engine::SweLia | Engine::CoupledSweElm => true,
        Engine::DiffusionWave => scope == Scope::SweAndDiffusionWave,
        _ => false,
    };
    if !on {
        return Ok(None);
    }
    if !cpu || (engine == Engine::DiffusionWave && backend != Backend::Faer) {
        return Err(format!(
            "{UNQUALIFIED_CPU_JACOBI}: {} cannot use {}",
            jacobi::SWE_JACOBI_ENV,
            backend.name()
        ));
    }
    #[cfg(feature = "faer")]
    if engine == Engine::DiffusionWave {
        let _ = crate::dw::JACOBI.set(options);
    }
    Ok(Some(options))
}

/// Behaviours that no HEC-RAS result covers yet; all off by default.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Switches {
    /// Write only the extrema of a standalone 2D engine and their times, and hand the peaks
    /// back in memory ([`Solved::envelopes`]).
    pub envelope_only: bool,
    /// Retain each area's in-memory peaks alongside any output profile for a campaign pack.
    pub collect_envelopes: bool,
    /// Take the initial-condition warm-up of a fixed-step SWE-ELM plan from a storm of the same
    /// ensemble whose warm-up is identical, or leave it for the others
    /// (`swe_elm::warmup_fork`). The results do not change.
    pub warmup_fork: bool,
    /// Require the selected CPU direct solver, including on SWE-ELM.
    pub force_direct: bool,
    /// Apply the diffusion-wave first-output-row rule of imposed-flow lines also in the cases
    /// without a retained result: an area without a connection in a plan with warmup steps, or
    /// with a zero ramp. The SWE-ELM route has its own first-row handling.
    pub unverified_first_row: bool,
    /// Carry on past a Courant step of 0.288 s or less instead of stopping
    /// ([`UNQUALIFIED_SHORT_STEP`]). Only the run with the Courant switch on reads it.
    pub allow_short_step: bool,
    /// Admit experimental gridded rainfall on the SWE-ELM route.
    pub allow_swe_rain: bool,
    /// Experimental standalone SWE-ELM compositions.
    pub swe_gates: admission::GateSet,
    /// Read an opted-in area-wide precipitation record in the SWE driver.
    pub allow_swe_area_rain: bool,
    /// Route an opted-in storage-connection breach in the SWE driver.
    pub allow_swe_breach: bool,
    /// Route an opted-in breach of a lateral weir from a river reach into a diffusion-wave area.
    pub allow_lateral_breach: bool,
    /// Read stepped same-mesh crest faces above their last knot in the SWE driver.
    pub allow_swe_crest_extension: bool,
    /// Admit experimental hybrid or resident GPU pressure solves ([`UNQUALIFIED_GPU_SWE`]).
    pub gpu_swe: bool,
    /// Allow CPU AMG on standalone SWE-ELM despite measured differences from HEC-RAS.
    pub amg_swe: bool,
    /// Test the volume residual of the dry cells too ([`UNQUALIFIED_STRICT_VOLUME`]).
    pub strict_volume: bool,
    /// Experimental local time refinement. Only an explicit grant sets it.
    pub dw_local_substep: bool,
    /// The physics to solve. In the library the switch is itself the request; the command line
    /// asks for the mode's opt-in key as well.
    pub physics: PhysicsMode,
    /// Accept every step as HEC-RAS 7.0.2 does, also one that did not converge, instead of
    /// taking that one again in smaller pieces ([`FOLLOW_RAS_EXACTLY_FLAG`]).
    pub follow_ras_exactly: bool,
    /// Optional `--stop-after-hours` cap from the CLI (takes precedence over
    /// `FAST_UNSTEADY_STOP_AFTER_HOURS`).
    pub stop_after_hours: Option<f64>,
}

impl Switches {
    /// Whether the switch or its environment form ([`crate::FOLLOW_RAS_EXACTLY_ENV`]) asks to
    /// follow HEC-RAS also in the steps that do not converge.
    pub fn follows_ras_exactly(&self) -> bool {
        self.follow_ras_exactly || crate::pieces::follow_ras_exactly_from_env()
    }
}

/// Refuse a diagnostic this run cannot give: a volume test its loop does not have, a water balance
/// it does not book, or a probe setting. The error opens with one of [`DIAGNOSTIC_KEYS`].
/// [`solve_with`] starts with it; a caller that creates a file before the solve asks first.
pub fn refuse_diagnostics(
    engine: Engine,
    backend: Backend,
    switches: &Switches,
) -> Result<(), String> {
    crate::step_stats::refuse_probe_settings()?;
    if switches.dw_local_substep
        && (engine != Engine::DiffusionWave || backend.is_amg() || switches.follows_ras_exactly())
    {
        return Err(format!(
            "{}: requires standalone CPU direct diffusion wave without --follow-ras-exactly",
            crate::dw_substep::KEY
        ));
    }
    if crate::dw::strict_volume(switches.strict_volume)? {
        let other = if engine != Engine::DiffusionWave {
            Some(engine.name())
        } else if backend.is_resident() {
            Some("the VRAM-resident engine")
        } else {
            None
        };
        if let Some(other) = other {
            return Err(format!(
                "{UNQUALIFIED_STRICT_VOLUME}: only the standalone 2D diffusion wave on the host \
                 can test its dry cells for convergence, not {other}"
            ));
        }
    }
    if !engine.standalone() {
        crate::volume_balance::refuse(engine.name())?;
    }
    Ok(())
}

/// Refuse a correction that the engine, the solver or the plan does not have, so that no run seems
/// corrected ([`crate::corrections::refuse`]). `capabilities` and `solve` both ask before a file is
/// begun. The plan is the model the router read for this bundle; without one, and in every solve,
/// the engine asks again once it has its model.
pub fn refuse_corrections(
    bundle: &Bundle,
    engine: Engine,
    backend: Option<Backend>,
    corrections: crate::corrections::Corrections,
) -> Result<(), String> {
    crate::corrections::refuse(Some(engine), corrections)?;
    if !corrections.drying_cell_mass {
        return Ok(());
    }
    let gap = if backend.is_some_and(Backend::is_resident) {
        Some("the VRAM-resident engine")
    } else {
        ROUTED_MODEL.with(|routed| match &*routed.borrow() {
            Some((instance, model)) if *instance == bundle.instance() => {
                model.drying_correction_gap()
            }
            _ => None,
        })
    };
    gap.map_or(Ok(()), |gap| {
        Err(crate::corrections::drying_cell_mass_refusal(gap))
    })
}

/// Take some steps of a plan and record them ([`crate::step_stats::Probe`]). What a probe computes
/// is not the plan, so this returns only how it ended, at the end of the plan too, and writes
/// nothing but the record. It is refused in a [`crate::hydro::Handoff`].
#[cfg(any(feature = "faer", feature = "mkl-link"))]
pub fn probe(
    bundle: &Bundle,
    engine: Engine,
    backend: Backend,
    threads: usize,
    dw_opt_ins: crate::dw::DwOptIns,
    switches: Switches,
    probe: crate::step_stats::Probe,
) -> Result<String, String> {
    // Before anything else, so that no refusal leaves a linked solve waiting.
    crate::hydro::refuse_probe()?;
    if !engine.standalone() {
        return Err(format!(
            "{PROBE_ROUTE_KEY}: {} neither records its steps nor stops before the end of the plan",
            engine.name()
        ));
    }
    // A slab run has no record to give, and a state file or a balance would pass for one of the plan.
    if crate::model::slab::Checkpoints::from_env()?.is_active() {
        return Err(format!(
            "{PROBE_ROUTE_KEY}: a probe does not go with slab checkpoints"
        ));
    }
    crate::volume_balance::refuse("a probe")?;
    let _probing = crate::step_stats::Probing::begin(probe);
    let corrections = Default::default();
    match solve_with(
        bundle,
        engine,
        backend,
        threads,
        corrections,
        dw_opt_ins,
        switches,
    ) {
        Err(e) => match e.find(crate::step_stats::PROBE_COMPLETE) {
            Some(at) => Ok(e[at..].to_owned()),
            None => Err(e),
        },
        // No loop returns its output to a probe; one that did would have recorded nothing.
        Ok(_) => Err(format!(
            "{PROBE_ROUTE_KEY}: {} ran without a record",
            engine.name()
        )),
    }
}

/// Names [`Switches::warmup_fork`] in errors.
pub const WARMUP_FORK: &str = "run.warmup_fork";
/// The command-line flag for [`Switches::follow_ras_exactly`].
pub const FOLLOW_RAS_EXACTLY_FLAG: &str = "--follow-ras-exactly";
/// The command-line flag for `Switches::unverified_first_row`.
pub const UNVERIFIED_FIRST_ROW_FLAG: &str = "--experimental-first-row-rule";
/// The key a run with that switch lists among its unqualified features.
pub const UNVERIFIED_FIRST_ROW_KEY: &str = "output.first_row_rule_unverified";

/// Read peaks from the same unrounded summaries for every profile. A pack alongside
/// full or slim output must not add any datasets to the per-storm HDF.
pub(crate) fn result_with_peaks(
    model: &Model,
    outputs: &[crate::model::AreaOutput],
    switches: Switches,
    full: impl FnOnce() -> Result<ResultsTree, String>,
) -> Result<(ResultsTree, Vec<AreaEnvelope>), String> {
    use fast_unsteady_h5::build::{attr_str, f32_dataset};
    use fast_unsteady_results::twod::{Extremum, add_restarted_area_summary};
    let _phase = crate::phases::enter(crate::phases::Phase::Results);
    let mut tree = if switches.envelope_only {
        ResultsTree::default()
    } else {
        full()?
    };
    let mut envelopes = Vec::new();
    if !switches.envelope_only && !switches.collect_envelopes {
        return Ok((tree, envelopes));
    }
    for (area, output) in model.geometry.areas.iter().zip(outputs) {
        let summary = output.summary.as_ref().ok_or("missing area summary")?;
        // The earliest time breaks ties between absolute incident face speeds.
        let mut speed = vec![Extremum::default(); area.mesh.physical_cell_count];
        for (face, peak) in area.mesh.faces.iter().zip(&summary.maximum_velocity) {
            for cell in face.cells {
                if let Some(best) = speed.get_mut(cell) {
                    let value = peak.value.abs();
                    if value > best.value || (value == best.value && peak.days < best.days) {
                        *best = Extremum {
                            value,
                            days: peak.days,
                        };
                    }
                }
            }
        }
        let count = area.mesh.physical_cell_count;
        let peaks = &summary.maximum_stage[..count];
        envelopes.push(AreaEnvelope {
            area: area.name.clone(),
            maximum_water_surface: peaks.iter().map(|peak| peak.value).collect(),
            maximum_days: peaks.iter().map(|peak| peak.days).collect(),
            maximum_depth: peaks
                .iter()
                .zip(&area.mesh.cells)
                .map(|(peak, cell)| (peak.value - f64::from(cell.minimum_elevation)).max(0.0))
                .collect(),
            maximum_incident_speed: switches
                .collect_envelopes
                .then(|| speed.iter().map(|x| x.value as f32).collect()),
        });
        if switches.envelope_only {
            add_restarted_area_summary(&mut tree, &area.name, summary)?;
            let values: Vec<_> = speed
                .iter()
                .map(|x| x.value as f32)
                .chain(speed.iter().map(|x| x.days))
                .collect();
            tree.datasets.push(f32_dataset(
                &format!(
                    "{}/2D Flow Areas/{}/Maximum Incident Face Speed",
                    fast_unsteady_results::BASE_SUMMARY,
                    area.name
                ),
                &[2, speed.len() as u64],
                &values,
                vec![attr_str("Row0", "ft/s"), attr_str("Row1", "days")],
            ));
        }
    }
    if switches.envelope_only {
        tree.datasets.retain(|d| {
            matches!(
                d.name.rsplit('/').next(),
                Some(
                    "Maximum Water Surface"
                        | "Minimum Water Surface"
                        | "Maximum Face Velocity"
                        | "Maximum Incident Face Speed"
                )
            )
        });
    }
    Ok((tree, envelopes))
}

/// Run a routed 2D plan. SWE-ELM shares its face and fit loops, and diffusion wave its
/// face, cell and row loops, among `threads` threads (one: serial); the result is the
/// one-thread result bit for bit, and the linear solver's threads are set apart from this.
#[cfg(any(feature = "faer", feature = "mkl-link"))]
pub fn solve(
    bundle: &Bundle,
    engine: Engine,
    backend: Backend,
    threads: usize,
    corrections: crate::corrections::Corrections,
    dw_opt_ins: crate::dw::DwOptIns,
) -> Result<Solved, String> {
    solve_with(
        bundle,
        engine,
        backend,
        threads,
        corrections,
        dw_opt_ins,
        Switches::default(),
    )?
    .solved()
}

/// `solve` with the opt-in switches. No run ends the calling process.
#[cfg(any(feature = "faer", feature = "mkl-link"))]
pub fn solve_with(
    bundle: &Bundle,
    engine: Engine,
    backend: Backend,
    threads: usize,
    corrections: crate::corrections::Corrections,
    dw_opt_ins: crate::dw::DwOptIns,
    switches: Switches,
) -> Result<Outcome, String> {
    if let Some(refused) = switches.physics.refusal(|_| true) {
        return Err(format!("{}: {}", refused.key, refused.detail));
    }
    crate::corrections::refuse(Some(engine), corrections)?;
    // An SI plan is computed in US Customary units, as HEC-RAS computes it
    // ([`fast_unsteady_bundle::units`]), and written in SI units: the rows streamed during the
    // run by the stage, everything else by one pass over the finished tree.
    let si = si_plan(bundle, engine, &switches)?;
    let reuse = std::sync::Arc::new(fast_unsteady_linalg::spd_reuse::Counters::default());
    let run = || {
        reuse.install(|| {
            run_engine(
                bundle,
                engine,
                backend,
                threads,
                corrections,
                dw_opt_ins,
                switches,
            )
        })
    };
    let phase = crate::phases::enter(crate::phases::Phase::Session);
    let mut outcome = if si {
        fast_unsteady_h5::stage::converting_rows(
            fast_unsteady_results::si::streamed_row_factor,
            run,
        )
    } else {
        run()
    }?;
    drop(phase);
    if let Outcome::Solved(solved) = &mut outcome {
        solved.spd_reuse = reuse.stats();
        solved.solver_work = reuse.work();
        if si {
            fast_unsteady_results::si::to_si(&mut solved.tree)?;
        }
    }
    Ok(outcome)
}

/// Whether `bundle` is an SI plan, which only the standalone diffusion-wave and SWE-ELM engines
/// run. The outputs with no SI form are refused here, before the run: restart files, the
/// envelope-only profile and the slab checkpoint hold US Customary values.
#[cfg(any(feature = "faer", feature = "mkl-link"))]
fn si_plan(bundle: &Bundle, engine: Engine, switches: &Switches) -> Result<bool, String> {
    match UnitSystem::of(&bundle.summary.units_system) {
        Some(UnitSystem::UsCustomary) => Ok(false),
        Some(UnitSystem::Si) => {
            if !matches!(engine, Engine::DiffusionWave | Engine::SweElm) {
                return Err(format!(
                    "{}: an SI Units plan is solved only on the standalone 2D diffusion-wave and \
                     SWE-ELM routes, not {}",
                    fast_unsteady_bundle::capability::SI_UNITS_KEY,
                    engine.name()
                ));
            }
            if switches.envelope_only || switches.collect_envelopes {
                return Err(format!(
                    "{}: envelope and campaign output is not written in SI units",
                    fast_unsteady_bundle::capability::SI_UNITS_KEY
                ));
            }
            crate::hydro::refuse_si()?;
            Ok(true)
        }
        None => Err(format!(
            "units.other: units system {:?}",
            bundle.summary.units_system
        )),
    }
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
fn run_engine(
    bundle: &Bundle,
    engine: Engine,
    backend: Backend,
    threads: usize,
    corrections: crate::corrections::Corrections,
    dw_opt_ins: crate::dw::DwOptIns,
    switches: Switches,
) -> Result<Outcome, String> {
    if (switches.envelope_only || switches.collect_envelopes)
        && !matches!(
            engine,
            Engine::DiffusionWave | Engine::SweElm | Engine::SweLia
        )
    {
        return Err(format!(
            "envelope or campaign output requires a standalone 2D plan, not {}",
            engine.name()
        ));
    }
    refuse_diagnostics(engine, backend, &switches)?;
    refuse_corrections(bundle, engine, Some(backend), corrections)?;
    // A backend the engine cannot run is refused here as well as by the dispatcher, so a caller
    // that skips the capability report gets the same verdict.
    if let Some(refused) = admission::solver_refusal_with_amg_swe(engine, backend, switches.amg_swe)
    {
        return Err(format!("{}: {}", refused.key, refused.detail));
    }
    // Callers that skip the capability report must not get results missing the regions' output.
    let regions = calibration_regions(bundle)?;
    // The diffusion-wave 2D-only path decides on the model it reads, below.
    if regions > 0
        && !engine.writes_calibration_regions()
        && !(switches.swe_gates.contains(Gate::SweRegions) && engine == Engine::SweElm)
    {
        return Err(format!(
            "{}: {regions} land-cover calibration region(s); this path does not write their 'Calibration Regions' output",
            engine.name()
        ));
    }
    // CLI `--stop-after-hours` takes precedence over `FAST_UNSTEADY_STOP_AFTER_HOURS`.
    let stop_after = match switches.stop_after_hours {
        Some(hours) => Some(hours),
        None => crate::bench_window::stop_after_hours_from_env()?,
    };
    #[cfg(feature = "mkl-link")]
    let _mkl_threads = (backend.method() == LinearMethod::Mkl)
        .then(|| FixedMklThreads::new(mkl_threads(engine, physical_cells(bundle).ok())));
    let pcg = cpu_jacobi(engine, backend, threads, switches.force_direct)?;
    let jacobi = pcg.is_some();
    let start = std::time::Instant::now();
    match engine {
        Engine::DiffusionWave => {
            let (make, name) = match backend {
                #[cfg(feature = "faer")]
                Backend::Faer if jacobi => (crate::dw::jacobi_solver as MakeSolver, "jacobi-pcg"),
                _ => dw_solver(backend)?,
            };
            let mut model = match take_model(bundle) {
                Some(model) => model,
                None => Model::read(bundle)?,
            };
            if let Some(seconds) = crate::step_stats::forcing_start() {
                model.advance_forcing(seconds);
            }
            if regions > 0 && !model.writes_calibration_regions() {
                return Err(format!(
                    "{}: {regions} land-cover calibration region(s); this plan form does not write their 'Calibration Regions' output",
                    engine.name()
                ));
            }
            if corrections.drying_cell_mass
                && let Some(gap) = model.drying_correction_gap()
            {
                return Err(crate::corrections::drying_cell_mass_refusal(gap));
            }
            model.corrections = corrections;
            model.rules = crate::assumed_rules::AssumedRules::from_env()?;
            model.set_dw_opt_ins(dw_opt_ins);
            model.unverified_first_row = switches.unverified_first_row;
            model.strict_volume = switches.strict_volume;
            if switches.dw_local_substep {
                model.check_substep()?;
                if corrections.drying_cell_mass {
                    return Err(format!(
                        "{}: incompatible drying correction",
                        crate::dw_substep::KEY
                    ));
                }
                model.substep = Some(crate::dw_substep::Config::from_env()?);
            }
            model.redo_halvings = crate::pieces::halvings(switches.follows_ras_exactly());
            let cells = model.geometry.areas.iter();
            let cells = cells.map(|area| area.mesh.physical_cell_count).sum();
            let threads = dw_loop_threads(cells, threads);
            model.hydraulic_threads = threads;
            // Before any reader of the window (restart targets, clocks, result axes).
            let mut truncated_hours = None;
            if let Some(hours) = stop_after {
                let end = if model.native_courant.is_some() {
                    crate::bench_window::capped_end_courant(model.start, model.end, hours)?
                } else {
                    crate::bench_window::capped_end_step_aligned(
                        model.start,
                        model.end,
                        model.base_step,
                        hours,
                    )?
                };
                model.end = end;
                truncated_hours = Some(hours);
            }
            let writer = crate::restart_output::Writer::prepare(bundle, &mut model);
            if crate::reference_output::requested()? {
                model.enable_reference_output_if_supported(
                    bundle,
                    crate::reference_output::explicitly_requested()?,
                )?;
            }
            // ND-1 (the face Courant record) exists only under Courant stepping, ND-2 (withdrawals)
            // on every step, and ND-3 (the gravity of an SI plan) only in the SWE-ELM equations.
            let courant = model.native_courant.is_some();
            let applied = if courant || corrections.bc_withdrawal_volume {
                crate::corrections::Corrections {
                    face_courant_record: courant && corrections.face_courant_record,
                    si_swe_gravity: false,
                    ..corrections
                }
                .applied()
            } else {
                crate::corrections::Corrections {
                    drying_cell_mass: corrections.drying_cell_mass,
                    ..Default::default()
                }
                .applied()
            };
            let mut unqualified_used = Vec::new();
            unqualified_used.extend(jacobi.then_some(UNQUALIFIED_CPU_JACOBI));
            let substep;
            if switches.dw_local_substep {
                unqualified_used.push(crate::dw_substep::KEY);
            }
            if switches.strict_volume {
                unqualified_used.push(UNQUALIFIED_STRICT_VOLUME);
            }
            let envelopes;
            // Slab checkpoints (`model::slab`), all off unless their variables are set.
            // Refused rather than ignored where the hooks are not wired in.
            let checkpoints = crate::model::slab::Checkpoints::from_env()?;
            if checkpoints.is_active() && (model.native_courant.is_none() || backend.is_resident())
            {
                return Err(
                    "slab checkpoints apply only to the Courant-stepped CPU diffusion wave".into(),
                );
            }
            if checkpoints.alters_results() {
                unqualified_used.push(UNQUALIFIED_SLAB_CHECKPOINT);
            }
            if model.write_warmup && backend.is_resident() {
                return Err(format!(
                    "{HDF_OUTPUT_FLAG}: {HDF_WRITE_WARMUP} = True: the VRAM-resident backend does not write the warm-up rows; use a CPU solver"
                ));
            }
            let (run_s, tree, mut warnings, redone, restart_output) = if backend.is_resident() {
                // Explicitly selected experimental backend: it runs its qualifying
                // standalone fixed-step form or the run is refused. The hybrid solver is
                // never substituted.
                #[cfg(feature = "gpu-amg")]
                {
                    substep = None;
                    let host_steps = model.needs_device_areas();
                    if host_steps {
                        model.prepare_device_areas()?;
                    }
                    // The resident drivers read the state back at each planned save and
                    // capture the host checkpoint from it.
                    if model.native_courant.is_some() {
                        let dss = DssIntervals::read(bundle, 1)?;
                        let output = if host_steps {
                            model.run_native_courant(
                                crate::dw::amg_solver,
                                dss.hydrograph_seconds,
                                dss.profile_seconds,
                                switches.allow_short_step,
                            )?
                        } else {
                            model.try_run_courant_vram(
                                dss.hydrograph_seconds,
                                dss.profile_seconds,
                                switches.allow_short_step,
                                switches.envelope_only,
                            )?
                            .ok_or_else(|| {
                                "solver.vram_resident_unavailable: the loaded CUDA plugin lacks \
                                 an entry point this plan needs on the VRAM-resident \
                                 diffusion-wave path"
                                    .to_owned()
                            })?
                        };
                        if output.short_steps > 0 {
                            unqualified_used.push(UNQUALIFIED_SHORT_STEP);
                        }
                        unqualified_used.push(UNQUALIFIED_GPU_DW_VRAM);
                        let run_s = start.elapsed().as_secs_f64();
                        let restart_output = writer.map(|writer| {
                            writer.finish(bundle, &model, &output.areas[0].restart_checkpoints)
                        });
                        let (warnings, redone) = area_warnings(&model, &output.areas);
                        (
                            run_s,
                            {
                                let tree;
                                (tree, envelopes) =
                                    result_with_peaks(&model, &output.areas, switches, || {
                                        model.courant_result_tree(bundle, &output)
                                    })?;
                                tree
                            },
                            warnings,
                            redone,
                            restart_output,
                        )
                    } else if host_steps {
                        // Only the pattern is analysed by the host solver. DeviceArea
                        // owns the sole CUDA allocation and all volume solves.
                        let dss = DssIntervals::read(bundle, model.base_step)?;
                        let output = model.run_fixed_step_outputs_with_threads(
                            crate::dw::amg_solver,
                            dss.hydrograph_seconds,
                            threads,
                        )?;
                        unqualified_used.push(UNQUALIFIED_GPU_DW_VRAM);
                        let run_s = start.elapsed().as_secs_f64();
                        let restart_output = writer.map(|writer| {
                            writer.finish(bundle, &model, &output.areas[0].restart_checkpoints)
                        });
                        let (warnings, redone) = area_warnings(&model, &output.areas);
                        (
                            run_s,
                            {
                                let tree;
                                (tree, envelopes) =
                                    result_with_peaks(&model, &output.areas, switches, || {
                                        model.fixed_step_result_tree(bundle, &output)
                                    })?;
                                tree
                            },
                            warnings,
                            redone,
                            restart_output,
                        )
                    } else {
                        let dss = DssIntervals::read(bundle, model.base_step)?;
                        let output = model
                            .try_run_fixed_step_vram(
                                dss.hydrograph_seconds,
                                switches.envelope_only,
                            )?
                            .ok_or_else(|| {
                                "solver.vram_resident_unavailable: the loaded CUDA plugin lacks \
                                 an entry point this plan needs on the VRAM-resident \
                                 diffusion-wave path (internal connections or iteration cap)"
                                    .to_owned()
                            })?;
                        unqualified_used.push(UNQUALIFIED_GPU_DW_VRAM);
                        let run_s = start.elapsed().as_secs_f64();
                        let restart_output = writer.map(|writer| {
                            writer.finish(bundle, &model, &output.areas[0].restart_checkpoints)
                        });
                        let (warnings, redone) = area_warnings(&model, &output.areas);
                        (
                            run_s,
                            {
                                let tree;
                                (tree, envelopes) =
                                    result_with_peaks(&model, &output.areas, switches, || {
                                        model.fixed_step_result_tree(bundle, &output)
                                    })?;
                                tree
                            },
                            warnings,
                            redone,
                            restart_output,
                        )
                    }
                }
                #[cfg(not(feature = "gpu-amg"))]
                {
                    return Err(format!(
                        "2D backend {} is unavailable in this build",
                        backend.name()
                    ));
                }
            } else if model.native_courant.is_some() {
                // Courant steps need not divide the DSS interval; the tick clock checks the rest.
                let dss = DssIntervals::read(bundle, 1)?;
                let Some(output) = model.run_native_courant_with(
                    make,
                    dss.hydrograph_seconds,
                    dss.profile_seconds,
                    switches.allow_short_step,
                    &checkpoints,
                )?
                else {
                    // A slab run has written its state file; it has no result tree to hand back.
                    let slab = checkpoints.slab.ok_or("a run ended without its result")?;
                    return Ok(Outcome::SlabState(slab.state_out));
                };
                if output.short_steps > 0 {
                    unqualified_used.push(UNQUALIFIED_SHORT_STEP);
                }
                substep = model.substep.zip(output.areas[0].substep);
                let run_s = start.elapsed().as_secs_f64();
                let restart_output = writer.map(|writer| {
                    writer.finish(bundle, &model, &output.areas[0].restart_checkpoints)
                });
                let (warnings, redone) = area_warnings(&model, &output.areas);
                (
                    run_s,
                    {
                        let tree;
                        (tree, envelopes) =
                            result_with_peaks(&model, &output.areas, switches, || {
                                model.courant_result_tree(bundle, &output)
                            })?;
                        tree
                    },
                    warnings,
                    redone,
                    restart_output,
                )
            } else {
                let dss = DssIntervals::read(bundle, model.base_step)?;
                let output = model.run_fixed_step_outputs_with_threads(
                    make,
                    dss.hydrograph_seconds,
                    threads,
                )?;
                substep = model.substep.zip(output.areas[0].substep);
                let run_s = start.elapsed().as_secs_f64();
                let restart_output = writer.map(|writer| {
                    writer.finish(bundle, &model, &output.areas[0].restart_checkpoints)
                });
                let (warnings, redone) = area_warnings(&model, &output.areas);
                (
                    run_s,
                    {
                        let tree;
                        (tree, envelopes) =
                            result_with_peaks(&model, &output.areas, switches, || {
                                model.fixed_step_result_tree(bundle, &output)
                            })?;
                        tree
                    },
                    warnings,
                    redone,
                    restart_output,
                )
            };
            if truncated_hours.is_some() {
                unqualified_used.push(crate::bench_window::TRUNCATED_WINDOW_KEY);
            }
            warnings.extend(
                model
                    .same_mesh_links
                    .iter()
                    .flat_map(|link| link.culvert_warnings()),
            );
            let drowned = model.drowned_weir_warnings();
            if !drowned.is_empty() {
                unqualified_used.push(crate::same_mesh::UNQUALIFIED_KEY);
                warnings.extend(drowned);
            }
            Ok(Solved {
                tree,
                restart_output,
                run_s,
                linear_solver: name,
                corrections: applied,
                warnings,
                assumption_switches: model.rules.on(),
                same_mesh_cap_rows: model.same_mesh_cap_rows(),
                unqualified_used,
                truncated_hours,
                envelopes,
                redone,
                substep,
                ..Solved::default()
            }
            .into())
        }
        Engine::SweElm | Engine::SweLia | Engine::CoupledSweElm => {
            if !backend.available() {
                return Err(format!(
                    "2D backend {} is unavailable in this build",
                    backend.name()
                ));
            }
            // The VRAM-resident SWE engine runs only under its opt-in, on the standalone engines.
            let device = backend.is_resident();
            let gpu = backend.method() == LinearMethod::GpuAmg;
            if gpu && !switches.gpu_swe {
                return Err(format!(
                    "{UNQUALIFIED_GPU_SWE}: --solver {} on {} needs --allow-unqualified-feature \
                     {UNQUALIFIED_GPU_SWE}",
                    backend.name(),
                    engine.name()
                ));
            }
            // The device solves every pressure system of a resident run; the host engine only
            // analyses the pattern when it is built, which the CPU AMG does without a setup.
            let host_method = match backend.target() {
                ExecutionTarget::Host => backend.method(),
                ExecutionTarget::CudaResident => LinearMethod::Amg,
            };
            let shared_workers = crate::model::worker_pool(threads)?;
            let make = |_partial: bool| -> Box<dyn LinearSolver> {
                match host_method {
                    #[cfg(feature = "mkl-link")]
                    LinearMethod::Mkl => {
                        let legacy = bundle.summary.ruleset
                            == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66);
                        let make = move || -> Box<dyn LinearSolver> {
                            Box::new(
                            fast_unsteady_linalg::pardiso::PardisoSolver::native_spd_with_legacy_cnr(_partial, legacy))
                        };
                        if let Some(options) = pcg {
                            crate::dw::jacobi_solver_with_pool(
                                options,
                                Box::new(make),
                                shared_workers.clone(),
                            )
                        } else {
                            make()
                        }
                    }
                    #[cfg(feature = "faer")]
                    LinearMethod::Faer => {
                        if let Some(options) = pcg {
                            crate::dw::jacobi_solver_with_pool(
                                options,
                                Box::new(crate::dw::faer_solver),
                                shared_workers.clone(),
                            )
                        } else {
                            crate::dw::faer_solver()
                        }
                    }
                    LinearMethod::Amg => crate::dw::amg_solver(),
                    #[cfg(feature = "gpu-amg")]
                    LinearMethod::GpuAmg => crate::dw::gpu_amg_solver(),
                    #[allow(unreachable_patterns)]
                    _ => unreachable!("backend availability is checked above"),
                }
            };
            let mut truncated_hours = None;
            let mut short_steps = 0;
            let mut same_mesh_cap_rows = None;
            let mut envelopes = Vec::new();
            let mut warmup = None;
            let mut redone = None;
            // ND-3 (the gravity of an SI plan) exists only on the standalone engines' SI plans.
            let plan_gravity = corrections.si_swe_gravity
                && engine != Engine::CoupledSweElm
                && bundle.h5.presents_us_customary_view();
            let tree = if engine == Engine::CoupledSweElm {
                let mut model = LateralCoupledModel::read_swe(bundle)?;
                let stop_end = if let Some(hours) = stop_after {
                    let end = crate::bench_window::capped_end_step_aligned(
                        model.mesh.start,
                        model.mesh.end,
                        model.mesh.base_step,
                        hours,
                    )?;
                    model.cap_window(bundle, end)?;
                    truncated_hours = Some(hours);
                    Some(end)
                } else {
                    None
                };
                let output = model.run_swe(bundle, make, threads)?;
                model.fixed_step_result_tree_through(
                    bundle,
                    &output,
                    start.elapsed().as_secs_f64(),
                    stop_end,
                )?
            } else {
                let run = crate::swe_elm::model::results_with_pool(
                    bundle,
                    make,
                    shared_workers.clone(),
                    switches,
                    stop_after,
                    &mut truncated_hours,
                    device,
                    plan_gravity,
                )?;
                short_steps = run.short_steps;
                same_mesh_cap_rows = run.same_mesh_cap_rows;
                envelopes = run.envelopes;
                warmup = run.warmup;
                redone = run.redone;
                run.tree
            };
            Ok(Solved {
                tree,
                restart_output: None,
                run_s: start.elapsed().as_secs_f64(),
                linear_solver: match backend.method() {
                    LinearMethod::Faer | LinearMethod::Mkl if jacobi => "jacobi-pcg",
                    LinearMethod::Mkl => "mkl-pardiso-native-spd",
                    LinearMethod::Faer => "faer-sparse-cholesky",
                    LinearMethod::GpuAmg if device => "gpu-amg-swe-vram",
                    LinearMethod::GpuAmg => "gpu-amg-spd",
                    LinearMethod::Amg => "amg-spd",
                },
                corrections: crate::corrections::Corrections {
                    si_swe_gravity: plan_gravity,
                    ..Default::default()
                }
                .applied(),
                warnings: (redone.as_ref())
                    .and_then(crate::RedoneSteps::warning)
                    .into_iter()
                    .collect(),
                redone,
                assumption_switches: Vec::new(),
                same_mesh_cap_rows,
                unqualified_used: (engine == Engine::CoupledSweElm)
                    .then_some(Gate::CoupledSweElm.name())
                    .into_iter()
                    .chain(gpu.then_some(UNQUALIFIED_GPU_SWE))
                    .chain((backend == Backend::Amg).then_some(UNQUALIFIED_AMG_SWE))
                    .chain(
                        pcg.filter(|options| {
                            engine != Engine::SweElm
                                || *options
                                    != fast_unsteady_linalg::jacobi::JacobiOptions {
                                        threads: options.threads,
                                        ..Default::default()
                                    }
                        })
                        .map(|_| UNQUALIFIED_CPU_JACOBI),
                    )
                    .chain((short_steps > 0).then_some(UNQUALIFIED_SHORT_STEP))
                    .chain(truncated_hours.map(|_| crate::bench_window::TRUNCATED_WINDOW_KEY))
                    .collect(),
                truncated_hours,
                envelopes,
                warmup,
                ..Solved::default()
            }
            .into())
        }
        Engine::CoupledDiffusionWave => {
            let (make, name) = dw_solver(backend)?;
            let mut model =
                LateralCoupledModel::read_with_breach(bundle, switches.allow_lateral_breach)?;
            model.mesh.set_dw_opt_ins(dw_opt_ins);
            model.mesh.unverified_first_row = switches.unverified_first_row;
            let mut truncated_hours = None;
            let stop_end = if let Some(hours) = stop_after {
                let end = crate::bench_window::capped_end_step_aligned(
                    model.mesh.start,
                    model.mesh.end,
                    model.mesh.base_step,
                    hours,
                )?;
                model.cap_window(bundle, end)?;
                truncated_hours = Some(hours);
                Some(end)
            } else {
                None
            };
            let started = std::time::Instant::now();
            let output = model.run(make)?;
            let seconds = started.elapsed().as_secs_f64();
            let tree = model.fixed_step_result_tree_through(bundle, &output, seconds, stop_end)?;
            let mut unqualified_used = Vec::new();
            if truncated_hours.is_some() {
                unqualified_used.push(crate::bench_window::TRUNCATED_WINDOW_KEY);
            }
            Ok(Solved {
                tree,
                restart_output: None,
                run_s: seconds,
                linear_solver: name,
                corrections: Vec::new(),
                warnings: line_stage_warnings(&output.mesh.areas),
                assumption_switches: Vec::new(),
                same_mesh_cap_rows: None,
                unqualified_used,
                truncated_hours,
                ..Solved::default()
            }
            .into())
        }
        Engine::CoupledFv1dDiffusionWave => {
            let (make, name) = dw_solver(backend)?;
            let mut model =
                coupled::read_fv_model(bundle, rows(bundle, STRUCTURES)?, rows(bundle, STORAGE)?)?;
            model.mesh.set_dw_opt_ins(dw_opt_ins);
            model.mesh.unverified_first_row = switches.unverified_first_row;
            let mut truncated_hours = None;
            let stop_end = if let Some(hours) = stop_after {
                let end = crate::bench_window::capped_end_step_aligned(
                    model.mesh.start,
                    model.mesh.end,
                    model.mesh.base_step,
                    hours,
                )?;
                model.mesh.end = end;
                truncated_hours = Some(hours);
                Some(end)
            } else {
                None
            };
            let mut river_solver: Box<dyn LinearSolver> = match backend.method() {
                #[cfg(feature = "mkl-link")]
                LinearMethod::Mkl => Box::new(fast_unsteady_fv1d::native_parity_solver()),
                #[cfg(feature = "faer")]
                LinearMethod::Faer | LinearMethod::GpuAmg => crate::dw::faer_solver(),
                #[cfg(all(not(feature = "faer"), feature = "mkl-link"))]
                LinearMethod::GpuAmg => Box::new(fast_unsteady_fv1d::native_parity_solver()),
                _ => {
                    return Err(format!(
                        "{} is unavailable for FV lateral exchange",
                        backend.name()
                    ));
                }
            };
            let started = std::time::Instant::now();
            let (tree, output) =
                model.solve_with_stop(bundle, river_solver.as_mut(), make(), stop_end)?;
            let mut unqualified_used = vec![Gate::CoupledFv1d.name()];
            if truncated_hours.is_some() {
                unqualified_used.push(crate::bench_window::TRUNCATED_WINDOW_KEY);
            }
            Ok(Solved {
                restart_output: None,
                tree,
                run_s: started.elapsed().as_secs_f64(),
                linear_solver: name,
                corrections: Vec::new(),
                warnings: line_stage_warnings(&output.areas),
                assumption_switches: Vec::new(),
                same_mesh_cap_rows: None,
                unqualified_used,
                truncated_hours,
                ..Solved::default()
            }
            .into())
        }
        Engine::DirectCoupledDiffusionWave => {
            direct::solve(bundle, backend, dw_opt_ins, stop_after).map(Outcome::from)
        }
    }
}

/// Without a backend feature no 2D plan can run.
#[cfg(not(any(feature = "faer", feature = "mkl-link")))]
pub fn probe(
    bundle: &Bundle,
    engine: Engine,
    backend: Backend,
    threads: usize,
    dw_opt_ins: crate::dw::DwOptIns,
    _switches: Switches,
    _probe: crate::step_stats::Probe,
) -> Result<String, String> {
    crate::hydro::refuse_probe()?;
    let corrections = Default::default();
    solve(bundle, engine, backend, threads, corrections, dw_opt_ins).map(|_| String::new())
}

/// Without a backend feature no 2D plan can run.
#[cfg(not(any(feature = "faer", feature = "mkl-link")))]
pub fn solve_with(
    bundle: &Bundle,
    engine: Engine,
    backend: Backend,
    threads: usize,
    corrections: crate::corrections::Corrections,
    dw_opt_ins: crate::dw::DwOptIns,
    _switches: Switches,
) -> Result<Outcome, String> {
    solve(bundle, engine, backend, threads, corrections, dw_opt_ins).map(Outcome::from)
}

/// Without a backend feature no 2D plan can run.
#[cfg(not(any(feature = "faer", feature = "mkl-link")))]
pub fn solve(
    _bundle: &Bundle,
    _engine: Engine,
    backend: Backend,
    _threads: usize,
    _corrections: crate::corrections::Corrections,
    _dw_opt_ins: crate::dw::DwOptIns,
) -> Result<Solved, String> {
    Err(format!(
        "2D backend {} is unavailable in this build",
        backend.name()
    ))
}

#[cfg(test)]
mod tests {
    use super::{
        AreaInfiltration, Engine, FixedStepPlan, INFILTRATION, INFILTRATION_DEFICIT_CONSTANT,
        INFILTRATION_GREEN_AMPT, INITIAL_CONDITIONS, InfiltrationContext, PERCENT_IMPERVIOUS,
        QUALIFIED_FORM, RainCourantScope, SWE_CORIOLIS, SWE_COURANT_EVIDENCE, SWE_QUALIFIED_FORM,
        admitted, connection_rain_compared, courant_connection_gap,
        curve_number_without_precipitation_admitted, fixed_step_gap,
        impervious_without_loss_admitted, infiltration_refusals, model_rejection,
        swe_coriolis_refusals,
    };
    use fast_unsteady_bundle::hdf::Value;
    use fast_unsteady_bundle::ruleset::RuleSet;
    use std::collections::BTreeMap;

    const FLOAT32_MAX: f64 = 3.4028234663852886e38;

    /// Courant steps leave a connection without gates its default, except after a ramp-up and
    /// with gridded rain.
    #[test]
    fn courant_steps_beside_a_connection_have_two_gaps() {
        assert_eq!(courant_connection_gap(true, false, false), None);
        for (ramp, gridded) in [(true, false), (false, true), (true, true)] {
            assert!(courant_connection_gap(true, ramp, gridded).is_some());
            assert_eq!(courant_connection_gap(false, ramp, gridded), None);
        }
    }

    /// The curve-number layer, alone or with percent impervious, was compared beside a connection
    /// with area precipitation hydrographs, not with gridded rain and not in any other form.
    #[test]
    fn a_connection_was_compared_with_the_curve_number_beside_area_rain_only() {
        let bare = AreaInfiltration {
            layer: None,
            properties: Vec::new(),
            ..curve_number()
        };
        let impervious_alone = AreaInfiltration {
            impervious: percent_impervious(),
            ..bare.clone()
        };
        let both = AreaInfiltration {
            impervious: percent_impervious(),
            ..curve_number()
        };
        let curve_number = curve_number();
        let compared = |gridded, record, a: &AreaInfiltration| {
            connection_rain_compared(gridded, record, std::slice::from_ref(a))
        };
        assert!(compared(true, false, &bare) && compared(false, true, &bare));
        for a in [&curve_number, &both] {
            assert!(compared(false, true, a));
            assert!(!compared(true, false, a) && !compared(true, true, a));
        }
        assert!(!compared(false, true, &impervious_alone));
        assert!(!compared(true, true, &bare));
    }

    fn text(s: &str) -> Value {
        Value::Text(s.to_owned())
    }

    fn parameters(entries: &[(&str, Value)]) -> BTreeMap<String, Value> {
        entries
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect()
    }

    /// A breach needs no opt-in only in the graded form; each condition alone brings it back.
    #[test]
    fn a_breach_runs_by_default_only_in_the_graded_form() {
        let (dw, swe, lia) = (["Diffusion Wave"], ["SWE-ELM"], ["SWE-LIA"]);
        let [dw, swe, lia] = [dw, swe, lia].map(|e| e.map(str::to_owned));
        let mixed = [dw[0].clone(), swe[0].clone()];
        let form = FixedStepPlan {
            two_d_only: true,
            ruleset: Some(RuleSet::Hecras70),
            us_customary: true,
            equations: &dw,
            areas: 1,
            courant: false,
            precipitation: false,
            bridges: false,
            computed_start: true,
        };
        assert_eq!(fixed_step_gap(form), None);
        let outside = [
            FixedStepPlan {
                two_d_only: false,
                ..form
            },
            FixedStepPlan {
                ruleset: Some(RuleSet::Hecras66),
                ..form
            },
            FixedStepPlan {
                ruleset: None,
                ..form
            },
            FixedStepPlan {
                us_customary: false,
                ..form
            },
            FixedStepPlan {
                equations: &swe,
                ..form
            },
            FixedStepPlan {
                equations: &lia,
                ..form
            },
            FixedStepPlan {
                equations: &mixed,
                ..form
            },
            FixedStepPlan {
                equations: &[],
                ..form
            },
            FixedStepPlan { areas: 0, ..form },
            FixedStepPlan { areas: 2, ..form },
            FixedStepPlan {
                courant: true,
                ..form
            },
            FixedStepPlan {
                precipitation: true,
                ..form
            },
            FixedStepPlan {
                bridges: true,
                ..form
            },
            FixedStepPlan {
                computed_start: false,
                ..form
            },
        ];
        for plan in outside {
            assert!(fixed_step_gap(plan).is_some(), "{plan:?}");
        }
    }

    /// A library solve hands every end back to its caller, who may be a long-lived process.
    #[test]
    fn no_library_source_ends_the_process() {
        fn visit(dir: &std::path::Path, found: &mut Vec<String>, read: &mut usize) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    visit(&path, found, read);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    *read += 1;
                    let text = std::fs::read_to_string(&path).unwrap();
                    let calls = ["process::exit", "process::abort"].map(|c| format!("{c}("));
                    if calls.iter().any(|call| text.contains(call.as_str())) {
                        found.push(path.display().to_string());
                    }
                }
            }
        }
        let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let (mut found, mut read) = (Vec::new(), 0);
        for entry in std::fs::read_dir(crates).unwrap() {
            let source = entry.unwrap().path().join("src");
            // The command-line program, not a library, owns its process.
            if source.join("lib.rs").exists() {
                visit(&source, &mut found, &mut read);
            }
        }
        assert!(read > 100, "{read} sources read");
        assert!(found.is_empty(), "{found:?}");
    }

    #[test]
    fn a_slab_run_is_an_outcome_and_not_a_result() {
        let outcome = super::Outcome::SlabState("state.bin".into());
        let error = outcome.solved().unwrap_err();
        assert!(error.starts_with(super::UNQUALIFIED_SLAB_CHECKPOINT));
        assert!(error.contains("state.bin"), "{error}");
        let solved = super::Solved {
            run_s: 2.0,
            ..Default::default()
        };
        assert_eq!(super::Outcome::from(solved).solved().unwrap().run_s, 2.0);
    }

    fn swe_keys(entries: &[(&str, Value)]) -> Vec<&'static str> {
        swe_coriolis_refusals(&parameters(entries), false)
            .into_iter()
            .map(|r| r.key)
            .collect()
    }

    /// The Chippewa p02 and BaldEagle p19 SWE-ELM bundles (the L1 rows) store `2D Coriolis` as the
    /// text `False`, the float32 sentinel latitude, and no additional-output attribute.
    #[test]
    fn qualified_swe_bundles_are_not_refused() {
        let qualified = [
            ("2D Coriolis", text("False")),
            ("2D Latitude for Coriolis", Value::Floats(vec![FLOAT32_MAX])),
        ];
        assert!(swe_keys(&qualified).is_empty());
        assert!(swe_keys(&[]).is_empty(), "absent attributes mean off");
    }

    #[test]
    fn coriolis_on_runs_with_a_latitude_and_refuses_the_unset_sentinel() {
        let sentinel = [
            ("2D Coriolis", text("True")),
            ("2D Latitude for Coriolis", Value::Floats(vec![FLOAT32_MAX])),
        ];
        assert_eq!(swe_keys(&sentinel), [SWE_CORIOLIS]);
        let detail = &swe_coriolis_refusals(&parameters(&sentinel), false)[0].detail;
        assert!(detail.contains("2D Coriolis = True"), "{detail}");
        assert!(detail.contains("Latitude for Coriolis = unset"), "{detail}");

        for latitude in [30.0, 45.0, -12.5] {
            let on = [
                ("2D Coriolis", text("True")),
                ("2D Latitude for Coriolis", Value::Floats(vec![latitude])),
            ];
            assert!(swe_keys(&on).is_empty(), "{latitude}");
            // A SWE-ELM area coupled to 1D reaches has no graded Coriolis native.
            let coupled = swe_coriolis_refusals(&parameters(&on), true);
            assert_eq!(coupled.len(), 1);
            assert_eq!(coupled[0].key, SWE_CORIOLIS);
            assert!(
                coupled[0].detail.contains("coupled"),
                "{}",
                coupled[0].detail
            );
        }
    }

    #[test]
    fn latitude_alone_does_not_refuse() {
        let latitude_only = [
            ("2D Coriolis", text("False")),
            ("2D Latitude for Coriolis", Value::Floats(vec![30.0])),
        ];
        assert!(swe_keys(&latitude_only).is_empty());
    }

    #[test]
    fn coriolis_in_any_unrecognised_form_fails_closed() {
        // On without a latitude cannot be applied.
        assert_eq!(swe_keys(&[("2D Coriolis", text("true"))]), [SWE_CORIOLIS]);
        assert_eq!(swe_keys(&[("2D Coriolis", text("-1"))]), [SWE_CORIOLIS]);
        assert_eq!(
            swe_keys(&[
                ("2D Coriolis", text("True")),
                ("2D Latitude for Coriolis", Value::Floats(vec![90.5])),
            ]),
            [SWE_CORIOLIS]
        );
        assert_eq!(swe_keys(&[("2D Coriolis", Value::Int(1))]), [SWE_CORIOLIS]);
        assert_eq!(
            swe_keys(&[("2D Coriolis", Value::Other("short payload".into()))]),
            [SWE_CORIOLIS]
        );
        assert!(swe_keys(&[("2D Coriolis", text(" false "))]).is_empty());
    }

    /// `HDF Additional Output Variables` is a fixed-width string array in HEC-RAS 7.0.2 (BaldEagle
    /// p06 stores five names). The omitted-outputs record reports it on every route, so the SWE-ELM
    /// precheck neither refuses it nor adds a key beside a Coriolis refusal (here the unset
    /// latitude).
    #[test]
    fn additional_output_variables_are_not_a_swe_refusal() {
        let p06 = Value::Texts(
            [
                "Cell Velocity",
                "Face Eddy Viscosity",
                "Face Flow",
                "Face Water Surface",
                "Face Shear Stress",
            ]
            .map(String::from)
            .to_vec(),
        );
        let request = || ("HDF Additional Output Variables", p06.clone());
        assert!(swe_keys(&[request()]).is_empty());
        assert!(swe_keys(&[("HDF Additional Output Variables", text("Face Flow"))]).is_empty());
        assert_eq!(
            swe_keys(&[("2D Coriolis", text("True")), request()]),
            [SWE_CORIOLIS]
        );
    }

    const QUALIFIED: InfiltrationContext = InfiltrationContext {
        two_d_only: true,
        diffusion_wave: true,
        areas: 1,
        courant: false,
        rain: true,
    };

    fn layer(members: &[&str], properties: &[&str]) -> AreaInfiltration {
        AreaInfiltration {
            area: "Perimeter 1".into(),
            layer: Some(members.iter().map(|s| s.to_string()).collect()),
            properties: properties.iter().map(|s| s.to_string()).collect(),
            impervious: None,
        }
    }

    fn percent_impervious() -> Option<Vec<String>> {
        Some(
            [
                "Cell Center Classifications",
                "Face Center Classifications",
                "Percent Impervious",
            ]
            .map(String::from)
            .to_vec(),
        )
    }

    fn curve_number() -> AreaInfiltration {
        layer(
            &[
                "Abstraction Ratio",
                "Cell Center Classifications",
                "Curve Number",
                "Face Center Classifications",
                "Minimum Infiltration Rate",
                "Properties",
            ],
            &["SCS Initial Loss Reset Time"],
        )
    }

    fn keys(areas: &[AreaInfiltration], context: &InfiltrationContext) -> Vec<&'static str> {
        infiltration_refusals(areas, context)
            .into_iter()
            .map(|r| r.key)
            .collect()
    }

    /// Without precipitation input the qualified curve-number layer is left out of the loss
    /// checks on one 2D-only HEC-RAS 7.0 area of either equation set, fixed or Courant step.
    /// Percent impervious, a malformed layer, another loss method, rain, 1D reaches, a second
    /// area and the 6.6 rule set keep the layer in the checks.
    #[test]
    fn a_curve_number_layer_without_precipitation_is_inert_only_in_its_form() {
        let dry = InfiltrationContext {
            rain: false,
            ..QUALIFIED
        };
        let dw = ["Diffusion Wave".to_string()];
        let swe = ["SWE-ELM".to_string()];
        let v70 = Some(RuleSet::Hecras70);
        let admitted = |layer: &AreaInfiltration, context: &InfiltrationContext, eq: &[String]| {
            curve_number_without_precipitation_admitted(layer, context, eq, v70)
        };
        assert_eq!(
            admitted::CURVE_NUMBER_WITHOUT_PRECIPITATION,
            admitted(&curve_number(), &dry, &dw)
        );
        if !admitted::CURVE_NUMBER_WITHOUT_PRECIPITATION {
            return;
        }
        let courant = InfiltrationContext {
            courant: true,
            ..dry
        };
        let swe_dry = InfiltrationContext {
            diffusion_wave: false,
            ..dry
        };
        assert!(admitted(&curve_number(), &courant, &dw));
        assert!(admitted(&curve_number(), &swe_dry, &swe));
        assert!(!admitted(&curve_number(), &QUALIFIED, &dw), "rain");
        // BaldEagle g09 (p03) carries the native percent-impervious layer beside its curve
        // numbers; it is inert as well. Another member list is not.
        let mut impervious = curve_number();
        impervious.impervious = percent_impervious();
        assert!(admitted(&impervious, &dry, &dw));
        assert!(admitted(&impervious, &courant, &dw));
        impervious.impervious = Some(vec!["Percent Impervious".to_string()]);
        assert!(!admitted(&impervious, &dry, &dw));
        let mut alone = AreaInfiltration {
            layer: None,
            ..curve_number()
        };
        alone.impervious = percent_impervious();
        assert!(!admitted(&alone, &dry, &dw));
        let malformed = layer(
            &["Curve Number", "Properties"],
            &["SCS Initial Loss Reset Time"],
        );
        assert!(!admitted(&malformed, &dry, &dw));
        let deficit = layer(
            &[
                "Cell Center Classifications",
                "Face Center Classifications",
                "Initial Deficit",
                "Maximum Deficit",
                "Potential Percolation Rate",
            ],
            &[],
        );
        assert!(!admitted(&deficit, &dry, &dw));
        let coupled = InfiltrationContext {
            two_d_only: false,
            ..dry
        };
        assert!(!admitted(&curve_number(), &coupled, &dw));
        let two = InfiltrationContext { areas: 2, ..dry };
        assert!(!admitted(&curve_number(), &two, &dw));
        let lia = ["SWE-LIA".to_string()];
        assert!(!admitted(&curve_number(), &swe_dry, &lia));
        // Under the 6.6 rule set the diffusion-wave form only.
        let v66 = |context: &InfiltrationContext, eq: &[String]| {
            curve_number_without_precipitation_admitted(
                &curve_number(),
                context,
                eq,
                Some(RuleSet::Hecras66),
            )
        };
        assert!(v66(&dry, &dw));
        assert!(!v66(&swe_dry, &swe));
        // Outside the form the old refusal stands.
        assert_eq!(keys(&[curve_number()], &dry), [INFILTRATION]);
    }

    /// Without precipitation input the native percent-impervious layer with no loss layer beside
    /// it is left out of the loss checks in the same form (Millstone River p08 under 7.0,
    /// Chippewa_2D p02 under 6.6). A loss layer beside it, another member list, rain, 1D reaches,
    /// a second area, another equation set, SWE-ELM under the 6.6 rule set and a plan without a
    /// rule set keep it in the checks.
    #[test]
    fn a_percent_impervious_layer_without_loss_or_precipitation_is_inert_only_in_its_form() {
        let dry = InfiltrationContext {
            rain: false,
            ..QUALIFIED
        };
        let dw = ["Diffusion Wave".to_string()];
        let swe = ["SWE-ELM".to_string()];
        let v70 = Some(RuleSet::Hecras70);
        let admitted = |layer: &AreaInfiltration, context: &InfiltrationContext, eq: &[String]| {
            impervious_without_loss_admitted(layer, context, eq, v70)
        };
        let alone = AreaInfiltration {
            area: "nearBlackwells".into(),
            impervious: percent_impervious(),
            ..AreaInfiltration::default()
        };
        assert_eq!(
            admitted::IMPERVIOUS_WITHOUT_LOSS_OR_PRECIPITATION,
            admitted(&alone, &dry, &swe)
        );
        if !admitted::IMPERVIOUS_WITHOUT_LOSS_OR_PRECIPITATION {
            return;
        }
        let courant = InfiltrationContext {
            courant: true,
            ..dry
        };
        assert!(admitted(&alone, &dry, &dw));
        assert!(admitted(&alone, &courant, &swe));
        assert!(!admitted(&alone, &QUALIFIED, &swe), "rain");
        let mut beside = curve_number();
        beside.impervious = percent_impervious();
        assert!(!admitted(&beside, &dry, &dw), "loss layer beside it");
        let odd = AreaInfiltration {
            impervious: Some(vec!["Percent Impervious".to_string()]),
            ..alone.clone()
        };
        assert!(!admitted(&odd, &dry, &dw));
        let none = AreaInfiltration::default();
        assert!(!admitted(&none, &dry, &dw), "no layer at all");
        let coupled = InfiltrationContext {
            two_d_only: false,
            ..dry
        };
        assert!(!admitted(&alone, &coupled, &dw));
        let two = InfiltrationContext { areas: 2, ..dry };
        assert!(!admitted(&alone, &two, &dw));
        assert!(!admitted(&alone, &dry, &["SWE-LIA".to_string()]));
        // Under the 6.6 rule set the diffusion-wave form only.
        let v66 = |layer: &AreaInfiltration, context: &InfiltrationContext, eq: &[String]| {
            impervious_without_loss_admitted(layer, context, eq, Some(RuleSet::Hecras66))
        };
        assert!(v66(&alone, &dry, &dw));
        assert!(v66(&alone, &courant, &dw));
        assert!(!v66(&alone, &dry, &swe));
        assert!(!v66(&alone, &dry, &["SWE-LIA".to_string()]));
        assert!(!v66(&alone, &QUALIFIED, &dw), "rain");
        assert!(!v66(&beside, &dry, &dw), "loss layer beside it");
        assert!(!v66(&odd, &dry, &dw));
        assert!(!v66(&alone, &coupled, &dw));
        assert!(!v66(&alone, &two, &dw));
        assert!(!impervious_without_loss_admitted(&alone, &dry, &dw, None));
        // Outside the form the old refusal stands.
        assert_eq!(keys(&[alone], &dry), [PERCENT_IMPERVIOUS]);
    }

    /// A model-read error for `Initial Conditions` keeps its typed key on every 2D engine; any
    /// other model-read error stays a `route.model_rejected` refusal.
    #[test]
    fn model_rejection_keeps_the_initial_conditions_key() {
        for engine in [
            Engine::DiffusionWave,
            Engine::SweElm,
            Engine::SweLia,
            Engine::CoupledDiffusionWave,
        ] {
            let typed = model_rejection(
                engine,
                format!("{INITIAL_CONDITIONS}: Initial Conditions holds per-cell members"),
            );
            assert_eq!(typed.key, INITIAL_CONDITIONS);
            assert!(typed.detail.starts_with(engine.name()), "{}", typed.detail);
            let internal = model_rejection(
                engine,
                format!(
                    "{}: Flow Hydrographs on internal boundary-condition line \"L\" of \"A\"",
                    crate::boundary::INTERNAL_LINE_KEY
                ),
            );
            assert_eq!(internal.key, crate::boundary::INTERNAL_LINE_KEY);
            let other = model_rejection(
                engine,
                "prototype requires computed initial conditions".into(),
            );
            assert_eq!(other.key, "route.model_rejected");
        }
    }

    #[test]
    fn swe_loss_gate_never_waives_bad_layers_or_unsupported_clocks() {
        let swe = InfiltrationContext {
            diffusion_wave: false,
            ..QUALIFIED
        };
        let mut bad = curve_number();
        bad.properties.clear();
        for (layer, context, allowed) in [
            (curve_number(), swe, true),
            (bad, swe, false),
            (
                curve_number(),
                InfiltrationContext {
                    courant: true,
                    ..swe
                },
                true,
            ),
            (
                curve_number(),
                InfiltrationContext { rain: false, ..swe },
                false,
            ),
            (
                curve_number(),
                InfiltrationContext { areas: 2, ..swe },
                false,
            ),
        ] {
            let layers = [layer];
            let mut refusals = infiltration_refusals(&layers, &context);
            super::tag_swe_curve_number(&layers, &context, &mut refusals);
            assert_eq!(refusals.len(), 1);
            assert_eq!(
                refusals[0].gate,
                allowed.then_some(super::Gate::SweCurveNumber)
            );
        }
    }

    /// Under SWE-ELM a qualified deficit-and-constant layer (alone or beside a native
    /// percent-impervious layer) takes the deficit-and-constant gate in the fixed-step rain
    /// context only; a malformed layer or another clock keeps untagged refusals.
    #[test]
    fn swe_deficit_constant_takes_its_gate_only_in_the_fixed_step_rain_context() {
        let swe = InfiltrationContext {
            diffusion_wave: false,
            ..QUALIFIED
        };
        let mut with_impervious = deficit_constant();
        with_impervious.impervious = percent_impervious();
        let mut bad_impervious = deficit_constant();
        bad_impervious.impervious = Some(vec!["Percent Impervious".into()]);
        let mut extra = deficit_constant();
        extra
            .layer
            .as_mut()
            .unwrap()
            .insert(0, "Calibration".into());
        for (layer, context, expected, allowed) in [
            (
                deficit_constant(),
                swe,
                &[INFILTRATION_DEFICIT_CONSTANT][..],
                true,
            ),
            (
                with_impervious.clone(),
                swe,
                &[PERCENT_IMPERVIOUS, INFILTRATION_DEFICIT_CONSTANT][..],
                true,
            ),
            (
                bad_impervious,
                swe,
                &[PERCENT_IMPERVIOUS, INFILTRATION_DEFICIT_CONSTANT][..],
                false,
            ),
            (extra, swe, &[INFILTRATION_DEFICIT_CONSTANT][..], false),
            (
                with_impervious.clone(),
                InfiltrationContext {
                    courant: true,
                    ..swe
                },
                &[PERCENT_IMPERVIOUS, INFILTRATION_DEFICIT_CONSTANT][..],
                false,
            ),
            (
                deficit_constant(),
                InfiltrationContext { rain: false, ..swe },
                &[INFILTRATION_DEFICIT_CONSTANT][..],
                false,
            ),
            (
                deficit_constant(),
                InfiltrationContext { areas: 2, ..swe },
                &[INFILTRATION_DEFICIT_CONSTANT][..],
                false,
            ),
        ] {
            let layers = [layer];
            let mut refusals = infiltration_refusals(&layers, &context);
            super::tag_swe_curve_number(&layers, &context, &mut refusals);
            let keys: Vec<_> = refusals.iter().map(|r| r.key).collect();
            assert_eq!(keys, expected, "{context:?}");
            for refusal in &refusals {
                assert_eq!(
                    refusal.gate,
                    allowed.then_some(super::Gate::DeficitConstant),
                    "{context:?} {}",
                    refusal.detail
                );
            }
        }
    }

    #[test]
    fn qualified_curve_number_layer_is_admitted() {
        assert!(keys(&[curve_number()], &QUALIFIED).is_empty());
        let none = AreaInfiltration {
            area: "Perimeter 1".into(),
            ..AreaInfiltration::default()
        };
        assert!(keys(&[none], &QUALIFIED).is_empty());
    }

    fn deficit_constant() -> AreaInfiltration {
        layer(
            &[
                "Cell Center Classifications",
                "Face Center Classifications",
                "Initial Deficit",
                "Maximum Deficit",
                "Potential Percolation Rate",
            ],
            &[],
        )
    }

    #[test]
    fn deficit_constant_requires_its_gate() {
        let refusals = infiltration_refusals(&[deficit_constant()], &QUALIFIED);
        assert_eq!(refusals.len(), 1);
        assert_eq!(refusals[0].key, INFILTRATION_DEFICIT_CONSTANT);
        assert_eq!(refusals[0].gate, Some(super::Gate::DeficitConstant));
    }

    #[test]
    fn unqualified_deficit_constant_layers_keep_their_typed_key() {
        // A Properties table (for example an empty reset row) or another member is refused.
        let mut properties = deficit_constant();
        properties.layer.as_mut().unwrap().push("Properties".into());
        properties
            .properties
            .push("SCS Initial Loss Reset Time".into());
        let mut extra = deficit_constant();
        extra
            .layer
            .as_mut()
            .unwrap()
            .insert(0, "Calibration".into());
        let mut impervious = deficit_constant();
        impervious.impervious = percent_impervious();
        assert_eq!(
            keys(std::slice::from_ref(&properties), &QUALIFIED),
            [INFILTRATION_DEFICIT_CONSTANT]
        );
        assert_eq!(
            keys(std::slice::from_ref(&extra), &QUALIFIED),
            [INFILTRATION_DEFICIT_CONSTANT]
        );
        assert_eq!(
            keys(std::slice::from_ref(&impervious), &QUALIFIED),
            [PERCENT_IMPERVIOUS, INFILTRATION_DEFICIT_CONSTANT]
        );
        // A native percent-impervious layer beside it takes the same gate as the layer.
        assert!(
            infiltration_refusals(std::slice::from_ref(&impervious), &QUALIFIED)
                .iter()
                .all(|r| r.gate == Some(super::Gate::DeficitConstant))
        );
        let mut bad_impervious = impervious.clone();
        bad_impervious
            .impervious
            .as_mut()
            .unwrap()
            .push("Calibration".into());
        for unsupported in [properties, extra] {
            assert!(
                infiltration_refusals(&[unsupported], &QUALIFIED)
                    .iter()
                    .all(|r| r.gate.is_none())
            );
        }
        let refusals = infiltration_refusals(&[bad_impervious], &QUALIFIED);
        assert_eq!(refusals[0].key, PERCENT_IMPERVIOUS);
        assert_eq!(refusals[0].gate, None);
        // Outside the fixed-step diffusion-wave rain context the impervious refusal is untagged.
        let courant = InfiltrationContext {
            courant: true,
            ..QUALIFIED
        };
        assert!(
            infiltration_refusals(&[impervious], &courant)
                .iter()
                .all(|r| r.gate.is_none())
        );
        for context in [
            InfiltrationContext {
                two_d_only: false,
                ..QUALIFIED
            },
            InfiltrationContext {
                diffusion_wave: false,
                ..QUALIFIED
            },
            InfiltrationContext {
                areas: 2,
                ..QUALIFIED
            },
            InfiltrationContext {
                courant: true,
                ..QUALIFIED
            },
            InfiltrationContext {
                rain: false,
                ..QUALIFIED
            },
        ] {
            let refusals = infiltration_refusals(&[deficit_constant()], &context);
            assert_eq!(refusals.len(), 1, "{context:?}");
            assert_eq!(refusals[0].key, INFILTRATION_DEFICIT_CONSTANT);
            assert_eq!(refusals[0].gate, None, "{context:?}");
        }
    }

    /// The layer switch drops the gated deficit-and-constant refusal; a percent-impervious
    /// refusal beside it blocks that unless the impervious switch admits it (and only a gated
    /// one can be).
    #[test]
    fn deficit_constant_admission_drops_impervious_only_under_its_switch() {
        let mut impervious = deficit_constant();
        impervious.impervious = percent_impervious();
        let gated = infiltration_refusals(std::slice::from_ref(&impervious), &QUALIFIED);
        let alone = infiltration_refusals(&[deficit_constant()], &QUALIFIED);
        let run = |losses: &[super::Refusal], switch, pi| {
            let mut losses = losses.to_vec();
            super::admit_deficit_constant_with(&mut losses, switch, pi);
            losses.iter().map(|r| r.key).collect::<Vec<_>>()
        };
        assert!(run(&alone, true, false).is_empty());
        assert_eq!(run(&alone, false, true), [INFILTRATION_DEFICIT_CONSTANT]);
        assert_eq!(
            run(&gated, true, false),
            [PERCENT_IMPERVIOUS, INFILTRATION_DEFICIT_CONSTANT]
        );
        assert!(run(&gated, true, true).is_empty());
        assert_eq!(
            run(&gated, false, true),
            [PERCENT_IMPERVIOUS, INFILTRATION_DEFICIT_CONSTANT]
        );
        let mut untagged = gated.clone();
        untagged[0].gate = None;
        assert_eq!(
            run(&untagged, true, true),
            [PERCENT_IMPERVIOUS, INFILTRATION_DEFICIT_CONSTANT]
        );
    }

    #[test]
    fn evapotranspiration_is_admitted_only_in_its_graded_form() {
        let reason = super::evapotranspiration_reason;
        let layers = [deficit_constant()];
        assert_eq!(reason(true, &QUALIFIED, &layers), None);
        assert!(reason(false, &QUALIFIED, &layers).is_some());
        for context in [
            InfiltrationContext {
                two_d_only: false,
                ..QUALIFIED
            },
            InfiltrationContext {
                diffusion_wave: false,
                ..QUALIFIED
            },
            InfiltrationContext {
                areas: 2,
                ..QUALIFIED
            },
            InfiltrationContext {
                courant: true,
                ..QUALIFIED
            },
        ] {
            assert!(reason(true, &context, &layers).is_some(), "{context:?}");
        }
        // No layer, another loss method, or percent impervious beside the layer.
        let mut impervious = deficit_constant();
        impervious.impervious = percent_impervious();
        for layers in [vec![], vec![curve_number()], vec![impervious]] {
            assert!(reason(true, &QUALIFIED, &layers).is_some());
        }
        // A start with 1D-2D warm-up steps takes a parameter above zero.
        assert!(super::zero_or_absent(None));
        assert!(super::zero_or_absent(Some(&Value::Floats(vec![0.0]))));
        assert!(!super::zero_or_absent(Some(&Value::Floats(vec![0.0, 1.0]))));
        assert!(!super::zero_or_absent(Some(&Value::Int(20))));
        assert!(!super::zero_or_absent(Some(&Value::Text("0".into()))));
    }

    #[test]
    fn other_methods_have_typed_refusals() {
        let deficit = layer(
            &[
                "Initial Deficit",
                "Maximum Deficit",
                "Potential Percolation Rate",
                "Properties",
            ],
            &[],
        );
        let green_ampt = layer(
            &[
                "Initial Soil Water Content",
                "Saturated Hydraulic Conductivity",
                "Saturated Soil Water Content",
                "Wetting Front Suction",
            ],
            &[],
        );
        let unknown = layer(&["Something Else"], &[]);
        assert_eq!(
            keys(&[deficit], &QUALIFIED),
            [INFILTRATION_DEFICIT_CONSTANT]
        );
        assert_eq!(keys(&[green_ampt], &QUALIFIED), [INFILTRATION_GREEN_AMPT]);
        assert_eq!(keys(&[unknown], &QUALIFIED), [INFILTRATION]);
    }

    #[test]
    fn percent_impervious_is_admitted_beside_a_qualified_curve_number_layer() {
        let mut impervious = curve_number();
        impervious.impervious = percent_impervious();
        assert!(keys(&[impervious.clone()], &QUALIFIED).is_empty());
        // Another member of the impervious layer.
        let mut extra = impervious.clone();
        extra
            .impervious
            .as_mut()
            .unwrap()
            .push("Calibration".into());
        assert_eq!(keys(&[extra], &QUALIFIED), [PERCENT_IMPERVIOUS]);
        // Without an infiltration layer, or beside an unqualified curve-number layer.
        let alone = AreaInfiltration {
            area: "Perimeter 1".into(),
            impervious: percent_impervious(),
            ..AreaInfiltration::default()
        };
        assert_eq!(keys(&[alone], &QUALIFIED), [PERCENT_IMPERVIOUS]);
        let mut ponded = impervious.clone();
        ponded.properties.push("Use Surface Water".into());
        assert_eq!(
            keys(&[ponded], &QUALIFIED),
            [PERCENT_IMPERVIOUS, INFILTRATION]
        );
        // The plan context refuses through the curve-number key.
        let context = InfiltrationContext {
            rain: false,
            ..QUALIFIED
        };
        assert_eq!(keys(&[impervious], &context), [INFILTRATION]);
    }

    #[test]
    fn impervious_extra_members_and_properties_are_refused() {
        let mut extra = curve_number();
        extra.layer.as_mut().unwrap().push("Regions".into());
        assert_eq!(keys(&[extra], &QUALIFIED), [INFILTRATION]);
        let mut ponded = curve_number();
        ponded.properties.push("Use Surface Water".into());
        assert_eq!(keys(&[ponded], &QUALIFIED), [INFILTRATION]);
        let mut no_reset = curve_number();
        no_reset.properties.clear();
        assert_eq!(keys(&[no_reset], &QUALIFIED), [INFILTRATION]);
    }

    #[test]
    fn unqualified_plan_contexts_are_refused() {
        for context in [
            InfiltrationContext {
                two_d_only: false,
                ..QUALIFIED
            },
            InfiltrationContext {
                diffusion_wave: false,
                ..QUALIFIED
            },
            InfiltrationContext {
                areas: 2,
                ..QUALIFIED
            },
            InfiltrationContext {
                rain: false,
                ..QUALIFIED
            },
        ] {
            assert_eq!(
                keys(&[curve_number()], &context),
                [INFILTRATION],
                "{context:?}"
            );
        }
        // Courant stepping follows its switch.
        let courant = InfiltrationContext {
            courant: true,
            ..QUALIFIED
        };
        let expected: &[&str] = if admitted::RAIN_COURANT_CURVE_NUMBER {
            &[]
        } else {
            &[INFILTRATION]
        };
        assert_eq!(keys(&[curve_number()], &courant), expected);
    }

    /// The model `build` read is handed only to `solve` on the same open bundle. A bundle
    /// reopened from the same path (its files may have changed) reads its own model.
    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    #[test]
    fn routed_model_is_reused_only_by_the_same_open_bundle() {
        use fast_unsteady_bundle::Bundle;
        let Ok(path) = std::env::var("FAST_UNSTEADY_CHIPPEWA_BUNDLE") else {
            eprintln!("skip: FAST_UNSTEADY_CHIPPEWA_BUNDLE is not set");
            return;
        };
        let path = std::path::Path::new(&path);
        let first = Bundle::open(path, None).unwrap();
        assert!(super::build(&first).unwrap().is_ok());
        let reopened = Bundle::open(path, None).unwrap();
        assert_ne!(first.instance(), reopened.instance());
        assert!(
            super::take_model(&reopened).is_none(),
            "a reopened bundle must not receive the model read for an earlier open"
        );
        assert!(super::build(&first).unwrap().is_ok());
        assert!(super::take_model(&first).is_some());
        assert!(
            super::take_model(&first).is_none(),
            "each routed model is used once"
        );
    }

    /// The diffusion-wave engines write calibration regions by default; the SWE-ELM writer
    /// keeps its opt-in.
    #[test]
    fn diffusion_wave_engines_write_calibration_regions_by_default() {
        assert!(Engine::CoupledDiffusionWave.writes_calibration_regions());
        assert!(Engine::DiffusionWave.writes_calibration_regions());
        assert!(!Engine::SweElm.writes_calibration_regions());
        assert!(
            !super::BuildOptions::default()
                .gates
                .contains(super::Gate::SweRegions)
        );
    }

    /// Inside the qualified scope each form follows its `admitted` switch; outside it rain and
    /// Courant stepping keep their refusals whatever the switches say.
    #[test]
    fn rain_and_courant_are_admitted_only_inside_the_qualified_form() {
        let scope = |outside, rain, courant, infiltration| RainCourantScope {
            outside,
            rain,
            courant,
            infiltration,
            swe: false,
            hecras66: false,
        };
        let open = |admitted: bool| if admitted { None } else { Some(()) };
        assert_eq!(
            scope(None, true, false, false).gap().map(|_| ()),
            open(admitted::RAIN)
        );
        assert_eq!(
            scope(None, false, true, false).gap().map(|_| ()),
            open(admitted::COURANT)
        );
        assert_eq!(
            scope(None, true, true, false).gap().map(|_| ()),
            open(admitted::RAIN_COURANT)
        );
        assert_eq!(
            scope(None, true, false, true).gap().map(|_| ()),
            open(admitted::RAIN_CURVE_NUMBER)
        );
        for (rain, courant) in [(true, false), (false, true), (true, true)] {
            assert_eq!(
                scope(Some("with structures"), rain, courant, false).gap(),
                Some("with structures")
            );
        }
        assert!(QUALIFIED_FORM.contains("HEC-RAS 7.0"));
    }

    /// The solve report's provenance names the switch, the form and the evidence for each
    /// admitted form, and is absent outside the form or without rain and Courant stepping.
    #[test]
    fn admission_provenance_names_the_switch_form_and_evidence() {
        let scope = |outside, rain, courant, infiltration| RainCourantScope {
            outside,
            rain,
            courant,
            infiltration,
            swe: false,
            hecras66: false,
        };
        for (rain, courant, infiltration, switch, on) in [
            (true, false, false, "RAIN", admitted::RAIN),
            (false, true, false, "COURANT", admitted::COURANT),
            (true, true, false, "RAIN_COURANT", admitted::RAIN_COURANT),
            (
                true,
                false,
                true,
                "RAIN_CURVE_NUMBER",
                admitted::RAIN_CURVE_NUMBER,
            ),
        ] {
            let admission = scope(None, rain, courant, infiltration).admission();
            if !on {
                assert_eq!(admission, None);
                continue;
            }
            let admission = admission.expect("admitted form reports its provenance");
            assert_eq!(admission.switch, switch);
            assert_eq!(admission.form, QUALIFIED_FORM);
            assert!(admission.evidence.starts_with("Chippewa_2D p02, L2"));
            assert!(
                scope(Some("with structures"), rain, courant, infiltration)
                    .admission()
                    .is_none()
            );
        }
        assert_eq!(scope(None, false, false, false).admission(), None);
        let combined = scope(None, true, true, true).admission();
        if admitted::RAIN_COURANT_CURVE_NUMBER {
            let combined = combined.expect("Courant curve-number provenance");
            assert_eq!(combined.switch, "RAIN_COURANT_CURVE_NUMBER");
            assert_eq!(combined.form, QUALIFIED_FORM);
            assert_eq!(combined.evidence, super::RAIN_COURANT_CURVE_NUMBER_EVIDENCE);
            assert!(
                scope(Some("with structures"), true, true, true)
                    .admission()
                    .is_none()
            );
        } else {
            assert_eq!(combined, None);
        }
    }

    /// A standalone SWE-ELM area is admitted by default only under Courant stepping, with or
    /// without rain, and reports its own form and evidence; SWE-ELM rain on a fixed step and
    /// infiltration stay outside.
    #[test]
    fn swe_elm_courant_stepping_is_admitted_with_its_own_provenance() {
        let scope = |outside, rain, courant, infiltration| RainCourantScope {
            outside,
            rain,
            courant,
            infiltration,
            swe: true,
            hecras66: false,
        };
        for (rain, switch, on) in [
            (false, "SWE_COURANT", admitted::SWE_COURANT),
            (true, "SWE_RAIN_COURANT", admitted::SWE_RAIN_COURANT),
        ] {
            assert_eq!(scope(None, rain, true, false).gap().is_none(), on);
            let admission = scope(None, rain, true, false).admission();
            if !on {
                assert_eq!(admission, None);
                continue;
            }
            let admission = admission.expect("admitted SWE-ELM form reports its provenance");
            assert_eq!(admission.switch, switch);
            assert_eq!(admission.form, SWE_QUALIFIED_FORM);
            assert_eq!(admission.evidence, SWE_COURANT_EVIDENCE);
            assert!(
                scope(Some("with structures"), rain, true, false)
                    .admission()
                    .is_none()
            );
        }
        // Rain with a curve-number layer under Courant stepping has its own switch; the layer
        // itself is checked by `swe_courant_curve_number`.
        let curve_number = scope(None, true, true, true).admission();
        assert_eq!(
            curve_number.map(|a| (a.switch, a.evidence)),
            admitted::SWE_RAIN_COURANT_CURVE_NUMBER.then_some((
                super::SWE_CURVE_NUMBER_SWITCH,
                super::SWE_COURANT_CURVE_NUMBER_EVIDENCE
            ))
        );
        assert!(SWE_QUALIFIED_FORM.contains("SWE-ELM"));
    }
}

#[cfg(test)]
mod normal_depth_rain_flag_tests {
    use super::normal_depth_under_ungridded_rain;
    use fast_unsteady_bundle::hdf::H5;
    use fast_unsteady_h5::build::{attr_str, f32_dataset};
    use fast_unsteady_h5::{File, write_new};

    /// A scratch plan with or without a `Precipitation` group (with optional `Mode` attribute)
    /// and one normal-depth boundary, on a 2D flow area or on a reach.
    fn plan(name: &str, mode: Option<Option<&str>>, two_d: bool) -> (H5, std::path::PathBuf) {
        let file_name = format!("fun-nd-rain-{}-{name}.hdf", std::process::id());
        let path = std::env::temp_dir().join(file_name);
        let _ = std::fs::remove_file(&path);
        let mut file = File::default();
        for group in [
            "Event Conditions",
            "Event Conditions/Unsteady",
            "Event Conditions/Unsteady/Boundary Conditions",
            "Event Conditions/Unsteady/Boundary Conditions/Normal Depths",
        ] {
            file.group_attrs.push((group.into(), Vec::new()));
        }
        if let Some(mode) = mode {
            let attrs = mode
                .map(|value| vec![attr_str("Mode", value)])
                .unwrap_or_default();
            file.group_attrs
                .push(("Event Conditions/Meteorology".into(), Vec::new()));
            file.group_attrs
                .push((crate::precipitation::ROOT.into(), attrs));
        }
        let owner = if two_d {
            vec![attr_str("2D Flow Area", "A"), attr_str("BC Line", "out")]
        } else {
            vec![attr_str("River", "R")]
        };
        let line = "Event Conditions/Unsteady/Boundary Conditions/Normal Depths/out";
        file.datasets.push(f32_dataset(line, &[1], &[0.001], owner));
        write_new(&file, &path).expect("write scratch HDF");
        (H5::open(&path).expect("open scratch HDF"), path)
    }

    #[test]
    fn a_group_without_gridded_rain_refuses_only_a_2d_normal_depth_line() {
        for (name, mode, two_d, gridded, refused) in [
            ("mode-none-2d", Some(Some("None")), true, false, false),
            ("mode-station-2d", Some(Some("Station")), true, false, true),
            ("mode-missing-2d", Some(None), true, false, true),
            ("gridded-2d", Some(Some("Gridded")), true, true, false),
            ("no-group-2d", None, true, false, false),
            (
                "mode-station-reach",
                Some(Some("Station")),
                false,
                false,
                false,
            ),
        ] {
            let (h5, path) = plan(name, mode, two_d);
            assert_eq!(
                normal_depth_under_ungridded_rain(&h5, gridded).unwrap(),
                refused,
                "{name}"
            );
            drop(h5);
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// Curve-number infiltration and percent impervious under Courant stepping.
#[cfg(test)]
mod courant_infiltration_tests {
    use super::{
        AreaInfiltration, Gate, INFILTRATION, InfiltrationContext, PERCENT_IMPERVIOUS,
        RAIN_COURANT_CURVE_NUMBER_EVIDENCE, RainCourantScope, Refusal, admission, admitted,
        courant_reset_applies, courant_reset_refusal, infiltration_refusals_with,
    };

    const COURANT: InfiltrationContext = InfiltrationContext {
        two_d_only: true,
        diffusion_wave: true,
        areas: 1,
        courant: true,
        rain: true,
    };

    fn curve_number(impervious: bool) -> AreaInfiltration {
        AreaInfiltration {
            area: "Perimeter 1".into(),
            layer: Some(
                [
                    "Abstraction Ratio",
                    "Cell Center Classifications",
                    "Curve Number",
                    "Face Center Classifications",
                    "Minimum Infiltration Rate",
                    "Properties",
                ]
                .map(String::from)
                .to_vec(),
            ),
            properties: vec!["SCS Initial Loss Reset Time".into()],
            impervious: impervious.then(|| {
                [
                    "Cell Center Classifications",
                    "Face Center Classifications",
                    "Percent Impervious",
                ]
                .map(String::from)
                .to_vec()
            }),
        }
    }

    /// The refusals with the switch on.
    fn refusals(
        area: AreaInfiltration,
        context: InfiltrationContext,
    ) -> Vec<(&'static str, Option<Gate>)> {
        infiltration_refusals_with(&[area], &context, true)
            .into_iter()
            .map(|r| (r.key, r.gate))
            .collect()
    }

    /// With the rounding switch off, a Courant plan's refusals carry no gate, so no gate admits
    /// it: the percent-impervious refusal while its admission switch is off, and the
    /// curve-number refusal while that one is off.
    #[test]
    fn without_the_switch_courant_refusals_carry_no_gate() {
        for impervious in [false, true] {
            let out = infiltration_refusals_with(&[curve_number(impervious)], &COURANT, false);
            let mut expected = Vec::new();
            if impervious && !admitted::RAIN_COURANT_PERCENT_IMPERVIOUS {
                expected.push((
                    PERCENT_IMPERVIOUS,
                    None,
                    "Perimeter 1: percent impervious with Courant-controlled stepping \
                     (not qualified)",
                ));
            }
            if !admitted::RAIN_COURANT_CURVE_NUMBER {
                expected.push((
                    INFILTRATION,
                    None,
                    "Perimeter 1: curve-number infiltration with Courant-controlled stepping \
                     (not qualified)",
                ));
            }
            assert_eq!(
                out.iter()
                    .map(|r| (r.key, r.gate, r.detail.as_str()))
                    .collect::<Vec<_>>(),
                expected,
                "{impervious}"
            );
        }
    }

    /// The curve-number refusal under Courant stepping carries `Gate::InfiltrationCourant` only
    /// when Courant stepping is the plan's only issue. Every other context keeps an untagged
    /// refusal, so the gate cannot admit a dry plan, a multi-area plan or another equation set.
    #[test]
    fn courant_curve_number_refusal_is_gated_only_when_courant_is_the_only_issue() {
        if admitted::RAIN_COURANT_CURVE_NUMBER {
            assert!(refusals(curve_number(false), COURANT).is_empty());
        } else {
            assert_eq!(
                refusals(curve_number(false), COURANT),
                [(INFILTRATION, Some(Gate::InfiltrationCourant))]
            );
        }
        for context in [
            InfiltrationContext {
                rain: false,
                ..COURANT
            },
            InfiltrationContext {
                areas: 2,
                ..COURANT
            },
            InfiltrationContext {
                diffusion_wave: false,
                ..COURANT
            },
            InfiltrationContext {
                two_d_only: false,
                ..COURANT
            },
        ] {
            assert_eq!(
                refusals(curve_number(false), context),
                [(INFILTRATION, None)],
                "{context:?}"
            );
        }
        let fixed = InfiltrationContext {
            courant: false,
            ..COURANT
        };
        assert!(refusals(curve_number(false), fixed).is_empty());
    }

    /// Percent impervious under Courant stepping has its own switch and its own gate. On a fixed
    /// step the qualified layer is admitted; a layer outside the native members keeps the
    /// untagged refusal under Courant stepping too.
    #[test]
    fn percent_impervious_under_courant_has_its_own_gated_refusal() {
        let fixed = InfiltrationContext {
            courant: false,
            ..COURANT
        };
        assert!(refusals(curve_number(true), fixed).is_empty());
        let mut expected = Vec::new();
        if !admitted::RAIN_COURANT_PERCENT_IMPERVIOUS {
            expected.push((PERCENT_IMPERVIOUS, Some(Gate::ImperviousCourant)));
        }
        if !admitted::RAIN_COURANT_CURVE_NUMBER {
            expected.push((INFILTRATION, Some(Gate::InfiltrationCourant)));
        }
        assert_eq!(refusals(curve_number(true), COURANT), expected);
        let mut extra = curve_number(true);
        extra.impervious.as_mut().unwrap().push("Regions".into());
        assert_eq!(refusals(extra, COURANT)[0], (PERCENT_IMPERVIOUS, None));
        let detail = infiltration_refusals_with(&[curve_number(true)], &COURANT, true)
            .into_iter()
            .find(|r| r.key == PERCENT_IMPERVIOUS)
            .map(|r| r.detail);
        if !admitted::RAIN_COURANT_PERCENT_IMPERVIOUS {
            assert_eq!(
                detail.as_deref(),
                Some(
                    "Perimeter 1: percent impervious with Courant-controlled stepping (not qualified)"
                )
            );
        }
    }

    /// A run that can reach the SCS initial-loss reset time under Courant stepping stays refused
    /// by `geometry.2d_infiltration`, tagged with the gate, while the reset switch is off, even
    /// once the curve-number switch opens. The Chippewa references (4 h run, 24 h reset) never
    /// reach it; stock BaldEagle p06 does.
    #[test]
    fn a_run_reaching_the_reset_time_stays_refused_under_courant() {
        // Checked only when the curve-number switch is on and the reset switch is off.
        assert!(courant_reset_applies(&COURANT, (true, false)));
        assert!(!courant_reset_applies(&COURANT, (false, false)));
        assert!(!courant_reset_applies(&COURANT, (true, true)));
        for context in [
            InfiltrationContext {
                courant: false,
                ..COURANT
            },
            InfiltrationContext {
                rain: false,
                ..COURANT
            },
            InfiltrationContext {
                areas: 2,
                ..COURANT
            },
        ] {
            assert!(
                !courant_reset_applies(&context, (true, false)),
                "{context:?}"
            );
        }
        let hour = 3600.0;
        assert_eq!(courant_reset_refusal("A", 4.0 * hour, 24.0 * hour), None);
        assert_eq!(courant_reset_refusal("A", 4.0 * hour, f64::INFINITY), None);
        for (run, reset) in [
            (30.0 * hour, 24.0 * hour),
            (24.0 * hour, 24.0 * hour),
            (4.0 * hour, 0.5 * hour),
            (f64::INFINITY, 24.0 * hour),
            (4.0 * hour, 0.0),
            (4.0 * hour, f64::NAN),
            (4.0 * hour, f64::NEG_INFINITY),
        ] {
            let refusal: Refusal =
                courant_reset_refusal("A", run, reset).expect("a reachable reset is refused");
            assert_eq!(refusal.key, INFILTRATION, "{run} {reset}");
            assert_eq!(
                refusal.gate,
                Some(Gate::InfiltrationCourant),
                "{run} {reset}"
            );
        }
    }

    /// The switches imply their components: percent impervious and the reset under Courant need
    /// the curve-number switch, which needs rain with Courant and rain with curve number; the
    /// p06 combined cell needs the curve-number switch.
    #[test]
    fn courant_infiltration_switches_imply_their_components() {
        for (switch, needs, what) in [
            (
                admitted::RAIN_COURANT_PERCENT_IMPERVIOUS,
                admitted::RAIN_COURANT_CURVE_NUMBER,
                "RAIN_COURANT_PERCENT_IMPERVIOUS needs RAIN_COURANT_CURVE_NUMBER",
            ),
            (
                admitted::RAIN_COURANT_CURVE_NUMBER_RESET,
                admitted::RAIN_COURANT_CURVE_NUMBER,
                "RAIN_COURANT_CURVE_NUMBER_RESET needs RAIN_COURANT_CURVE_NUMBER",
            ),
            (
                admitted::RAIN_COURANT_CURVE_NUMBER,
                admitted::RAIN_COURANT && admitted::RAIN_CURVE_NUMBER,
                "RAIN_COURANT_CURVE_NUMBER needs RAIN_COURANT and RAIN_CURVE_NUMBER",
            ),
            (
                admission::structures::SAME_MESH_GATED_RAIN_COURANT_CURVE_NUMBER,
                admitted::RAIN_COURANT_CURVE_NUMBER,
                "SAME_MESH_GATED_RAIN_COURANT_CURVE_NUMBER needs RAIN_COURANT_CURVE_NUMBER",
            ),
        ] {
            assert!(!switch || needs, "{what}");
        }
    }

    /// The provenance arm for rain with Courant stepping and a curve-number layer reports its
    /// switch and evidence only when the switch is on, and never outside the qualified form.
    #[test]
    fn courant_curve_number_provenance_follows_its_switch() {
        let scope = |outside| RainCourantScope {
            outside,
            rain: true,
            courant: true,
            infiltration: true,
            swe: false,
            hecras66: false,
        };
        let admission = scope(None).admission();
        if admitted::RAIN_COURANT_CURVE_NUMBER {
            let admission = admission.expect("the open switch reports its provenance");
            assert_eq!(admission.switch, "RAIN_COURANT_CURVE_NUMBER");
            assert_eq!(admission.evidence, RAIN_COURANT_CURVE_NUMBER_EVIDENCE);
        } else {
            assert_eq!(admission, None);
        }
        assert_eq!(scope(Some("with structures")).admission(), None);
    }

    /// The gate keys the docs name for measuring runs are the ones the gates parse.
    #[test]
    fn courant_infiltration_gate_keys_are_stable() {
        assert_eq!(
            Gate::parse("geometry.2d_infiltration.courant"),
            Some(Gate::InfiltrationCourant)
        );
        assert_eq!(
            Gate::parse("geometry.2d_percent_impervious.courant"),
            Some(Gate::ImperviousCourant)
        );
        assert!(!Gate::InfiltrationCourant.applies_to_coupled());
        assert!(!Gate::ImperviousCourant.applies_to_coupled());
    }
}

#[cfg(test)]
mod courant_bounds_tests {
    use super::{COURANT_BOUNDS, courant_bounds_refusal};
    use crate::adaptive::{HALF_MAX_MESSAGE, NativeCourantControls};

    fn bounds(minimum: f64, maximum: f64) -> NativeCourantControls {
        NativeCourantControls {
            minimum,
            maximum,
            count_to_double: 5,
            max_doublings: 1,
            max_halvings: 2,
        }
    }

    /// The refusal of CH-lt revision 1 (Min 5, Max 10), which HEC-RAS 7.0.2 rejected at its data
    /// check, names its own key and HEC-RAS's message and carries no gate; revision 2 (Max 11)
    /// passes.
    #[test]
    fn courant_bounds_refusal_names_the_key_and_the_hec_message() {
        let refused = courant_bounds_refusal(bounds(5.0, 10.0)).expect("Min 5, Max 10 refuses");
        assert_eq!(refused.key, COURANT_BOUNDS);
        assert_eq!(refused.planned, "out of scope");
        assert_eq!(refused.gate, None);
        assert!(
            refused
                .detail
                .starts_with("Min Courant 5 is not below half of Max Courant 10; ")
        );
        assert!(refused.detail.ends_with(&format!("\"{HALF_MAX_MESSAGE}\"")));
        let fractional = courant_bounds_refusal(bounds(f64::from(0.15_f32), f64::from(0.3_f32)))
            .expect("Min 0.15, Max 0.3 refuses");
        assert!(
            fractional
                .detail
                .starts_with("Min Courant 0.15 is not below half of Max Courant 0.3; ")
        );
        assert!(courant_bounds_refusal(bounds(5.0, 11.0)).is_none());
        assert!(courant_bounds_refusal(bounds(1.5, 4.0)).is_none());
    }
}

#[cfg(test)]
mod courant_switch_tests {
    use super::courant_switch_refusals;
    use crate::adaptive::COURANT_ACCEPT_NATIVE_ENV;
    use crate::assumed_rules::{
        AssumedRules, COURANT_VELOCITY_ENV, LADDER_EDGES_ENV, STEP_FROM_HOURS_ENV,
    };

    #[test]
    fn the_acceptance_switch_with_a_courant_assumption_switch_refuses_and_names_both() {
        let off = AssumedRules::default();
        let velocity = AssumedRules {
            courant_velocity: true,
            ..off
        };
        let hours = AssumedRules {
            step_from_hours: true,
            ..off
        };
        let edges = AssumedRules {
            ladder_edges: true,
            ..off
        };
        for (rules, other) in [
            (velocity, COURANT_VELOCITY_ENV),
            (hours, STEP_FROM_HOURS_ENV),
            (edges, LADDER_EDGES_ENV),
        ] {
            let refused = courant_switch_refusals(true, rules);
            assert_eq!(refused.len(), 1, "{other}");
            let key = refused[0].key;
            assert!(key.contains(COURANT_ACCEPT_NATIVE_ENV), "{key}");
            assert!(key.contains(other), "{key}");
            assert_eq!(refused[0].gate, None);
            // Without the acceptance switch the assumption switch is not refused.
            assert!(courant_switch_refusals(false, rules).is_empty());
        }
        // The acceptance switch alone, or with the rain switches, is not refused.
        assert!(courant_switch_refusals(true, off).is_empty());
        let rain = AssumedRules {
            rain_last: true,
            rain_sum_order: true,
            ..off
        };
        assert!(courant_switch_refusals(true, rain).is_empty());
        let all = AssumedRules {
            courant_velocity: true,
            step_from_hours: true,
            ladder_edges: true,
            ..off
        };
        assert_eq!(courant_switch_refusals(true, all).len(), 3);
    }
}
