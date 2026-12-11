//! Production routing of 2D plans (the `fast-unsteady solve` path).
//!
//! [`precheck`] and [`build`] classify a bundle that carries `Geometry/2D Flow Areas` into one
//! of the qualified engine paths, or into typed refusals with stable keys. [`solve`] then runs
//! the path with the same model construction, PARDISO settings and result-tree assembly as the
//! parity oracles:
//!
//! | Engine | Oracle | Construction |
//! |---|---|---|
//! | 2D diffusion wave | `dw_trial`, `pool_connection_oracle` | [`Model::read`], fixed-step outputs on one worker, [`Model::fixed_step_result_tree`] (placeholder reach included) |
//! | 2D SWE-ELM | `swe_trial`, `p19_swe_oracle` | [`swe_elm::model::fixed_step_results`] |
//! | 1D finite difference + 2D diffusion wave | `lateral_coupling_oracle` | [`LateralCoupledModel::read`], `run`, `fixed_step_result_tree` |
//!
//! Backends: MKL uses [`dw::mkl_solver`] (PARDISO `NativeSpd::Direct`, fixed pattern) for DW
//! and `PardisoSolver::native_spd(partial)` for SWE-ELM, exactly as the oracles; faer uses
//! [`dw::faer_solver`].

use crate::adaptive::NativeCourantControls;
use crate::boundary::BoundaryKind;
use crate::model::{LateralCoupledModel, Model};
use fast_unsteady_bundle::{Bundle, hdf::Value};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::ResultsTree;
use fast_unsteady_results::twod::DssIntervals;

const AREAS: &str = "Geometry/2D Flow Areas/Attributes";
const STRUCTURES: &str = "Geometry/Structures/Attributes";
const STORAGE: &str = "Geometry/Storage Areas/Attributes";
/// Land-cover calibration regions; one row per region.
const CALIBRATION_REGIONS: &str = "Geometry/Land Cover (Manning's n)/Attributes";

/// A qualified 2D engine path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// 2D-only plan, diffusion wave, optionally one gated storage-area connection.
    DiffusionWave,
    /// 2D-only plan, SWE-ELM, optionally one gated storage-area connection.
    SweElm,
    /// One classic finite-difference reach linked to one DW mesh by lateral structures.
    CoupledDiffusionWave,
}

impl Engine {
    /// Stable engine name reported by the CLI.
    pub fn name(self) -> &'static str {
        match self {
            Self::DiffusionWave => "2d_diffusion_wave",
            Self::SweElm => "2d_swe_elm",
            Self::CoupledDiffusionWave => "1d_2d_coupled_diffusion_wave",
        }
    }
}

/// Linear-solver backend for the 2D correction systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Faer,
    Mkl,
    Amg,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Self::Faer => "faer",
            Self::Mkl => "mkl",
            Self::Amg => "amg",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "faer" => Some(Self::Faer),
            "mkl" => Some(Self::Mkl),
            "amg" => Some(Self::Amg),
            _ => None,
        }
    }

    /// Whether this build can run the backend.
    pub fn available(self) -> bool {
        match self {
            Self::Faer => cfg!(feature = "faer"),
            Self::Mkl => cfg!(feature = "mkl-link"),
            Self::Amg => true,
        }
    }

    /// The parity backend (linked oneMKL) when built, otherwise faer.
    pub fn default_available() -> Option<Self> {
        [Self::Mkl, Self::Faer].into_iter().find(|b| b.available())
    }
}

/// A typed refusal: stable key, human detail, planned phase.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub key: &'static str,
    pub detail: String,
    pub planned: &'static str,
}

fn refusal(key: &'static str, detail: impl Into<String>, planned: &'static str) -> Refusal {
    Refusal {
        key,
        detail: detail.into(),
        planned,
    }
}

/// A route-specific refusal for a requested linear solver.
pub fn solver_refusal(engine: Engine, backend: Backend) -> Option<Refusal> {
    (engine == Engine::SweElm && backend == Backend::Amg).then(|| {
        refusal(
            "solver.amg_route_unqualified",
            "solver amg is not qualified on the 2D SWE-ELM route; use the default solver (omit --solver)",
            "P4b",
        )
    })
}

fn texts(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::Texts(v)) => v.clone(),
        Some(Value::Text(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
}

fn rows(bundle: &Bundle, path: &str) -> Result<u64, String> {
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

/// Plan-level checks that need no model construction. An empty result means the plan may be
/// built by [`build`].
pub fn precheck(bundle: &Bundle) -> Result<Vec<Refusal>, String> {
    let parameters = &bundle.summary.plan_parameters;
    let mut out = Vec::new();
    let two_d_only = parameters.get("2D Only").and_then(Value::as_text) == Some("True");
    let finite_volume =
        parameters.get("1D Methodology").and_then(Value::as_text) == Some("Finite Volume");
    if !two_d_only && finite_volume {
        out.push(refusal(
            "plan.2d_with_fv1d",
            "1D finite-volume reaches coupled to 2D flow areas",
            "P3",
        ));
    }
    let areas = rows(bundle, AREAS)?;
    if areas != 1 && !two_mesh_candidate(bundle, areas, two_d_only)? {
        out.push(refusal(
            "geometry.2d_multiple_areas",
            format!("{areas} 2D flow areas (one is qualified)"),
            "P4",
        ));
    }
    let mut equations = texts(parameters.get("2D Equation Set"));
    equations.sort();
    equations.dedup();
    match equations.as_slice() {
        [e] if e == "Diffusion Wave" => {}
        [e] if e == "SWE-ELM" => {
            if !two_d_only {
                out.push(refusal(
                    "plan.2d_equation_set",
                    "SWE-ELM with 1D reaches (coupled SWE-ELM is not qualified)",
                    "P4b",
                ));
            }
        }
        [e] if e == "SWE-LIA" => out.push(refusal(
            "plan.2d_equation_set",
            "2D Equation Set = SWE-LIA",
            "unowned",
        )),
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
    if NativeCourantControls::read(&bundle.h5)?.is_some() {
        out.push(refusal(
            "plan.2d_adaptive_time_step",
            "Courant-controlled adaptive computation interval",
            "P4",
        ));
    }
    let startup = bundle
        .h5
        .attrs("Event Conditions/Unsteady/Initial Conditions")?
        .get("Startup Mode")
        .and_then(Value::as_text)
        .map(str::to_owned);
    if startup.as_deref() != Some("Computed") {
        out.push(refusal(
            "ic.2d_startup_mode",
            format!("Startup Mode = {startup:?} with 2D flow areas"),
            "P5",
        ));
    }
    Ok(out)
}

/// Two 2D areas joined only by SA/2D connections between different areas, in a 2D-only
/// diffusion-wave plan. Such a plan goes on to [`build`], where `MeshLink::read_all` admits
/// only the qualified Dam form (BaldEagle p18). Same-mesh connections (BaldEagle p03/p04) and
/// any other multi-area plan keep the `geometry.2d_multiple_areas` refusal.
fn two_mesh_candidate(bundle: &Bundle, areas: u64, two_d_only: bool) -> Result<bool, String> {
    let mut equations = texts(bundle.summary.plan_parameters.get("2D Equation Set"));
    equations.dedup();
    if areas != 2 || !two_d_only || equations != ["Diffusion Wave"] {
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
    pub detail: String,
}

impl Engine {
    /// Whether the engine writes `Calibration Regions` output. Only the coupled diffusion-wave
    /// path does (for a dry mesh; it fails the solve otherwise). The 2D-only engines do not.
    pub fn writes_calibration_regions(self) -> bool {
        matches!(self, Self::CoupledDiffusionWave)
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
    let parameters = &bundle.summary.plan_parameters;
    let two_d_only = parameters.get("2D Only").and_then(Value::as_text) == Some("True");
    let swe = texts(parameters.get("2D Equation Set"))
        .first()
        .is_some_and(|e| e == "SWE-ELM");
    let structures = rows(bundle, STRUCTURES)?;
    let storage = rows(bundle, STORAGE)?;
    let rejected = |engine: Engine, e: String| {
        Ok(Err(refusal(
            "route.model_rejected",
            format!("{}: {e}", engine.name()),
            "P4",
        )))
    };
    if two_d_only {
        let engine = if swe {
            Engine::SweElm
        } else {
            Engine::DiffusionWave
        };
        let model =
            match Model::read_equation(bundle, if swe { "SWE-ELM" } else { "Diffusion Wave" }) {
                Ok(m) => m,
                Err(e) => return rejected(engine, e),
            };
        if model.precipitation.is_some() {
            return rejected(engine, "gridded precipitation is not qualified".into());
        }
        if swe && let Err(e) = swe_preconditions(bundle, &model) {
            return rejected(engine, e);
        }
        let links = model.mesh_link_count() as u64;
        if rows(bundle, AREAS)? == 2 {
            // `precheck` passed only DW plans whose structures all join the two areas; the
            // reader has refused every connection other than the qualified Dam form.
            if swe || links == 0 || links != structures {
                return rejected(
                    engine,
                    format!(
                        "two 2D flow areas need every structure to be a qualified SA/2D Dam                          connection ({links} of {structures} admitted)"
                    ),
                );
            }
            return Ok(Ok(Route {
                engine,
                accounts_structures: true,
                accounts_storage_areas: false,
                accounts_lateral_inflows: false,
                accounts_calibration_regions: engine.writes_calibration_regions(),
                detail: "two 2D flow areas joined by the qualified SA/2D Dam connection".into(),
            }));
        }
        if links != 0 {
            return rejected(engine, "SA/2D two-mesh links need two 2D flow areas".into());
        }
        let connection = model.pool_connection.is_some();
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
            accounts_structures: connection && structures == 1,
            accounts_storage_areas: pool.is_some(),
            accounts_lateral_inflows: pool.is_some_and(|pool| inflows_enter_pool(bundle, &pool)),
            accounts_calibration_regions: engine.writes_calibration_regions(),
            detail: if connection {
                "one 2D flow area with one gated storage-area connection".into()
            } else {
                "one 2D flow area".into()
            },
        }))
    } else {
        let engine = Engine::CoupledDiffusionWave;
        let model = match LateralCoupledModel::read(bundle) {
            Ok(m) => m,
            Err(e) => return rejected(engine, e),
        };
        let laterals = model.river.mesh_laterals.len() as u64;
        Ok(Ok(Route {
            engine,
            accounts_structures: laterals == structures,
            accounts_storage_areas: false,
            accounts_lateral_inflows: false,
            accounts_calibration_regions: engine.writes_calibration_regions(),
            detail: format!(
                "one reach and one 2D flow area linked by {laterals} lateral structure(s)"
            ),
        }))
    }
}

/// The preconditions `swe_elm::model::fixed_step_results` checks before and inside its run,
/// evaluated without running (keep in step with `swe_elm/model.rs`).
fn swe_preconditions(bundle: &Bundle, model: &Model) -> Result<(), String> {
    let parameters = &bundle.summary.plan_parameters;
    if model.pool_connection.is_none()
        && model
            .boundaries
            .iter()
            .flatten()
            .any(|line| matches!(line.kind, BoundaryKind::NormalDepth { .. }))
    {
        return Err("structure-free SWE-ELM requires flow or stage boundaries".into());
    }
    if model.pool_connection.is_some()
        && bundle
            .h5
            .compound_number(STRUCTURES, "Use Velocity into 2D")?
            != [0.0]
    {
        return Err("SWE-ELM connection momentum transfer is unsupported".into());
    }
    if model.geometry.areas.len() != 1
        || model.native_courant.is_some()
        || model.areas[0].step.theta != 1.0
        || !matches!(parameters.get("2D Advanced Convergence"), Some(Value::Ints(a)) if a == &[0])
        || !matches!(parameters.get("2D Boundary Condition Volume Check"), Some(Value::Texts(a)) if a == &["False"])
    {
        return Err("SWE-ELM output requires one unit-theta area with fixed steps, prescribed boundaries and standard convergence".into());
    }
    let span = model.end - model.start;
    let hydrograph =
        fast_unsteady_results::twod::DssIntervals::read(bundle, model.base_step_seconds)?
            .hydrograph_seconds;
    if span % model.output_seconds != 0 || span % hydrograph != 0 {
        return Err("SWE-ELM output intervals must divide the simulation span".into());
    }
    Ok(())
}

/// A completed 2D solve.
#[derive(Debug)]
pub struct Solved {
    pub tree: ResultsTree,
    /// Engine (and, for SWE-ELM, result collection) wall time in seconds.
    pub run_s: f64,
    /// The correction solver used, as the oracles name it.
    pub linear_solver: &'static str,
    /// Observer-only counters of steps accepted without converging.
    pub telemetry: crate::telemetry::SolveTelemetry,
}

type MakeSolver = fn() -> Box<dyn LinearSolver>;

#[cfg(feature = "mkl-link")]
#[link(name = "mkl_rt")]
unsafe extern "C" {
    fn MKL_Set_Num_Threads_Local(n: i32) -> i32;
}

/// Holds oneMKL at one thread on the calling thread for a 2D MKL solve, as the parity runs do
/// (the native baselines are one-core, and 2D results are bitwise only at a fixed core count).
/// The DW and SWE-ELM PARDISO modes do not pin threads themselves, so without this the result
/// would depend on `MKL_NUM_THREADS` in the caller's environment.
#[cfg(feature = "mkl-link")]
struct OneMklThread(i32);

#[cfg(feature = "mkl-link")]
impl OneMklThread {
    fn new() -> Self {
        fast_unsteady_linalg::mkl_sequential_layer();
        // SAFETY: plain oneMKL service call; the previous thread-local value is restored on drop.
        Self(unsafe { MKL_Set_Num_Threads_Local(1) })
    }
}

#[cfg(feature = "mkl-link")]
impl Drop for OneMklThread {
    fn drop(&mut self) {
        // SAFETY: restores the value returned by the call in `new`.
        unsafe { MKL_Set_Num_Threads_Local(self.0) };
    }
}

/// oneMKL threads a 2D MKL solve uses (the CLI reports it).
pub const MKL_THREADS: usize = 1;

fn dw_solver(backend: Backend) -> Result<(MakeSolver, &'static str), String> {
    match backend {
        #[cfg(feature = "mkl-link")]
        Backend::Mkl => Ok((crate::dw::mkl_solver, "mkl-pardiso-native-spd")),
        #[cfg(feature = "faer")]
        Backend::Faer => Ok((crate::dw::faer_solver, "faer-sparse-cholesky")),
        Backend::Amg => Ok((crate::dw::amg_solver, "amg-spd")),
        #[allow(unreachable_patterns)]
        other => Err(format!(
            "2D backend {} is unavailable in this build",
            other.name()
        )),
    }
}

/// Run a routed 2D plan. SWE-ELM shares its face and fit loops among `threads` workers
/// (one: serial); the result is the one-thread result bit for bit, and the linear solver
/// keeps one thread. Diffusion wave runs one worker: threading measured slower there.
pub fn solve(
    bundle: &Bundle,
    engine: Engine,
    backend: Backend,
    threads: usize,
) -> Result<Solved, String> {
    if let Some(refusal) = solver_refusal(engine, backend) {
        return Err(format!("{}: {}", refusal.key, refusal.detail));
    }
    // Callers that skip the capability report must not get results missing the regions' output.
    let regions = calibration_regions(bundle)?;
    if regions > 0 && !engine.writes_calibration_regions() {
        return Err(format!(
            "{}: {regions} land-cover calibration region(s); this path does not write their 'Calibration Regions' output",
            engine.name()
        ));
    }
    #[cfg(feature = "mkl-link")]
    let _mkl_threads = (backend == Backend::Mkl).then(OneMklThread::new);
    let start = std::time::Instant::now();
    match engine {
        Engine::DiffusionWave => {
            let (make, name) = dw_solver(backend)?;
            let model = Model::read(bundle)?;
            let dss = DssIntervals::read(bundle, model.base_step_seconds)?;
            let output = model.run_fixed_step_outputs(make, dss.hydrograph_seconds)?;
            let run_s = start.elapsed().as_secs_f64();
            let tree = model.fixed_step_result_tree(bundle, &output)?;
            Ok(Solved {
                tree,
                run_s,
                linear_solver: name,
                telemetry: Default::default(),
            })
        }
        Engine::SweElm => {
            if !backend.available() {
                return Err(format!(
                    "2D backend {} is unavailable in this build",
                    backend.name()
                ));
            }
            let make = |_partial: bool| -> Box<dyn LinearSolver> {
                match backend {
                    #[cfg(feature = "mkl-link")]
                    Backend::Mkl => Box::new(
                        fast_unsteady_linalg::pardiso::PardisoSolver::native_spd(_partial),
                    ),
                    #[cfg(feature = "faer")]
                    Backend::Faer if _partial => crate::dw::faer_variable_pattern_solver(),
                    #[cfg(feature = "faer")]
                    Backend::Faer => crate::dw::faer_solver(),
                    #[allow(unreachable_patterns)]
                    _ => unreachable!("backend availability is checked above"),
                }
            };
            let (tree, tally) =
                crate::swe_elm::model::fixed_step_results_with_telemetry(bundle, make, threads)?;
            Ok(Solved {
                tree,
                run_s: start.elapsed().as_secs_f64(),
                linear_solver: match backend {
                    Backend::Mkl => "mkl-pardiso-native-spd",
                    Backend::Faer => "faer-sparse-cholesky",
                    Backend::Amg => unreachable!("AMG was refused before the solve"),
                },
                telemetry: crate::telemetry::SolveTelemetry {
                    swe_elm: Some(tally),
                    ..Default::default()
                },
            })
        }
        Engine::CoupledDiffusionWave => {
            let (make, name) = dw_solver(backend)?;
            let model = LateralCoupledModel::read(bundle)?;
            let started = std::time::Instant::now();
            let output = model.run(make)?;
            let seconds = started.elapsed().as_secs_f64();
            let telemetry = crate::telemetry::SolveTelemetry {
                coupling: Some(output.coupling_tally),
                coupled_river: Some((output.river.telemetry, output.river.nonconverged_steps)),
                ..Default::default()
            };
            let tree = model.fixed_step_result_tree(bundle, &output, seconds)?;
            Ok(Solved {
                tree,
                run_s: seconds,
                linear_solver: name,
                telemetry,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_swe_elm_refuses_the_amg_backend() {
        let refusal = solver_refusal(Engine::SweElm, Backend::Amg).unwrap();
        assert_eq!(refusal.key, "solver.amg_route_unqualified");
        assert_eq!(refusal.planned, "P4b");
        assert!(refusal.detail.contains("use the default solver"));
        assert!(solver_refusal(Engine::DiffusionWave, Backend::Amg).is_none());
        assert!(solver_refusal(Engine::CoupledDiffusionWave, Backend::Amg).is_none());
        assert!(solver_refusal(Engine::SweElm, Backend::Mkl).is_none());
        assert!(solver_refusal(Engine::SweElm, Backend::Faer).is_none());
    }

    #[test]
    fn solve_refuses_swe_elm_amg_without_a_capability_report() {
        let Some(path) = std::env::var_os("FAST_UNSTEADY_SWE_TRIAL_BUNDLE") else {
            eprintln!("set FAST_UNSTEADY_SWE_TRIAL_BUNDLE to run the route::solve guard test");
            return;
        };
        let bundle = Bundle::open(std::path::Path::new(&path), None).unwrap();
        let error = solve(&bundle, Engine::SweElm, Backend::Amg, 1).unwrap_err();
        assert!(
            error.starts_with("solver.amg_route_unqualified:"),
            "{error}"
        );
        assert!(error.contains("use the default solver"), "{error}");
    }

    /// Only the coupled path writes `Calibration Regions`; the dispatcher converts the bundle
    /// report's `geometry.calibration_region_output` refusal on that path alone, and `solve`
    /// refuses regions on the others.
    #[test]
    fn only_the_coupled_path_writes_calibration_regions() {
        assert!(Engine::CoupledDiffusionWave.writes_calibration_regions());
        assert!(!Engine::DiffusionWave.writes_calibration_regions());
        assert!(!Engine::SweElm.writes_calibration_regions());
    }
}
