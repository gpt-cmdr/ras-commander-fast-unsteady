//! One open bundle, independent admissions for the five explicit solver requests.
//! Plan support and host availability are separate, as in capabilities and describe.

use crate::{
    Args, Assessment, CapabilityReport, Route, RuleSet, accuracy_tier, assess_capabilities,
    capability_exit_code, capability_hints, correction_refused, describe, dispatch, opt_in_hints,
    setting_refusal_entry, solver_env,
};
use fast_unsteady_2d::route::{self, Backend};
use fast_unsteady_bundle::{Bundle, hdf::Value as Parameter, omitted_outputs::OmittedOutputs};
use fast_unsteady_linalg::settings;
use serde::Serialize;
use serde_json::{Value, json};

// The smaller of the two large DW meshes timed on both backends in the December 17 benchmarks.
// A conservative preference, not an estimate of this host's break-even point.
const GPU_DW_CELLS: u64 = 292_000;

#[derive(Serialize)]
struct PlanSummary<'a> {
    has_1d: bool,
    has_2d: bool,
    cell_count_2d: Option<u64>,
    equation_set: Option<&'a str>,
    route_kind: &'static str,
    host_gpu_available: bool,
}

impl<'a> PlanSummary<'a> {
    fn read(b: &'a Bundle, host_gpu_available: bool) -> Result<Self, String> {
        let p = &b.summary.plan_parameters;
        let has_2d = dispatch::has_2d(b)?;
        // A 2D-only file may contain placeholder cross sections. Follow the dispatcher's flag.
        let has_1d = !has_2d || p.get("2D Only").and_then(Parameter::as_text) != Some("True");
        let equation_set = match p.get("2D Equation Set").filter(|_| has_2d) {
            Some(Parameter::Text(name)) => Some(name.as_str()),
            Some(Parameter::Texts(sets)) => sets.first().map(|first| {
                if sets.iter().all(|set| set == first) {
                    first.as_str()
                } else {
                    "mixed"
                }
            }),
            _ => None,
        };
        Ok(Self {
            has_1d,
            has_2d,
            cell_count_2d: if has_2d {
                route::physical_cells(b).ok()
            } else {
                Some(0)
            },
            equation_set,
            route_kind: if !has_2d {
                "1d"
            } else if has_1d {
                "coupled"
            } else {
                "2d-only"
            },
            host_gpu_available,
        })
    }

    fn swe(&self) -> bool {
        matches!(self.equation_set, Some("SWE-ELM" | "SWE-LIA"))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Supported,
    SupportedWithOptIn,
    Refused,
}

/// How a solver on a plan's route responds to `--threads N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Threading {
    /// Ignores `--threads N > 1` and executes on 1 CPU thread (`max_threads: 1`).
    Single,
    /// Honors `--threads N` across multiple CPU threads (`max_threads: null`, or a finite
    /// small-mesh cap such as 4 for standalone 2D diffusion wave below 10,000 physical cells).
    Multi,
    /// Steps on the CUDA device; CPU `--threads` does not govern stepping (`max_threads: null`).
    Device,
}

/// Pre-run threading capability for `route` and `backend` on a plan with `cell_count_2d` physical
/// 2D cells, matching what `solve` executes and reports in `threads`.
pub(crate) fn route_threading(
    route: Route,
    backend: Option<Backend>,
    cell_count_2d: Option<u64>,
) -> (Threading, Option<usize>) {
    if backend.is_some_and(Backend::is_resident) {
        return (Threading::Device, None);
    }
    match route {
        Route::Fd1d
        | Route::Fv1d { .. }
        | Route::TwoD(
            route::Engine::CoupledDiffusionWave
            | route::Engine::CoupledFv1dDiffusionWave
            | route::Engine::DirectCoupledDiffusionWave,
        ) => (Threading::Single, Some(1)),
        Route::TwoD(route::Engine::DiffusionWave) => {
            let cap = cell_count_2d
                .filter(|&n| n < route::DW_THREADS_MIN_CELLS)
                .map(|_| route::DW_SMALL_MESH_THREADS);
            (Threading::Multi, cap)
        }
        Route::TwoD(
            route::Engine::SweElm | route::Engine::SweLia | route::Engine::CoupledSweElm,
        ) => (Threading::Multi, None),
    }
}

#[derive(Serialize)]
struct Row {
    solver: &'static str,
    status: Status,
    available_on_host: bool,
    unavailable_reason: Option<String>,
    opt_in_keys: Vec<String>,
    plain_reason: Option<&'static str>,
    reason_key: Option<String>,
    qualified: bool,
    route: Option<&'static str>,
    threading: Option<Threading>,
    max_threads: Option<usize>,
    exit_code: u8,
    refusals: Vec<Value>,
    warnings: Vec<Value>,
    unqualified_keys: Vec<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    omitted_outputs: Option<OmittedOutputs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    opt_in: Option<Value>,
}

impl Row {
    fn new(backend: Backend, unavailable: Option<String>) -> Self {
        Self {
            solver: backend.name(),
            status: Status::Refused,
            available_on_host: unavailable.is_none(),
            unavailable_reason: unavailable,
            opt_in_keys: Vec::new(),
            plain_reason: None,
            reason_key: None,
            qualified: false,
            route: None,
            threading: None,
            max_threads: None,
            exit_code: 3,
            refusals: Vec::new(),
            warnings: Vec::new(),
            unqualified_keys: Vec::new(),
            omitted_outputs: None,
            opt_in: None,
        }
    }
}

#[derive(Serialize)]
struct Recommendation {
    solver: &'static str,
    hint: String,
}

fn recommend(plan: &PlanSummary<'_>, rows: &[Row]) -> Option<Recommendation> {
    let cells = plan.cell_count_2d;
    let order = if !plan.has_1d
        && plan.equation_set == Some("Diffusion Wave")
        && plan.host_gpu_available
        && cells.is_some_and(|n| n >= GPU_DW_CELLS)
    {
        ["gpu-amg-vram", "gpu-amg", "faer", "mkl", "amg"]
    } else if !plan.has_1d
        && (plan.equation_set == Some("Diffusion Wave")
            || cells.is_some_and(|n| (1..crate::SMALL_MESH_LIMIT).contains(&n)))
    {
        ["faer", "mkl", "amg", "gpu-amg", "gpu-amg-vram"]
    } else {
        ["mkl", "faer", "amg", "gpu-amg", "gpu-amg-vram"]
    };
    let solver = [Status::Supported, Status::SupportedWithOptIn]
        .into_iter()
        .find_map(|status| {
            order.into_iter().find(|name| {
                rows.iter()
                    .any(|row| row.solver == *name && row.available_on_host && row.status == status)
            })
        })?;
    let mut hint = match (plan.has_1d, plan.has_2d) {
        (true, true) => "Coupled 1D and 2D".to_owned(),
        (true, false) => "1D only".to_owned(),
        _ => "2D only".to_owned(),
    };
    if plan.has_2d {
        if let Some(eq @ ("Diffusion Wave" | "SWE-ELM" | "SWE-LIA")) = plan.equation_set {
            hint.push_str(&format!(", {eq}"));
        }
        if let Some(n) = cells {
            hint.push_str(&format!(", {n} cells"));
        }
        if solver.starts_with("gpu-") {
            hint.push_str(", GPU available");
        }
    }
    Some(Recommendation { solver, hint })
}

/// Desktop labels are for people. Arguments and JSON identifiers always use Backend::name().
fn display_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Faer => "Pure Rust",
        Backend::Mkl => "Intel MKL",
        Backend::Amg => "Multigrid",
        Backend::GpuAmg => "GPU-assisted",
        Backend::GpuAmgVram => "Full GPU",
    }
}

/// A plugin that loads can still lack a suitable device. Probe the selected device once,
/// including the ABI and FP64 checks the solver performs before its first system.
#[cfg(feature = "gpu-amg")]
fn gpu_probe() -> Result<(), String> {
    use fast_unsteady_gpu_dw_cuda::{AgmgLibrary, backend::device_capabilities_from_info};
    let options = solver_env::gpu_amg_options(&settings::process_env)
        .map_err(|_| "The GPU settings are invalid")?;
    let plugin = AgmgLibrary::global().map_err(|_| "Could not load the CUDA plugin")?;
    let info = plugin
        .probe(options.device_id)
        .map_err(|_| format!("CUDA device {} failed the plugin probe", options.device_id))?;
    if !device_capabilities_from_info(&info).supports_unsteady_l2_dw() {
        return Err("CUDA device does not meet the solver's FP64 requirements".into());
    }
    Ok(())
}

#[cfg(not(feature = "gpu-amg"))]
fn gpu_probe() -> Result<(), String> {
    Err("This build has no GPU support".into())
}

fn unavailable(
    backend: Backend,
    gpu: &Result<(), String>,
    plan: &PlanSummary<'_>,
) -> Option<String> {
    #[cfg(not(feature = "gpu-amg"))]
    let _ = plan;
    if !backend.available() {
        return Some(format!(
            "{} is unavailable in this build",
            display_name(backend)
        ));
    }
    match backend {
        Backend::Mkl if fast_unsteady_linalg::mkl_version().is_none() => {
            Some("Could not verify the Intel MKL runtime version".into())
        }
        Backend::GpuAmg | Backend::GpuAmgVram => {
            if let Err(reason) = gpu {
                return Some(reason.clone());
            }
            #[cfg(feature = "gpu-amg")]
            if backend.is_resident() {
                use fast_unsteady_gpu_dw_cuda::{vram_dw_available, vram_swe_available};
                if plan.swe() && !vram_swe_available() {
                    return Some(
                        "The CUDA plugin lacks Full GPU support for shallow water equations".into(),
                    );
                }
                if !plan.swe() && !vram_dw_available() {
                    return Some(
                        "The CUDA plugin lacks Full GPU support for diffusion wave".into(),
                    );
                }
            }
            None
        }
        _ => None,
    }
}

/// Keep raw keys and file details out of the sentence shown by a solver picker.
fn plain_reason(key: &str, opt_in: bool) -> &'static str {
    if opt_in {
        return match key {
            route::UNQUALIFIED_GPU_DW_VRAM => {
                "Using Full GPU for diffusion wave requires explicit consent."
            }
            route::UNQUALIFIED_GPU_SWE => {
                "Solving the shallow water equations on a GPU requires explicit consent."
            }
            "bc.2d_normal_depth.swe_elm" => {
                "The shallow water solver needs permission to use the normal depth outlet."
            }
            k if k.starts_with("ruleset.") => {
                "This solver needs permission to use an unqualified rule set."
            }
            _ => "This solver requires permission to run unqualified plan features.",
        };
    }
    match key {
        "route.backend_unavailable" => "This build lacks a solver required by the plan.",
        route::VRAM_RESIDENT_UNAVAILABLE => "The requested settings do not allow a Full GPU run.",
        route::admission::AMG_ROUTE_UNQUALIFIED => {
            "This solver does not support the plan's combination of equations."
        }
        solver_env::SETTING_INVALID => "A solver setting is invalid.",
        "plan.2d_equation_set" => "This solver cannot use the plan's two-dimensional equations.",
        "route.model_rejected" => "The solver could not build a model from the prepared plan.",
        k if k.starts_with("ruleset.") => {
            "The selected rule set does not support this plan and solver."
        }
        k if k.starts_with("geometry.") => {
            "This solver cannot represent part of the plan's geometry."
        }
        k if k.starts_with("bc.") => {
            "This solver cannot apply one of the plan's boundary conditions."
        }
        k if k.starts_with("structure.") => {
            "This solver cannot represent one of the plan's structures."
        }
        k if k.starts_with("correction.") => "This solver cannot apply a requested correction.",
        _ => "This solver cannot run the plan with the current settings.",
    }
}

/// Options known to disqualify a solve before stepping. Only 2D routes record the
/// experimental first-row rule in the solve receipt.
fn unqualified_options(args: &Args, route: Route) -> bool {
    !args.run_with_warning.is_empty()
        || args.corrections != Default::default()
        || args.rain_scale.is_some()
        || args.physics != route::PhysicsMode::HecRas702
        || (matches!(route, Route::TwoD(_)) && args.switches.unverified_first_row)
}

/// The same evidence table and supported features that a solve uses, limited to what is
/// known before stepping. A future retry or a convergence failure cannot be predicted here.
fn qualified(
    b: &Bundle,
    args: &Args,
    caps: &CapabilityReport,
    route: Option<Route>,
    solver: &str,
) -> bool {
    let (Some(route), Some(rules)) = (route, b.summary.ruleset) else {
        return false;
    };
    if b.summary.ruleset_requested || unqualified_options(args, route) {
        return false;
    }
    if matches!(route, Route::TwoD(_))
        && !rules.qualified_2d(
            fast_unsteady_bundle::ruleset::TwoDEquations::from_plan_parameters(
                &b.summary.plan_parameters,
            ),
            fast_unsteady_linalg::mkl_version().map(|(version, _)| version),
        )
    {
        return false;
    }
    let features: Vec<_> = caps.features.iter().map(|f| f.key.as_str()).collect();
    accuracy_tier::tier_for_features(
        route.name(),
        solver,
        &accuracy_tier::platform(),
        &caps.unqualified_features_used,
        &features,
    ) != accuracy_tier::UNQUALIFIED
}

fn with_keys(args: &Args, keys: &[String]) -> Args {
    let mut trial = args.clone();
    for key in keys {
        if key == opt_in_hints::RULESET_FLAG {
            trial.allow_unqualified_ruleset = true;
        } else {
            trial.allow_unqualified.push(key.clone());
        }
    }
    trial
}

/// Hint discovery is optional. Keep the underlying refusal and explain a failed probe.
fn hints_for(b: &Bundle, args: &Args, caps: &mut CapabilityReport) -> Option<opt_in_hints::Hints> {
    capability_hints(b, args, caps).unwrap_or_else(|e| {
        eprintln!("fast-unsteady: hint: opt-in probe failed: {e}");
        None
    })
}

/// A grant can expose the next refusal. For example, admitting the SWE outlet can
/// reveal that the GPU solver needs its own key. Keep the individual hint report
/// unchanged, and verify the complete set through the normal admission path.
fn required_keys(
    b: &Bundle,
    args: &Args,
    first: &opt_in_hints::Hints,
) -> Result<(Vec<String>, Option<Route>), (u8, String)> {
    let mut keys = Vec::new();
    let mut hints = first.clone();
    let mut admitted_route;
    loop {
        // Each search considers only grants absent from the previous trial.
        if hints.keys.is_empty() && !hints.ruleset {
            return Ok((Vec::new(), None));
        }
        keys.extend(hints.keys);
        if hints.ruleset {
            keys.push(opt_in_hints::RULESET_FLAG.into());
        }
        let mut trial = with_keys(args, &keys);
        let Assessment {
            mut caps, route, ..
        } = assess_capabilities(b, &mut trial)?;
        if caps.is_supported() {
            admitted_route = route;
            break;
        }
        if correction_refused(&caps) {
            return Ok((Vec::new(), None));
        }
        let Some(next) = hints_for(b, &trial, &mut caps) else {
            return Ok((Vec::new(), None));
        };
        hints = next;
    }
    // Once the route is admitted, a feature may run with a warning automatically.
    // Drop any redundant grants, checking each removal against the remaining set.
    if keys.len() > 1 {
        for i in (0..keys.len()).rev() {
            let key = keys.remove(i);
            let mut trial = with_keys(args, &keys);
            let result = assess_capabilities(b, &mut trial)?;
            if result.caps.is_supported() {
                admitted_route = result.route;
            } else {
                keys.insert(i, key);
            }
        }
    }
    Ok((keys, admitted_route))
}

/// Solver refusals carry their own diagnostics in the row. An assessment error means
/// the command could not inspect the bundle or its settings, just as for one solver.
fn assess(
    b: &Bundle,
    mut args: Args,
    backend: Backend,
    plan: &PlanSummary<'_>,
    row: &mut Row,
) -> Result<(), (u8, String)> {
    // Start every solver from the caller's grants. admit() may add warning keys for this row.
    if backend.is_resident() {
        if plan.has_1d {
            let key = route::admission::AMG_ROUTE_UNQUALIFIED;
            row.reason_key = Some(key.into());
            row.refusals.push(json!({
                "key": key, "support": "refused", "planned": "P4b",
                "detail": "Full GPU requires a 2D-only plan. It cannot step 1D reaches or exchange flow with them."
            }));
            return Ok(());
        }
        args.vram_flag = Some(backend.name().into());
        args.resolve_vram();
    } else {
        args.backend = Some(backend.name().into());
        args.switches.force_direct |= !backend.is_amg();
    }
    let mut resident_key = None;
    match solver_env::check(
        args.solver_family(),
        args.vram_flag.as_deref(),
        &settings::process_env,
    ) {
        Ok(settings) => settings.install(),
        Err(refusal) => {
            row.reason_key = Some(refusal.key.into());
            row.refusals.push(setting_refusal_entry(&refusal));
            // The individual command stops before admission. Try the missing
            // grant even in a CPU-only build, where the host check already
            // prevents selection. A failed trial can expose a harder refusal.
            if args.vram_flag.is_none() || args.no_opt_in_hints {
                return Ok(());
            }
            let key = if plan.swe() {
                route::UNQUALIFIED_GPU_SWE
            } else {
                route::UNQUALIFIED_GPU_DW_VRAM
            };
            args.allow_unqualified.push(key.into());
            args.resolve_vram();
            match solver_env::check(args.solver_family(), None, &settings::process_env) {
                Ok(settings) => settings.install(),
                Err(e) => {
                    eprintln!("fast-unsteady: hint: opt-in probe failed: {}", e.detail);
                    return Ok(());
                }
            }
            resident_key = Some(key);
        }
    }
    let Assessment {
        mut caps, route, ..
    } = assess_capabilities(b, &mut args)?;
    let hints = if !args.no_opt_in_hints && !caps.is_supported() && !correction_refused(&caps) {
        hints_for(b, &args, &mut caps)
    } else {
        None
    };
    let (mut keys, opt_in_route) = hints
        .as_ref()
        .map(|h| required_keys(b, &args, h))
        .transpose()?
        .unwrap_or_default();
    let admitted_route = if caps.is_supported() {
        route
    } else {
        opt_in_route
    };
    if let Some(key) = resident_key
        && (caps.is_supported() || !keys.is_empty())
    {
        keys.insert(0, key.into());
    } else {
        // A grant cannot fix a rejected model. Report the underlying refusal
        // even when a resident request initially stopped at the consent check.
        row.exit_code = if backend.is_resident() && !backend.available() {
            3
        } else {
            capability_exit_code(&caps)
        };
        if caps.is_supported() {
            row.status = Status::Supported;
            row.qualified = qualified(b, &args, &caps, route, row.solver);
        } else {
            // A failed 2D route also leaves generic geometry markers refused. Prefer the
            // specific feature that prevented the route from admitting them.
            row.reason_key = caps
                .refusals()
                .find(|f| !dispatch::provisional_2d_key(&f.key))
                .or_else(|| caps.refusals().next())
                .map(|f| f.key.clone());
        }
        let mut report = json!({"features": caps.refusals().collect::<Vec<_>>()});
        if let Some(hints) = hints {
            opt_in_hints::annotate(&mut report, &hints);
            row.opt_in = Some(report["opt_in"].take());
        }
        row.refusals = std::mem::take(report["features"].as_array_mut().unwrap());
        row.unqualified_keys = caps.unqualified_features_used;
        row.warnings = crate::warning_records(&args);
        row.omitted_outputs = Some(caps.omitted_outputs);
    }
    if !keys.is_empty() {
        row.status = Status::SupportedWithOptIn;
        row.reason_key = if keys[0] == opt_in_hints::RULESET_FLAG {
            row.refusals
                .iter()
                .filter_map(|r| r["key"].as_str())
                .find(|key| key.starts_with("ruleset."))
                .map(str::to_owned)
                .or_else(|| Some(keys[0].clone()))
        } else {
            Some(keys[0].clone())
        };
        row.opt_in_keys = keys;
    }
    if row.status != Status::Refused
        && let Some(r) = admitted_route
    {
        let (threading, max_threads) = route_threading(r, Some(backend), plan.cell_count_2d);
        row.route = Some(r.name());
        row.threading = Some(threading);
        row.max_threads = max_threads;
    }
    Ok(())
}

pub(crate) fn report(b: &Bundle, args: &Args) -> Result<(Value, u8), (u8, String)> {
    let gpu = gpu_probe();
    let plan = PlanSummary::read(b, gpu.is_ok()).map_err(|e| (1, e))?;
    let mut rows = Vec::with_capacity(describe::SOLVERS.len());
    for backend in describe::SOLVERS {
        let mut row = Row::new(backend, unavailable(backend, &gpu, &plan));
        assess(b, args.clone(), backend, &plan, &mut row)?;
        if let Some(key) = &row.reason_key {
            row.plain_reason = Some(if backend.is_resident() && plan.has_1d {
                "Full GPU requires a 2D-only plan."
            } else {
                plain_reason(key, row.status == Status::SupportedWithOptIn)
            });
        }
        rows.push(row);
    }
    b.h5.verify_source().map_err(|e| (1, e))?;
    let recommended = recommend(&plan, &rows);
    let code = if recommended.is_some() { 0 } else { 3 };
    let ruleset = b.summary.ruleset.map(|rules| match rules {
        RuleSet::Hecras70 => "7.0",
        RuleSet::Hecras66 => "6.6",
    });
    let version = &b.summary.file_version;
    Ok((
        json!({
            "schema": "fast-unsteady-solver-matrix/v1",
            "ruleset": ruleset,
            "prepared_by": (!version.trim().is_empty()).then_some(version),
            "plan_summary": plan,
            "solvers": rows,
            "recommended": recommended,
        }),
        code,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(has_1d: bool, equation_set: Option<&'static str>, cells: u64) -> PlanSummary<'static> {
        PlanSummary {
            has_1d,
            has_2d: equation_set.is_some(),
            cell_count_2d: Some(cells),
            equation_set,
            route_kind: if equation_set.is_none() {
                "1d"
            } else if has_1d {
                "coupled"
            } else {
                "2d-only"
            },
            host_gpu_available: true,
        }
    }

    fn supported() -> [Row; 5] {
        describe::SOLVERS.map(|backend| {
            let mut row = Row::new(backend, None);
            row.status = Status::Supported;
            row
        })
    }

    fn check(plan: &PlanSummary<'_>, rows: &[Row], expected: &str) -> String {
        let pick = recommend(plan, rows).unwrap();
        assert_eq!(pick.solver, expected);
        assert!(pick.hint.split_whitespace().count() <= 10, "{}", pick.hint);
        pick.hint
    }

    #[test]
    fn experimental_first_row_disqualifies_only_routes_that_use_it() {
        let default = crate::parse(&[]).unwrap();
        let experimental = crate::parse(&[route::UNVERIFIED_FIRST_ROW_FLAG.into()]).unwrap();
        for engine in [
            route::Engine::DiffusionWave,
            route::Engine::CoupledDiffusionWave,
            route::Engine::SweElm,
        ] {
            assert!(!unqualified_options(&default, Route::TwoD(engine)));
            assert!(unqualified_options(&experimental, Route::TwoD(engine)));
        }
        assert!(!unqualified_options(&experimental, Route::Fd1d));
        assert!(!unqualified_options(
            &experimental,
            Route::Fv1d { crossings: false }
        ));
    }

    #[test]
    fn display_names_leave_solver_ids_and_measured_hints_unchanged() {
        let labels = [
            "Intel MKL",
            "Pure Rust",
            "Multigrid",
            "GPU-assisted",
            "Full GPU",
        ];
        assert_eq!(describe::SOLVERS.map(display_name), labels);
        for row in supported() {
            for plan in [
                plan(true, None, 0),
                plan(true, Some("Diffusion Wave"), u64::MAX),
                plan(false, Some("Diffusion Wave"), GPU_DW_CELLS),
                plan(false, Some("SWE-ELM"), 20),
                plan(false, Some("SWE-LIA"), 8_000),
            ] {
                let hint = check(&plan, std::slice::from_ref(&row), row.solver);
                assert!(!labels.iter().any(|label| hint.contains(label)));
            }
        }
    }

    #[test]
    fn route_equations_and_physical_cell_thresholds() {
        let rows = supported();
        let dw = Some("Diffusion Wave");
        assert_eq!(check(&plan(true, None, 0), &rows, "mkl"), "1D only");
        assert_eq!(
            check(&plan(true, dw, 500_000), &rows, "mkl"),
            "Coupled 1D and 2D, Diffusion Wave, 500000 cells"
        );
        check(&plan(false, dw, 20), &rows, "faer");
        check(&plan(false, dw, GPU_DW_CELLS - 1), &rows, "faer");
        assert_eq!(
            check(&plan(false, dw, GPU_DW_CELLS), &rows, "gpu-amg-vram"),
            "2D only, Diffusion Wave, 292000 cells, GPU available"
        );
        for eq in ["SWE-ELM", "SWE-LIA"] {
            check(&plan(false, Some(eq), 7_999), &rows, "faer");
            check(&plan(false, Some(eq), 8_000), &rows, "mkl");
            check(&plan(false, Some(eq), 500_000), &rows, "mkl");
        }
        let mut unknown = plan(false, Some("mixed"), 0);
        unknown.cell_count_2d = None;
        assert_eq!(check(&unknown, &rows, "mkl"), "2D only");
    }

    #[test]
    fn host_fallbacks_and_supported_before_opt_in() {
        let mut rows = supported();
        let mut large = plan(false, Some("Diffusion Wave"), 500_000);
        rows[4].status = Status::SupportedWithOptIn;
        check(&large, &rows, "gpu-amg");
        rows[3].available_on_host = false;
        check(&large, &rows, "faer");
        rows[4].available_on_host = false;
        large.host_gpu_available = false;
        check(&large, &rows, "faer");
        rows[0].available_on_host = false;
        check(&plan(true, None, 0), &rows, "faer");
        check(&plan(true, Some("SWE-ELM"), 8000), &rows, "faer");
        rows[1].status = Status::SupportedWithOptIn;
        check(&large, &rows, "amg");
        rows[2].status = Status::Refused;
        check(&large, &rows, "faer");
        rows[1].available_on_host = false;
        assert!(recommend(&large, &rows).is_none());
        for row in &mut rows {
            row.available_on_host = true;
            row.status = Status::Refused;
        }
        assert!(recommend(&large, &rows).is_none());
        rows[3].status = Status::SupportedWithOptIn;
        let coupled = plan(true, Some("Diffusion Wave"), u64::MAX);
        check(&coupled, &rows, "gpu-amg");
    }

    #[test]
    fn route_threading_matches_every_route_and_solver() {
        use fast_unsteady_2d::route::{DW_SMALL_MESH_THREADS, DW_THREADS_MIN_CELLS, Engine};

        let host_solvers = [
            Some(Backend::Mkl),
            Some(Backend::Faer),
            Some(Backend::Amg),
            Some(Backend::GpuAmg),
            None,
        ];
        // Single-threaded routes: 1D FD, 1D FV, and all three coupled diffusion-wave routes.
        for route in [
            Route::Fd1d,
            Route::Fv1d { crossings: false },
            Route::Fv1d { crossings: true },
            Route::TwoD(Engine::CoupledDiffusionWave),
            Route::TwoD(Engine::CoupledFv1dDiffusionWave),
            Route::TwoD(Engine::DirectCoupledDiffusionWave),
        ] {
            for backend in host_solvers {
                assert_eq!(
                    route_threading(route, backend, Some(50_000)),
                    (Threading::Single, Some(1)),
                    "{route:?} {backend:?}"
                );
            }
        }
        // Standalone 2D diffusion wave caps small meshes at DW_SMALL_MESH_THREADS (4) and is
        // unbounded from DW_THREADS_MIN_CELLS (10,000) cells.
        for backend in host_solvers {
            assert_eq!(
                route_threading(
                    Route::TwoD(Engine::DiffusionWave),
                    backend,
                    Some(DW_THREADS_MIN_CELLS - 1)
                ),
                (Threading::Multi, Some(DW_SMALL_MESH_THREADS)),
                "{backend:?}"
            );
            assert_eq!(
                route_threading(
                    Route::TwoD(Engine::DiffusionWave),
                    backend,
                    Some(DW_THREADS_MIN_CELLS)
                ),
                (Threading::Multi, None),
                "{backend:?}"
            );
            assert_eq!(
                route_threading(Route::TwoD(Engine::DiffusionWave), backend, None),
                (Threading::Multi, None),
                "{backend:?}"
            );
        }
        // Standalone SWE-ELM / SWE-LIA and coupled SWE-ELM honor `--threads N` without a mesh cap.
        for route in [
            Route::TwoD(Engine::SweElm),
            Route::TwoD(Engine::SweLia),
            Route::TwoD(Engine::CoupledSweElm),
        ] {
            for backend in host_solvers {
                assert_eq!(
                    route_threading(route, backend, Some(20)),
                    (Threading::Multi, None),
                    "{route:?} {backend:?}"
                );
            }
        }
        // Resident GPU always reports device execution regardless of mesh size.
        for route in [
            Route::TwoD(Engine::DiffusionWave),
            Route::TwoD(Engine::SweElm),
            Route::TwoD(Engine::SweLia),
        ] {
            assert_eq!(
                route_threading(route, Some(Backend::GpuAmgVram), Some(4026)),
                (Threading::Device, None),
                "{route:?}"
            );
        }
    }
}
