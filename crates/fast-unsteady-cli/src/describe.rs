//! `describe`: what this build of the CLI can do, as JSON, for programs that drive it.
//!
//! The solvers, opt-in keys and version are read from the code that uses them, so the report
//! cannot name a solver this build lacks or miss a key it accepts. It opens no plan.

use crate::all_solvers;
use crate::dispatch::{self, Route};
use fast_unsteady_2d::route::{
    Backend, DW_SMALL_MESH_THREADS, DW_THREADS_MIN_CELLS, Engine, UNQUALIFIED_GPU_DW_VRAM,
    UNQUALIFIED_GPU_SWE,
};
use fast_unsteady_bundle::omitted_outputs::WARNING_EXIT_CODE;
use serde_json::{Map, Value, json};

pub const SCHEMA: &str = "fast-unsteady-describe/v1";

/// Every command, with what it does.
pub const COMMANDS: &[(&str, &str)] = &[
    ("inspect", "Validate a plan HDF and its sidecars"),
    (
        "capabilities",
        "Classify every plan feature as supported or refused",
    ),
    (
        "early-check",
        "Name what no solver runs of a 2D plan that HEC-RAS has not prepared yet",
    ),
    ("solve", "Run a plan and write a results HDF"),
    ("solve-ensemble", "Run several storms or plans on one mesh"),
    ("solve-dag", "Run linked 2D plans"),
    (
        "advise",
        "Predict the machine, solver and packing for a plan",
    ),
    ("time", "Time repeated runs of a 1D plan"),
    (
        "strip-results",
        "Copy a plan HDF without the groups a run wrote",
    ),
    ("describe", "Print this report"),
];

pub(crate) const SOLVERS: [Backend; 5] = [
    Backend::Mkl,
    Backend::Faer,
    Backend::Amg,
    Backend::GpuAmg,
    Backend::GpuAmgVram,
];

/// Every route that emits `fast-unsteady-progress/v1` progress lines on stderr when `--progress`
/// is passed (and `[progress]` heartbeats under `FAST_UNSTEADY_PROGRESS=1`).
const PROGRESS_ROUTES: [Route; 10] = [
    Route::Fd1d,
    Route::Fv1d { crossings: false },
    Route::Fv1d { crossings: true },
    Route::TwoD(Engine::DiffusionWave),
    Route::TwoD(Engine::SweElm),
    Route::TwoD(Engine::SweLia),
    Route::TwoD(Engine::CoupledDiffusionWave),
    Route::TwoD(Engine::CoupledSweElm),
    Route::TwoD(Engine::CoupledFv1dDiffusionWave),
    Route::TwoD(Engine::DirectCoupledDiffusionWave),
];

/// Whether the CUDA plugin loads here. It is a separate file, so a build with the GPU solvers
/// may still lack it.
#[cfg(feature = "gpu-amg")]
fn gpu_plugin() -> Value {
    match fast_unsteady_gpu_dw_cuda::loader::AgmgLibrary::global() {
        Ok(_) => json!({"loads": true}),
        Err(e) => json!({"loads": false, "detail": e.to_string()}),
    }
}

#[cfg(not(feature = "gpu-amg"))]
fn gpu_plugin() -> Value {
    json!({"loads": false, "detail": "this build has no gpu-amg feature"})
}

fn solver(backend: Backend) -> Value {
    let opt_in: &[&str] = match backend {
        Backend::GpuAmgVram => &[UNQUALIFIED_GPU_DW_VRAM, UNQUALIFIED_GPU_SWE],
        _ => &[],
    };
    json!({
        "name": backend.name(),
        "in_build": backend.available(),
        "default": Backend::default_available() == Some(backend),
        // The standalone 2D diffusion wave has a default of its own.
        "default_2d_diffusion_wave":
            Backend::default_for(Engine::DiffusionWave) == Some(backend),
        "experimental": backend.is_amg(),
        "two_d_only": backend.is_amg(),
        "needs_gpu_plugin": matches!(backend, Backend::GpuAmg | Backend::GpuAmgVram),
        // One of these must be given with it, by equation set.
        "opt_in_keys": opt_in,
    })
}

fn route_threading_map() -> Value {
    let mut map = Map::new();
    for route in PROGRESS_ROUTES {
        let (threading, max_threads) = all_solvers::route_threading(route, None, None);
        let mut entry = json!({
            "threading": threading,
            "max_threads": max_threads,
        });
        if route == Route::TwoD(Engine::DiffusionWave) {
            entry["small_mesh_max_threads"] = json!(DW_SMALL_MESH_THREADS);
            entry["small_mesh_cell_limit"] = json!(DW_THREADS_MIN_CELLS);
        }
        map.insert(route.name().to_owned(), entry);
    }
    Value::Object(map)
}

fn hybrid_gpu_min_n_default() -> usize {
    #[cfg(feature = "gpu-amg")]
    {
        fast_unsteady_gpu_dw_cuda::solver::DEFAULT_MIN_N
    }
    #[cfg(not(feature = "gpu-amg"))]
    {
        4096
    }
}

pub fn report() -> Value {
    json!({
        "schema": SCHEMA,
        "version": env!("CARGO_PKG_VERSION"),
        "commands": COMMANDS
            .iter()
            .map(|(name, summary)| json!({"name": name, "summary": summary}))
            .collect::<Vec<_>>(),
        "solvers": SOLVERS.map(solver),
        // What `--ruleset` takes, and the release each one stands for.
        "rulesets": [
            {"name": "7.0", "release": "HEC-RAS 7.0.2"},
            {"name": "6.6", "release": "HEC-RAS 6.6"},
        ],
        "gpu_plugin": gpu_plugin(),
        "hybrid_gpu_min_n_default": hybrid_gpu_min_n_default(),
        "opt_in_keys": dispatch::UNQUALIFIED_FEATURE_KEYS,
        "dw_local_substep": {
            "key": fast_unsteady_2d::dw_substep::KEY,
            "default": false,
            "description": fast_unsteady_2d::dw_substep::DIFFERENCE,
            "clocks": ["fixed", "courant"],
            "scope": "One CPU direct DW area, theta 1. Supports SCS curve numbers, calibration regions and volume-limited external withdrawals.",
            "settings": [
                fast_unsteady_2d::dw_substep::TOL_ENV,
                fast_unsteady_2d::dw_substep::COUNT_ENV,
                fast_unsteady_2d::dw_substep::RINGS_ENV,
                fast_unsteady_2d::dw_substep::FRACTION_ENV,
                fast_unsteady_2d::dw_substep::ESTIMATOR_ENV,
                fast_unsteady_2d::dw_substep::FULL_CLOSURE_ENV,
                fast_unsteady_2d::dw_substep::CONVERGENCE_ENV,
                fast_unsteady_2d::dw_substep::CUT_GUARD_ENV,
                fast_unsteady_2d::dw_substep::CUT_ACTION_ENV,
            ],
            "cut_guard": { "default": "full", "values": ["full", "wet_dry", "off"] },
            "cut_action": { "default": "drop", "values": ["drop", "keep"] }
        },
        // Without it, a plan takes the keys it needs whose feature no comparison contradicts.
        "qualified_only_flag": crate::run_with_warning::QUALIFIED_ONLY_FLAG,
        "exit_codes": {
            "0": "success",
            "1": "I/O or runtime error",
            "2": "invalid input",
            "3": "refused; nothing was written",
            (WARNING_EXIT_CODE.to_string()):
                "completed; outputs the plan asks for were omitted",
        },
        "route_threading": route_threading_map(),
        "progress_schema": fast_unsteady_2d::bench_window::PROGRESS_SCHEMA,
        "progress_routes": PROGRESS_ROUTES.map(Route::name),
        "progress_phases": fast_unsteady_2d::bench_window::PROGRESS_PHASES,
        "progress_heartbeat": true,
        "benchmark_primitives": {
            "progress_schema": fast_unsteady_2d::bench_window::PROGRESS_SCHEMA,
            "progress_all_routes": true,
            "progress_phases": fast_unsteady_2d::bench_window::PROGRESS_PHASES,
            "progress_heartbeat": true,
            "stop_after_hours_flag": fast_unsteady_2d::bench_window::STOP_AFTER_HOURS_FLAG,
            "stop_after_hours_all_routes": true,
            "solve_timings": true,
            "solve_memory": true,
            "solve_execution_backend": true,
            "solve_device_note": true,
            "solve_gpu_delegation": true,
            "solver_matrix_threading": true,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_solver_is_listed_once_and_one_built_solver_is_the_default() {
        let report = report();
        let solvers = report["solvers"].as_array().unwrap();
        for s in solvers {
            let name = s["name"].as_str().unwrap();
            let backend = Backend::parse(name).unwrap();
            assert_eq!(s["in_build"], backend.available(), "{name}");
        }
        for name in ["default", "default_2d_diffusion_wave"] {
            let defaults = solvers.iter().filter(|s| s[name] == true).count();
            assert_eq!(
                defaults,
                usize::from(Backend::default_available().is_some()),
                "{name}"
            );
        }
        for key in solvers
            .iter()
            .flat_map(|s| s["opt_in_keys"].as_array().unwrap())
        {
            let key = key.as_str().unwrap();
            assert!(dispatch::UNQUALIFIED_FEATURE_KEYS.contains(&key), "{key}");
        }
    }

    #[test]
    fn route_threading_covers_every_progress_route() {
        let report = report();
        let map = report["route_threading"].as_object().unwrap();
        assert_eq!(map.len(), PROGRESS_ROUTES.len());
        for route in PROGRESS_ROUTES {
            let name = route.name();
            let entry = map
                .get(name)
                .unwrap_or_else(|| panic!("missing route_threading entry for {name}"));
            let (expected_threading, expected_max) =
                all_solvers::route_threading(route, None, None);
            assert_eq!(
                entry["threading"],
                json!(expected_threading),
                "{}",
                route.name()
            );
            assert_eq!(
                entry["max_threads"],
                json!(expected_max),
                "{}",
                route.name()
            );
        }
        assert_eq!(
            map["2d_diffusion_wave"]["small_mesh_max_threads"],
            DW_SMALL_MESH_THREADS
        );
        assert_eq!(
            map["2d_diffusion_wave"]["small_mesh_cell_limit"],
            DW_THREADS_MIN_CELLS
        );
        assert_eq!(report["hybrid_gpu_min_n_default"], 4096);
    }
}
