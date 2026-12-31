//! `describe`: what this build of the CLI can do, as JSON, for programs that drive it.
//!
//! The solvers, opt-in keys and version are read from the code that uses them, so the report
//! cannot name a solver this build lacks or miss a key it accepts. It opens no plan.

use crate::dispatch::{self, Route};
use fast_unsteady_2d::route::{Backend, Engine, UNQUALIFIED_GPU_DW_VRAM, UNQUALIFIED_GPU_SWE};
use fast_unsteady_bundle::omitted_outputs::WARNING_EXIT_CODE;
use serde_json::{Value, json};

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
        "opt_in_keys": dispatch::UNQUALIFIED_FEATURE_KEYS,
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
}
