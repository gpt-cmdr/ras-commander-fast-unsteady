//! Common geometry for the 2D finite-volume engines.

pub mod adaptive;
pub mod additional_outputs;
pub mod assumed_rules;
pub mod bench_window;
pub mod boundary;
mod breach;
pub mod bridge;
mod cell_beds;
mod cell_trace;
pub mod cell_velocity;
mod checkpoint;
pub mod corrections;
mod coupling;
mod drying;
pub mod dw;
mod dw_active;
mod dw_gradient;
mod dw_partial;
pub mod evapotranspiration;
pub mod features;
pub mod forcing;
mod gate_coupling;
pub mod geometry;
pub mod htab;
pub mod hydro;
pub mod infiltration;
pub mod mesh;
pub mod mesh_cache;
pub mod mesh_connection;
pub mod model;
pub use model::dw_substep;
mod native_pow;
pub mod par;
pub mod phases;
mod pieces;
pub use pieces::{FOLLOW_RAS_EXACTLY_ENV, RedoneSteps};
mod plan_gravity;
pub mod precipitation;
pub mod prof;
mod reference_output;
pub mod restart_output;
pub mod route;
#[cfg(feature = "gpu-amg")]
mod row_writer;
mod rule_switches;
pub mod same_mesh;
mod same_mesh_breach;
mod same_mesh_culvert;
pub mod same_mesh_layout;
mod same_mesh_link;
mod same_mesh_outlet;
mod same_mesh_weir;
mod start_row;
pub mod step_stats;
pub mod storm;
mod structure_velocity;
pub mod swe_elm;
pub mod tuning;
pub mod volume_balance;
mod weir_connectivity;
pub mod wind;
pub mod xs_slices;

/// The storage-connection gate switch outside free sluice flow, for callers that report it.
pub use coupling::{
    POOL_GATE_SUBMERGED_ENV, POOL_GATE_SUBMERGED_FEATURE, pool_gate_submerged_from_env,
};
/// The default-on rule switch for imposed-stage ghosts, for callers that report it before a
/// solve.
pub use dw_partial::{IMPOSED_GHOSTS_DO_NOT_SEED_ENV, imposed_ghosts_do_not_seed_from_env};
pub use rule_switches::RuleSwitches;

/// Rule switches of the diffusion-wave step (default on) and of the direct reach-end exchange
/// (default off), for callers that report them before a solve.
pub use dw::{
    DISCHARGE_AFTER_FLOOR_ENV, DRY_STEP_SKIP_ENV, discharge_after_floor_from_env,
    dry_step_skip_from_env,
};
pub use model::{DIRECT_NATIVE_HANDOVER_ENV, DIRECT_XS_SPLIT_ENV, direct_native_handover_from_env};

/// The solver and diagnostic switches of this crate that are read by the grammar of
/// `fast_unsteady_linalg::settings`, for the command line's check before a run.
pub const SOLVER_SWITCHES: &[&str] = &[
    "FAST_UNSTEADY_DW_ASPIN",
    "FAST_UNSTEADY_DW_DIAG",
    "FAST_UNSTEADY_GPU_AMG_SELECTIVE_REFRESH",
    "FAST_UNSTEADY_GPU_SWE_FP32_IR",
    "FAST_UNSTEADY_GPU_HILBERT",
    "FAST_UNSTEADY_GPU_HOST_RAIN",
    "FAST_UNSTEADY_GPU_SWE_LINE_WATCH",
    "FAST_UNSTEADY_GPU_VRAM_ENVELOPE_CHECK",
    "FAST_UNSTEADY_GPU_VRAM_RAIN",
];

/// A rule switch read from `name`: unset, empty or `0` is off and `1` is on.
pub(crate) fn env_switch(name: &str) -> Result<bool, String> {
    switch_value(name, std::env::var_os(name).as_deref())
}

/// A default-on rule switch read from `name`: unset, empty or `1` is on and `0` is off; any
/// other value is an error.
pub fn env_switch_default_on(name: &str) -> Result<bool, String> {
    default_on_value(name, std::env::var_os(name).as_deref())
}

/// [`env_switch_default_on`] on an already read value.
fn default_on_value(name: &str, value: Option<&std::ffi::OsStr>) -> Result<bool, String> {
    match value.map(std::ffi::OsStr::to_str) {
        None | Some(Some("" | "1")) => Ok(true),
        Some(Some("0")) => Ok(false),
        Some(_) => Err(format!(
            "{name} must be 0 or 1, not {:?}",
            value.unwrap_or_default()
        )),
    }
}

/// [`env_switch`] on an already read value; any other value is an error.
fn switch_value(name: &str, value: Option<&std::ffi::OsStr>) -> Result<bool, String> {
    match value.map(std::ffi::OsStr::to_str) {
        None | Some(Some("" | "0")) => Ok(false),
        Some(Some("1")) => Ok(true),
        Some(_) => Err(format!(
            "{name} must be 0 or 1, not {:?}",
            value.unwrap_or_default()
        )),
    }
}

/// The `pow` and `powf` the 2D engines use. `IntelDll(path)` when `FAST_UNSTEADY_INTEL_LIBM`
/// names a library that exports both (Windows only), otherwise `Rust`. Loads the library on
/// first use; the engines then call the same functions for the rest of the process.
pub fn libm_source() -> fast_unsteady_fd1d::libm::PowfSource {
    native_pow::source()
}

/// The `FAST_UNSTEADY_REQUIRE_INTEL_LIBM=1` check for harnesses that drive the 2D engines
/// without the CLI (the CLI flag is `--require-intel-libm`): an error when the switch is set
/// and the 2D engines would use Rust `pow`/`powf`.
pub fn require_intel_libm_from_env() -> Result<(), String> {
    use fast_unsteady_fd1d::libm;
    if libm::intel_required_by_env()? && libm_source() == libm::PowfSource::Rust {
        return Err(format!(
            "{}=1 but the 2D engines would use Rust pow/powf; set FAST_UNSTEADY_INTEL_LIBM to \
             HEC-RAS 7.0.2's x64\\libmmd.dll (Windows only)",
            libm::REQUIRE_INTEL_LIBM_ENV
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{default_on_value, switch_value};
    use std::ffi::OsStr;

    #[test]
    fn a_rule_switch_accepts_only_zero_and_one() {
        for off in [None, Some(""), Some("0")] {
            assert_eq!(switch_value("NAME", off.map(OsStr::new)), Ok(false));
        }
        assert_eq!(switch_value("NAME", Some(OsStr::new("1"))), Ok(true));
        let error = switch_value("NAME", Some(OsStr::new("yes"))).unwrap_err();
        assert!(error.contains("NAME must be 0 or 1"), "{error}");
    }

    #[test]
    fn a_default_on_switch_is_off_only_at_zero() {
        for on in [None, Some(""), Some("1")] {
            assert_eq!(default_on_value("NAME", on.map(OsStr::new)), Ok(true));
        }
        assert_eq!(default_on_value("NAME", Some(OsStr::new("0"))), Ok(false));
        let error = default_on_value("NAME", Some(OsStr::new("yes"))).unwrap_err();
        assert!(error.contains("NAME must be 0 or 1"), "{error}");
    }
}
