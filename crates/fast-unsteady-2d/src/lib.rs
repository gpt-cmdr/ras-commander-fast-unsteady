//! Common geometry for the 2D finite-volume engines.

pub mod adaptive;
pub mod boundary;
pub mod corrections;
mod coupling;
pub mod dw;
mod dw_active;
mod dw_gradient;
mod dw_partial;
pub mod forcing;
pub mod geometry;
pub mod htab;
pub mod infiltration;
pub mod mesh;
pub mod mesh_connection;
pub mod model;
mod native_pow;
pub mod par;
pub mod precipitation;
pub mod prof;
pub mod route;
pub mod same_mesh;
pub mod same_mesh_layout;
mod structure_velocity;
pub mod swe_elm;
pub mod tuning;
mod weir_connectivity;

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
