//! How the hybrid solver treats a request for the VRAM-resident diffusion-wave path.
//!
//! The resident engine (`cuda/dw_vram_engine.cu`, the `fu_gpu_dw_*` entry points) is an
//! experimental, unqualified path of its own ([`crate::dw_vram`]); the hybrid
//! `GpuAmgSpdSolver` never runs it. An earlier build chose that path from
//! `FAST_UNSTEADY_GPU_DW_VRAM` (on unless the variable was `0`, `false` or `off`), so a
//! caller who asks the hybrid solver that way still gets a refusal, not a run on another
//! path: `GpuAmgSpdSolver::analyze` returns an error, and the CLI can ask
//! [`vram_resident_request`] before it reads a model. The resident path itself is selected
//! explicitly (`--solver gpu-amg-vram` with its opt-in), never by this variable.

/// The switch an earlier build used to choose the VRAM-resident path.
pub const VRAM_RESIDENT_ENV: &str = "FAST_UNSTEADY_GPU_DW_VRAM";

/// The refusal text when `get` reports a request for the VRAM-resident path, else `None`.
///
/// A request is the variable being set to anything but `0`, `false` or `off` (trimmed, case
/// ignored); an empty value counts as a request, as it did before. Unset is not a request.
pub fn vram_resident_request_in(get: impl Fn(&str) -> Option<String>) -> Option<String> {
    let value = get(VRAM_RESIDENT_ENV)?;
    (!off_value(Some(&value))).then(|| {
        format!(
            "{VRAM_RESIDENT_ENV}={value}: this variable does not select the VRAM-resident \
             diffusion-wave path, so it was not run and no other path was substituted; unset \
             {VRAM_RESIDENT_ENV} or set it to 0 (--solver gpu-amg then runs the hybrid solver), \
             or select the resident path explicitly with --solver gpu-amg-vram and its opt-in"
        )
    })
}

/// Whether a [`VRAM_RESIDENT_ENV`] value is a switch that is off. Everything else that is set, an
/// empty value included, is a request for the path.
pub(crate) fn off_value(value: Option<&str>) -> bool {
    value.and_then(fast_unsteady_linalg::settings::flag) == Some(false)
}

/// [`vram_resident_request_in`] on the process environment.
pub fn vram_resident_request() -> Option<String> {
    vram_resident_request_in(|name| {
        std::env::var_os(name).map(|v| v.to_string_lossy().into_owned())
    })
}

#[cfg(test)]
mod tests {
    use super::{VRAM_RESIDENT_ENV, vram_resident_request_in};

    fn with(value: Option<&str>) -> Option<String> {
        vram_resident_request_in(|name| {
            assert_eq!(name, VRAM_RESIDENT_ENV);
            value.map(str::to_owned)
        })
    }

    #[test]
    fn unset_and_the_off_values_are_not_a_request() {
        for value in [
            None,
            Some("0"),
            Some("false"),
            Some("FALSE"),
            Some("off"),
            Some(" 0 "),
        ] {
            assert_eq!(with(value), None, "{value:?}");
        }
    }

    #[test]
    fn every_other_value_is_a_request_that_is_refused_with_a_clear_message() {
        for value in ["1", "true", "force", "yes", "", "anything"] {
            let message = with(Some(value)).unwrap_or_else(|| panic!("{value:?} must be refused"));
            assert!(
                message.starts_with(&format!("{VRAM_RESIDENT_ENV}={value}:")),
                "{message}"
            );
            assert!(message.contains("does not select"), "{message}");
            assert!(
                message.contains("no other path was substituted"),
                "{message}"
            );
        }
    }
}
