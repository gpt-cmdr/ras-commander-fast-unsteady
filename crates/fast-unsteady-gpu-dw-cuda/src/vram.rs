//! The VRAM-resident diffusion-wave path is not part of this build, and not part of the plugin.
//!
//! The port leaves the engine out of the plugin sources: `cuda/dw_vram_engine.cu`, its C ABI
//! (`fu_gpu_dw_*` in `cuda/agmg_plugin.h`) and the internal bridge between it and the AGMG solver are
//! not in `cuda/`, so a plugin built from `cuda/` exports the six `fu_gpu_agmg_*` entry points
//! only. This crate binds those six ([`crate::loader`]) and nothing else.
//!
//! An earlier build chose that path from `FAST_UNSTEADY_GPU_DW_VRAM` (on unless the variable was
//! `0`, `false` or `off`). A caller who still asks for it that way gets a refusal, not a run on
//! another path: `GpuAmgSpdSolver::analyze` returns an error, and the CLI can ask
//! [`vram_resident_request`] before it reads a model.

/// The switch an earlier build used to choose the VRAM-resident path.
pub const VRAM_RESIDENT_ENV: &str = "FAST_UNSTEADY_GPU_DW_VRAM";

/// The refusal text when `get` reports a request for the VRAM-resident path, else `None`.
///
/// A request is the variable being set to anything but `0`, `false` or `off` (trimmed, case
/// ignored); an empty value counts as a request, as it did before. Unset is not a request.
pub fn vram_resident_request_in(get: impl Fn(&str) -> Option<String>) -> Option<String> {
    let value = get(VRAM_RESIDENT_ENV)?;
    let s = value.trim();
    let off = s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off");
    (!off).then(|| {
        format!(
            "{VRAM_RESIDENT_ENV}={value}: the VRAM-resident diffusion-wave path is not part of this \
             release, so it was not run and no other path was substituted; unset {VRAM_RESIDENT_ENV} \
             or set it to 0 (--solver gpu-amg then runs the hybrid solver)"
        )
    })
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
            assert!(message.contains("not part of this release"), "{message}");
            assert!(
                message.contains("no other path was substituted"),
                "{message}"
            );
        }
    }
}
