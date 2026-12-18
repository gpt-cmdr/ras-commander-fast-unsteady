//! Optional Intel libm used by the Windows native comparison.
//!
//! When `FAST_UNSTEADY_INTEL_LIBM` names a DLL that exports both `pow` and `powf`, the 2D
//! engines call those exports. Otherwise both fall back to Rust (`f64::powf`, `f32::powf`).
//! The selection is made once per process and is reported by [`source`].

use fast_unsteady_fd1d::libm::PowfSource;
use std::ffi::{CStr, c_void};

type Pow = unsafe extern "C" fn(f64, f64) -> f64;
type Pow32 = unsafe extern "C" fn(f32, f32) -> f32;

struct Intel {
    pow: Pow,
    powf: Pow32,
    path: String,
}

/// Loads both exports from `path`; `None` unless both resolve.
fn load(path: Option<String>) -> Option<Intel> {
    let path = path?;
    let pow = address(&path, c"pow")?;
    let powf = address(&path, c"powf")?;
    // SAFETY: the documented C `pow` and `powf` exports take and return doubles and floats.
    unsafe {
        Some(Intel {
            pow: std::mem::transmute::<*mut c_void, Pow>(pow),
            powf: std::mem::transmute::<*mut c_void, Pow32>(powf),
            path,
        })
    }
}

#[inline]
fn intel() -> Option<&'static Intel> {
    static INTEL: std::sync::OnceLock<Option<Intel>> = std::sync::OnceLock::new();
    INTEL
        .get_or_init(|| load(std::env::var("FAST_UNSTEADY_INTEL_LIBM").ok()))
        .as_ref()
}

/// The power functions the 2D engines use (loads the DLL on first use).
pub(crate) fn source() -> PowfSource {
    match intel() {
        Some(intel) => PowfSource::IntelDll(intel.path.clone()),
        None => PowfSource::Rust,
    }
}

#[inline]
pub(crate) fn pow(base: f64, exponent: f64) -> f64 {
    match intel() {
        // SAFETY: the Intel double-precision power export accepts both f64 arguments.
        Some(intel) => unsafe { (intel.pow)(base, exponent) },
        None => base.powf(exponent),
    }
}

#[inline]
pub(crate) fn pow32(base: f32, exponent: f32) -> f32 {
    match intel() {
        // SAFETY: the function was loaded with the matching ABI and signature.
        Some(intel) => unsafe { (intel.powf)(base, exponent) },
        None => base.powf(exponent),
    }
}

/// The square root as `powf(base, 0.5)` from the loaded library, otherwise `sqrt`.
#[inline]
pub(crate) fn half_power32(base: f32) -> f32 {
    match intel() {
        // SAFETY: the function was loaded with the matching ABI and signature.
        Some(intel) => unsafe { (intel.powf)(base, 0.5) },
        None => base.sqrt(),
    }
}

#[cfg(windows)]
fn address(path: &str, symbol: &CStr) -> Option<*mut c_void> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }
    let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: both strings are NUL-terminated; a null handle or symbol is checked. The library
    // is never unloaded, so the function pointer stays valid.
    unsafe {
        let module = LoadLibraryW(wide.as_ptr());
        if module.is_null() {
            return None;
        }
        let sym = GetProcAddress(module, symbol.as_ptr().cast());
        (!sym.is_null()).then_some(sym)
    }
}

#[cfg(not(windows))]
fn address(_path: &str, _symbol: &CStr) -> Option<*mut c_void> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_or_missing_library_selects_rust() {
        assert!(load(None).is_none());
        let missing = std::env::temp_dir().join(format!(
            "fast-unsteady-missing-2d-libm-{}.dll",
            std::process::id()
        ));
        assert!(load(Some(missing.display().to_string())).is_none());
    }

    #[test]
    fn reported_source_matches_the_loaded_functions() {
        match (source(), intel()) {
            (PowfSource::IntelDll(path), Some(intel)) => assert_eq!(path, intel.path),
            (PowfSource::Rust, None) => assert_eq!(pow(2.0, 0.5), 2f64.powf(0.5)),
            (source, intel) => panic!("{source:?} reported, loaded {}", intel.is_some()),
        }
    }

    /// The Intel DLL shipped with HEC-RAS 7.0.2 exports both functions (Windows hosts with it).
    #[cfg(windows)]
    #[test]
    fn hec_ras_libmmd_exports_both_functions() {
        let path = std::env::var("FAST_UNSTEADY_INTEL_LIBM").unwrap_or_else(|_| {
            r"C:\Program Files (x86)\HEC\HEC-RAS\7.0.2\x64\libmmd.dll".to_owned()
        });
        if !std::path::Path::new(&path).exists() {
            eprintln!("skipped: {path} is not present");
            return;
        }
        let intel = load(Some(path.clone())).expect("pow and powf exports");
        assert_eq!(intel.path, path);
        // SAFETY: loaded with the matching signatures.
        unsafe {
            assert_eq!((intel.pow)(4.0, 0.5), 2.0);
            assert_eq!((intel.powf)(4.0, 0.5), 2.0);
        }
    }
}
