//! Optional Intel libm used by the Windows native comparison.

use std::ffi::{CStr, c_void};

type Pow = unsafe extern "C" fn(f64, f64) -> f64;
type Pow32 = unsafe extern "C" fn(f32, f32) -> f32;

#[inline]
pub(crate) fn pow(base: f64, exponent: f64) -> f64 {
    static POW: std::sync::OnceLock<Option<Pow>> = std::sync::OnceLock::new();
    let function = POW.get_or_init(|| {
        let path = std::env::var("FAST_UNSTEADY_INTEL_LIBM").ok()?;
        // SAFETY: the documented C pow export takes and returns doubles.
        address(&path, c"pow").map(|p| unsafe { std::mem::transmute::<*mut c_void, Pow>(p) })
    });
    match function {
        // SAFETY: the Intel double-precision power export accepts both f64 arguments.
        Some(pow) => unsafe { pow(base, exponent) },
        None => base.powf(exponent),
    }
}

#[inline]
pub(crate) fn pow32(base: f32, exponent: f32) -> f32 {
    static POW: std::sync::OnceLock<Option<Pow32>> = std::sync::OnceLock::new();
    let function = POW.get_or_init(|| {
        let path = std::env::var("FAST_UNSTEADY_INTEL_LIBM").ok()?;
        // SAFETY: the documented C powf export takes and returns floats.
        address(&path, c"powf").map(|p| unsafe { std::mem::transmute::<*mut c_void, Pow32>(p) })
    });
    match function {
        // SAFETY: the function was loaded with the matching ABI and signature.
        Some(pow) => unsafe { pow(base, exponent) },
        None => base.powf(exponent),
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
