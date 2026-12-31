//! Single-precision `powf`, where the native solver calls the Intel libm.
//!
//! HEC-RAS 7.0.2 links Intel libm 2026.0 statically (ASSESSMENT section 7a). Its `powf(x, 0.5)` is
//! not always the correctly rounded square root: on JunctionHydraulics p04 with the geometric-mean
//! friction slope (friction method 3) one segment in about 50,000 evaluations differs by 1 ulp,
//! and that single ulp changes the iteration error from step 271 onwards. No simple rounding rule
//! reproduces it (flipping near-midpoint cases in either direction breaks other steps).
//!
//! The same library ships with HEC-RAS as `x64\libmmd.dll` (file version 2026.0.0). Loading its
//! exported `powf` at run time reproduces native bit for bit (method-3 variant `JH_fs3`, every
//! dataset). So:
//! - set `FAST_UNSTEADY_INTEL_LIBM` to that DLL's path to use Intel's `powf` (Windows only; the
//!   parity configuration, recorded in the solve report);
//! - otherwise the Rust fallback is used: `sqrt` for the exponent 0.5 (correctly rounded) and an
//!   f64 `powf` rounded to f32 for other exponents. See `docs/libm.md` for measured accuracy.
//!
//! This switch covers unsteady friction method 3 and LPI. The steady initial-profile and junction
//! calculations use their own square roots and a fixed-exponent conveyance power.

mod two_thirds;

pub(crate) use two_thirds::two_thirds;

/// Which `powf` implementation the engine uses.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum PowfSource {
    /// Intel libm loaded from the named DLL.
    IntelDll(String),
    /// Rust fallback (`sqrt` / f64 `powf`).
    Rust,
}

type PowF = unsafe extern "C" fn(f32, f32) -> f32;
type UnaryF = unsafe extern "C" fn(f32) -> f32;

struct Loaded {
    pow: Option<PowF>,
    asin: Option<UnaryF>,
    cos: Option<UnaryF>,
    source: PowfSource,
}

const INTEL_LIBM_ENV: &str = "FAST_UNSTEADY_INTEL_LIBM";

const RUST: Loaded = Loaded {
    pow: None,
    asin: None,
    cos: None,
    source: PowfSource::Rust,
};

fn configured() -> Result<&'static Loaded, &'static str> {
    static LIBM: std::sync::OnceLock<Result<Loaded, String>> = std::sync::OnceLock::new();
    LIBM.get_or_init(|| match std::env::var(INTEL_LIBM_ENV) {
        Ok(path) => load(&path)
            .map(|(pow, asin, cos)| Loaded {
                pow: Some(pow),
                asin,
                cos,
                source: PowfSource::IntelDll(path.clone()),
            })
            .map_err(|error| format!("{INTEL_LIBM_ENV}: cannot load \"{path}\": {error}")),
        Err(std::env::VarError::NotPresent) => Ok(RUST),
        Err(std::env::VarError::NotUnicode(path)) => Err(format!(
            "{INTEL_LIBM_ENV}: path is not valid Unicode: {path:?}"
        )),
    })
    .as_ref()
    .map_err(String::as_str)
}

fn loaded() -> &'static Loaded {
    configured().unwrap_or(&RUST)
}

/// The `powf` the engine is using (loads the DLL on first use).
pub fn source() -> PowfSource {
    loaded().source.clone()
}

/// The configured `powf` source, or a diagnostic if the requested Intel libm cannot be used.
pub fn try_source() -> Result<PowfSource, &'static str> {
    configured().map(|libm| libm.source.clone())
}

/// Environment equivalent of the CLI's `--require-intel-libm` (`1` turns it on).
pub const REQUIRE_INTEL_LIBM_ENV: &str = "FAST_UNSTEADY_REQUIRE_INTEL_LIBM";

/// Whether `FAST_UNSTEADY_REQUIRE_INTEL_LIBM` asks for the Intel libm.
pub fn intel_required_by_env() -> Result<bool, String> {
    parse_intel_required(std::env::var_os(REQUIRE_INTEL_LIBM_ENV).as_deref())
}

/// Unset, empty or `0` is off and `1` is on; anything else is an error.
fn parse_intel_required(value: Option<&std::ffi::OsStr>) -> Result<bool, String> {
    match value.map(|v| v.to_str()) {
        None => Ok(false),
        Some(Some("" | "0")) => Ok(false),
        Some(Some("1")) => Ok(true),
        Some(_) => Err(format!(
            "{REQUIRE_INTEL_LIBM_ENV} must be 0 or 1, not {:?}",
            value.unwrap_or_default()
        )),
    }
}

/// Powf dispatch for the fixed half exponent in unsteady friction method 3.
#[derive(Default)]
pub(crate) struct GeometricMeanPower(Option<PowF>);

impl GeometricMeanPower {
    pub(crate) fn configured() -> Self {
        Self(loaded().pow)
    }

    #[inline]
    pub(crate) fn half_power(&self, x: f32) -> f32 {
        match self.0 {
            // SAFETY: the Intel C export remains loaded for the life of the process.
            Some(powf) => unsafe { powf(x, 0.5) },
            None => x.sqrt(),
        }
    }
}

/// `powf(x, y)` in single precision.
#[inline]
pub fn powf(x: f32, y: f32) -> f32 {
    match loaded().pow {
        // SAFETY: `f` is the C `float powf(float, float)` export of the Intel libm DLL, which
        // has no preconditions and stays loaded for the life of the process.
        Some(f) => unsafe { f(x, y) },
        None if y == 0.5 => x.sqrt(),
        None => f64::from(x).powf(f64::from(y)) as f32,
    }
}

pub(crate) fn asinf(x: f32) -> f32 {
    match loaded().asin {
        // SAFETY: the loaded C `asinf` export accepts any f32.
        Some(f) => unsafe { f(x) },
        None => f64::from(x).asin() as f32,
    }
}

/// Circular barrel widths use cos(asin(t)), so the angle is in [-pi/2, pi/2].
/// Reduce to the nearest multiple of pi/64. On the residual interval [-H,H]
/// approximate cos(r) and sin(r)/r by even quadratics. Dropping T4 in
/// r^4 = H^4 (T4(r/H) + 8 (r/H)^2 - 1) / 8 gives the coefficients below.
/// The 6.6 rounding pattern matters even during warm-up. See docs/libm.md.
fn lateral_cosine_66(angle: f32) -> f32 {
    const H: f64 = std::f64::consts::PI / 128.0;
    const H2: f64 = H * H;
    const H4: f64 = H2 * H2;
    let x = f64::from(angle);
    let center = (x / (2.0 * H)).round() * (2.0 * H);
    let r = x - center;
    let cos_r = 1.0 - H4 / 192.0 - r * r * (0.5 - H2 / 24.0);
    let sin_r = r * (1.0 - H4 / 960.0 - r * r * (1.0 / 6.0 - H2 / 120.0));
    let (sin, cos) = center.sin_cos();
    (cos * cos_r - sin * sin_r) as f32
}

pub(crate) fn cosf(x: f32, lateral_6_6: bool) -> f32 {
    match loaded().cos {
        // SAFETY: the loaded C `cosf` export accepts any f32.
        Some(f) => unsafe { f(x) },
        None if lateral_6_6 => lateral_cosine_66(x),
        None => f64::from(x).cos() as f32,
    }
}

#[cfg(windows)]
fn load(path: &str) -> std::io::Result<(PowF, Option<UnaryF>, Option<UnaryF>)> {
    use core::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }
    let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: both strings are NUL-terminated; a null handle or symbol is checked. The library
    // stays loaded once a function pointer has been retained.
    unsafe {
        let module = LoadLibraryW(wide.as_ptr());
        if module.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let sym = GetProcAddress(module, c"powf".as_ptr().cast());
        if sym.is_null() {
            let error = std::io::Error::last_os_error();
            FreeLibrary(module);
            return Err(std::io::Error::new(error.kind(), format!("powf: {error}")));
        }
        let unary = |name: &core::ffi::CStr| {
            let sym = GetProcAddress(module, name.as_ptr().cast());
            (!sym.is_null()).then(|| std::mem::transmute::<*mut c_void, UnaryF>(sym))
        };
        let pow = std::mem::transmute::<*mut c_void, PowF>(sym);
        Ok((pow, unary(c"asinf"), unary(c"cosf")))
    }
}

#[cfg(not(windows))]
fn load(_path: &str) -> std::io::Result<(PowF, Option<UnaryF>, Option<UnaryF>)> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "Intel libm DLLs are supported on Windows only",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lateral_width_cosine_matches_synthetic_66_samples() {
        // Sample the two rounding directions on a uniform milliradian grid.
        for (angle, bits) in [
            (0.003, 0x3f7f_ffb4),
            (0.290, 0x3f75_4f78),
            (0.480, 0x3f63_121a),
            (0.837, 0x3f2b_710c),
            (1.439, 0x3e06_91ae),
        ] {
            assert_eq!(lateral_cosine_66(angle).to_bits(), bits);
            assert_eq!(lateral_cosine_66(-angle).to_bits(), bits);
        }
        for i in 0..=4096 {
            let angle = (i as f32 / 4096.0) * std::f32::consts::FRAC_PI_2;
            let reference = f64::from(angle).cos() as f32;
            assert!(
                lateral_cosine_66(angle)
                    .to_bits()
                    .abs_diff(reference.to_bits())
                    <= 1
            );
        }
    }

    #[test]
    fn require_switch_accepts_only_zero_or_one() {
        use std::ffi::OsStr;
        assert_eq!(parse_intel_required(None), Ok(false));
        assert_eq!(parse_intel_required(Some(OsStr::new(""))), Ok(false));
        assert_eq!(parse_intel_required(Some(OsStr::new("0"))), Ok(false));
        assert_eq!(parse_intel_required(Some(OsStr::new("1"))), Ok(true));
        let error = parse_intel_required(Some(OsStr::new("yes"))).unwrap_err();
        assert!(error.contains(REQUIRE_INTEL_LIBM_ENV), "{error}");
        assert!(error.contains("\"yes\""), "{error}");
    }

    #[test]
    fn fallback_half_power_is_sqrt() {
        if std::env::var_os("FAST_UNSTEADY_INTEL_LIBM").is_none() {
            assert_eq!(super::powf(2.0, 0.5), 2.0f32.sqrt());
            assert_eq!(super::powf(8.0, 1.0 / 3.0), 2.0);
        }
    }
}
