//! Exact (strict-safe) speed-ups that can be switched off for A/B checks.
//!
//! Each one returns bit-for-bit what the code without it computes; the parity matrix confirmed that on every
//! qualified 2D case with MKL and faer. `FAST_UNSTEADY_2D_OFF` takes a comma-separated list of
//! the names below (or `all`) and turns those off, for timing and for re-proving parity.
//!
//! | Name | Change |
//! |---|---|
//! | `face_memo` | per-face memo of `face_section`, keyed by elevation bits |
//! | `trace_edges` | SWE characteristic trace reads precomputed oriented edge vectors |
//! | `active_reuse` | DW keeps the active domain's structure while the wet set is unchanged |

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
pub struct Switches {
    pub face_memo: bool,
    pub trace_edges: bool,
    pub active_reuse: bool,
}

impl Switches {
    fn from_env() -> Self {
        let off = std::env::var("FAST_UNSTEADY_2D_OFF").unwrap_or_default();
        let off: Vec<&str> = off.split(',').map(str::trim).collect();
        let on = |name: &str| !(off.contains(&"all") || off.contains(&name));
        Self {
            face_memo: on("face_memo"),
            trace_edges: on("trace_edges"),
            active_reuse: on("active_reuse"),
        }
    }
}

/// The switches in force (read once from the environment).
#[inline]
pub fn switches() -> &'static Switches {
    static SWITCHES: OnceLock<Switches> = OnceLock::new();
    SWITCHES.get_or_init(Switches::from_env)
}

/// Floating-point evaluation mode for 2D hydraulic kernels.
///
/// The default [`Self::LegacyParity`] preserves the exact floating-point operation
/// ordering of the legacy solver paths for bit-for-bit regression parity.
/// Opting into [`Self::WellBalanced`] enables catastrophic-cancellation (`C6`)
/// mitigations:
/// - edge-difference pressure products with Neumaier compensated summation,
/// - factored cut-face slopes `(stage_a - stage_b) * inv_dx`,
/// - forward relative-depth HTAB interpolation near the bed invert,
/// - factored bed-step stage difference `(depth - base_depth) * (depth + base_depth)`,
/// - Dekker/Veltkamp error-free 2x2 determinant for face-gradient normal equations, and
/// - full-`f64` Manning exponents (`2.0 / 3.0` and zero-FMA `r * cbrt_no_fma(r)`).
///
/// Set `FAST_UNSTEADY_2D_FP_MODE=well-balanced` to opt in via the environment,
/// or configure individual solvers via their `with_fp_mode` / `set_fp_mode` APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FloatingPointMode {
    /// Preserve exact legacy operation order for bit-for-bit parity (default).
    #[default]
    LegacyParity,
    /// Opt-in well-balanced / high-accuracy mode eliminating `C6` cancellation cliffs.
    WellBalanced,
}

impl FloatingPointMode {
    /// Environment variable controlling the default solver floating-point mode.
    pub const ENV_VAR: &'static str = "FAST_UNSTEADY_2D_FP_MODE";

    /// Parse a mode name from a configuration or environment string.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "legacy" | "legacy-parity" | "legacy_parity" | "parity" => Some(Self::LegacyParity),
            "well-balanced" | "well_balanced" | "wellbalanced" | "high-accuracy"
            | "high_accuracy" | "c6" => Some(Self::WellBalanced),
            _ => None,
        }
    }

    /// Resolve a mode from an environment lookup result, defaulting to [`Self::LegacyParity`].
    pub fn from_env_value(value: Result<String, std::env::VarError>) -> Self {
        match value {
            Ok(text) => Self::parse(&text).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    /// Read the active mode from [`Self::ENV_VAR`], defaulting to [`Self::LegacyParity`].
    pub fn from_env() -> Self {
        Self::from_env_value(std::env::var(Self::ENV_VAR))
    }

    /// Returns `true` when catastrophic-cancellation mitigations are enabled.
    #[inline]
    pub const fn is_well_balanced(self) -> bool {
        matches!(self, Self::WellBalanced)
    }
}

/// One step of Neumaier's improved Kahan-Babuska compensated summation.
#[inline]
pub(crate) fn neumaier_add(sum: &mut f64, comp: &mut f64, value: f64) {
    let t = *sum + value;
    if sum.abs() >= value.abs() {
        *comp += (*sum - t) + value;
    } else {
        *comp += (value - t) + *sum;
    }
    *sum = t;
}

/// Error-free product `a * b = p + err` via Dekker/Veltkamp splitting.
///
/// Uses only standard IEEE-754 `+`, `-`, `*` (zero hardware FMA instructions),
/// keeping the release binary compliant with the zero-FMA portability check
/// while delivering 106-bit intermediate product accuracy.
#[inline]
pub(crate) fn two_prod_no_fma(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let p = a * b;
    let ca = SPLIT * a;
    let ah = ca - (ca - a);
    let al = a - ah;
    let cb = SPLIT * b;
    let bh = cb - (cb - b);
    let bl = b - bh;
    let err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, err)
}

/// Pure IEEE-754 cube root with zero FMA instructions and zero `libm::cbrt` linkage.
///
/// Rust's `f64::cbrt` statically pulls `compiler_builtins`/`libm` on Linux, which
/// emits FMA instructions and violates the release binary's zero-FMA portability
/// gate. This implementation reduces `|r| = m * 2^(3q)` with `m in [1, 8)`, applies
/// three cubically convergent Halley iterations followed by one Dekker-residual
/// Newton refinement step, and rescales exactly by `2^q`.
#[inline]
pub(crate) fn cbrt_no_fma(r: f64) -> f64 {
    if r == 0.0 || !r.is_finite() {
        return r;
    }
    let sign = r < 0.0;
    let mut x = r.abs();
    let mut q_bias = 0_i32;

    // Rescale subnormals into the normal range using an exact cube (2^54 = (2^18)^3).
    if (x.to_bits() >> 52) == 0 {
        x *= f64::from_bits((1023 + 54) << 52);
        q_bias = -18;
    }

    let bits = x.to_bits();
    let exp = ((bits >> 52) as i32) - 1023;
    let q = exp.div_euclid(3) + q_bias;
    let rem = exp.rem_euclid(3);

    // Exact reduction into m in [1.0, 8.0), so cbrt(m) in [1.0, 2.0).
    let m = f64::from_bits((bits & ((1_u64 << 52) - 1)) | (((1023 + rem) as u64) << 52));

    // Linear initial guess on [1, 8) -> [1, 2) (max relative error < 0.12).
    let mut y = 1.0 + (m - 1.0) * (1.0 / 7.0);

    // Three Halley iterations (cubic convergence: 0.12 -> 2e-3 -> 5e-9 -> < 1e-24).
    for _ in 0..3 {
        let y3 = y * y * y;
        let two_m = m + m;
        let two_y3 = y3 + y3;
        y *= (y3 + two_m) / (two_y3 + m);
    }

    // One exact Dekker-residual Newton step on m in [1, 8), y in [1, 2) (overflow-free).
    let (y2_hi, y2_lo) = two_prod_no_fma(y, y);
    let (y3_hi, y3_lo_a) = two_prod_no_fma(y2_hi, y);
    let y3_lo = y3_lo_a + y2_lo * y;
    let residual = (y3_hi - m) + y3_lo;
    y -= residual / (3.0 * y2_hi);

    // Exact power-of-2 rescaling (1023 + q is always in [664, 1364], a normal power of 2).
    let scale = f64::from_bits(((1023 + q) as u64) << 52);
    let result = y * scale;
    if sign { -result } else { result }
}
