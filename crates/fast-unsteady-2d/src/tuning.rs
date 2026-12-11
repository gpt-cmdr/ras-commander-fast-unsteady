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
/// - Kahan's 2-FMA 2x2 determinant for face-gradient normal equations, and
/// - full-`f64` Manning exponents (`2.0 / 3.0` and `r * r.cbrt()`).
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
