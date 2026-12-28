//! The preconditioner precision of the GPU AGMG solver: one type and one reading of the settings
//! that name it, for the command line, a direct Rust caller and the C ABI.

use crate::loader::{PREC_FP64, PREC_MP_SAFE_F32_ALL, PREC_RTZ_Q16, PREC_RTZ_Q16_V32, PREC_V_FP32};
use fast_unsteady_linalg::settings::{self, Env, InvalidSetting};

pub const PRECISION_ENV: &str = "FAST_UNSTEADY_GPU_AMG_PRECISION";
/// `1` is another way to ask for [`GpuPrecision::Fp64`].
pub const FP64_ENV: &str = "FAST_UNSTEADY_GPU_AMG_FP64";
/// Whether the V-cycle runs in FP32: `0` takes that part out of the default,
/// [`GpuPrecision::RtzQ16V32`], and `1` keeps it.
pub const V_FP32_ENV: &str = "FAST_UNSTEADY_GPU_AMG_V_FP32";

/// The arithmetic of the preconditioner. The outer Krylov iteration is FP64 in every mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuPrecision {
    /// FP64 cycle with row-normalized FP32 smoothers.
    SafeF32,
    /// FP64 throughout.
    Fp64,
    /// The whole V-cycle in FP32.
    VFp32,
    /// Smoother values stored as RTZ unsigned Q0.16 in an FP64 cycle.
    RtzQ16,
    /// Q0.16 smoother values and an FP32 V-cycle.
    #[default]
    RtzQ16V32,
}

impl GpuPrecision {
    pub const ALL: [Self; 5] = [
        Self::SafeF32,
        Self::Fp64,
        Self::VFp32,
        Self::RtzQ16,
        Self::RtzQ16V32,
    ];

    /// The name receipts carry and [`Self::parse`] accepts.
    pub fn name(self) -> &'static str {
        match self {
            Self::SafeF32 => "mp-safe-f32",
            Self::Fp64 => "fp64",
            Self::VFp32 => "v-fp32",
            Self::RtzQ16 => "rtz-q16",
            Self::RtzQ16V32 => "rtz-q16-v32",
        }
    }

    /// A [`PRECISION_ENV`] value. `default` is the mode an unset variable gives.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "default" => Some(Self::default()),
            "mp-safe-f32-all" => Some(Self::SafeF32),
            name => Self::ALL.into_iter().find(|p| p.name() == name),
        }
    }

    /// The `precision_mode` of the C ABI.
    pub fn code(self) -> i32 {
        match self {
            Self::SafeF32 => PREC_MP_SAFE_F32_ALL,
            Self::Fp64 => PREC_FP64,
            Self::VFp32 => PREC_V_FP32,
            Self::RtzQ16 => PREC_RTZ_Q16,
            Self::RtzQ16V32 => PREC_RTZ_Q16_V32,
        }
    }

    fn fp32_cycle(self) -> bool {
        matches!(self, Self::VFp32 | Self::RtzQ16V32)
    }

    /// The precision the three variables ask for together. The two switches are older names for
    /// parts of the choice: a pair of settings that no one mode satisfies is refused.
    pub fn resolve(get: Env) -> Result<Self, InvalidSetting> {
        let named = settings::read(
            get,
            PRECISION_ENV,
            "rtz-q16-v32 (default), rtz-q16, v-fp32, mp-safe-f32 or fp64",
            Self::parse,
        )?;
        let fp64 = settings::read_flag(get, FP64_ENV)?;
        let fp32_cycle = settings::read_flag(get, V_FP32_ENV)?;
        let precision = named.unwrap_or(match (fp64, fp32_cycle) {
            (Some(true), _) => Self::Fp64,
            (_, Some(false)) => Self::RtzQ16,
            _ => Self::default(),
        });
        let conflict = |variable: &'static str| InvalidSetting {
            variable,
            value: get(variable).unwrap_or_default(),
            expected: format!(
                "no contradiction with the precision {} asked for by {}",
                precision.name(),
                if named.is_some() {
                    PRECISION_ENV
                } else {
                    FP64_ENV
                }
            ),
        };
        if fp64.is_some_and(|on| on != (precision == Self::Fp64)) {
            return Err(conflict(FP64_ENV));
        }
        if fp32_cycle.is_some_and(|on| on != precision.fp32_cycle()) {
            return Err(conflict(V_FP32_ENV));
        }
        Ok(precision)
    }
}

/// Environment settings, and the ABI mode they select or `None` for a refusal.
pub type PrecisionCase = (&'static [(&'static str, &'static str)], Option<i32>);

/// What each setting alone or in company selects, as the C ABI code; `None` is refused. The
/// command line's tests read the same table.
#[doc(hidden)]
pub const PRECISION_TABLE: &[PrecisionCase] = &[
    (&[], Some(PREC_RTZ_Q16_V32)),
    (&[(PRECISION_ENV, "default")], Some(PREC_RTZ_Q16_V32)),
    (&[(PRECISION_ENV, "rtz-q16-v32")], Some(PREC_RTZ_Q16_V32)),
    (&[(PRECISION_ENV, "rtz-q16")], Some(PREC_RTZ_Q16)),
    (&[(PRECISION_ENV, " RTZ-Q16 ")], Some(PREC_RTZ_Q16)),
    (&[(PRECISION_ENV, "v-fp32")], Some(PREC_V_FP32)),
    (
        &[(PRECISION_ENV, "mp-safe-f32")],
        Some(PREC_MP_SAFE_F32_ALL),
    ),
    (
        &[(PRECISION_ENV, "mp-safe-f32-all")],
        Some(PREC_MP_SAFE_F32_ALL),
    ),
    (&[(PRECISION_ENV, "fp64")], Some(PREC_FP64)),
    (&[(FP64_ENV, "1")], Some(PREC_FP64)),
    (&[(FP64_ENV, "TRUE")], Some(PREC_FP64)),
    (&[(FP64_ENV, "off")], Some(PREC_RTZ_Q16_V32)),
    (&[(V_FP32_ENV, "1")], Some(PREC_RTZ_Q16_V32)),
    (&[(V_FP32_ENV, "0")], Some(PREC_RTZ_Q16)),
    (&[(FP64_ENV, "yes"), (V_FP32_ENV, "no")], Some(PREC_FP64)),
    (
        &[(PRECISION_ENV, "v-fp32"), (V_FP32_ENV, "on")],
        Some(PREC_V_FP32),
    ),
    (&[(PRECISION_ENV, "fp64"), (FP64_ENV, "1")], Some(PREC_FP64)),
    // Contradictions.
    (&[(FP64_ENV, "1"), (V_FP32_ENV, "1")], None),
    (&[(PRECISION_ENV, "fp64"), (FP64_ENV, "0")], None),
    (&[(PRECISION_ENV, "rtz-q16"), (FP64_ENV, "1")], None),
    (&[(PRECISION_ENV, "rtz-q16"), (V_FP32_ENV, "1")], None),
    (&[(PRECISION_ENV, "v-fp32"), (V_FP32_ENV, "0")], None),
    // Not a value.
    (&[(PRECISION_ENV, "")], None),
    (&[(PRECISION_ENV, "fp16")], None),
    (&[(FP64_ENV, "")], None),
    (&[(FP64_ENV, "2")], None),
    (&[(V_FP32_ENV, "flase")], None),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_settings_select_one_precision_or_are_refused() {
        for (settings, code) in PRECISION_TABLE {
            let get = |name: &str| {
                let (_, value) = settings.iter().find(|(variable, _)| *variable == name)?;
                Some((*value).to_owned())
            };
            match (GpuPrecision::resolve(&get), code) {
                (Ok(precision), Some(code)) => assert_eq!(precision.code(), *code, "{settings:?}"),
                (Err(e), None) => assert!(e.to_string().contains(e.variable)),
                (other, _) => panic!("{settings:?}: {other:?}, expected {code:?}"),
            }
        }
    }

    #[test]
    fn names_and_codes_are_one_to_one() {
        for (i, precision) in GpuPrecision::ALL.into_iter().enumerate() {
            assert_eq!(GpuPrecision::parse(precision.name()), Some(precision));
            assert_eq!(precision.code(), i as i32);
        }
    }
}
