//! The one grammar of the solvers' environment settings.
//!
//! A value is trimmed. A switch is `1`, `true`, `on`, `yes`, `0`, `false`, `off` or `no` in any
//! case; a number is read whole, with no trailing text. A variable that is set to anything else,
//! an empty value included, is an [`InvalidSetting`] and never quietly a default or an "on".
//!
//! The command line refuses an invalid setting before it opens a plan ([`check_switches`] and the
//! option readers). Code with no way to refuse reads a switch with [`switch`], which keeps the
//! default and says so on stderr. The CUDA plugin reads its own settings by the same grammar
//! (`cuda/env_settings.h`).

use std::fmt;

/// An environment lookup: [`process_env`], or a table in tests.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The process environment. A value that is not Unicode is seen with replacement characters, so
/// it is refused and not taken for an unset variable.
pub fn process_env(name: &str) -> Option<String> {
    std::env::var_os(name).map(|v| v.to_string_lossy().into_owned())
}

/// A setting whose value cannot be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidSetting {
    pub variable: &'static str,
    pub value: String,
    /// What a usable value is, or what the value contradicts.
    pub expected: String,
}

impl fmt::Display for InvalidSetting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}={:?} cannot be used: expected {}; unset it to use the default",
            self.variable, self.value, self.expected
        )
    }
}

impl std::error::Error for InvalidSetting {}

/// `None` when the variable is unset, the parsed value when it is usable, and an error otherwise.
/// `parse` gets the trimmed text.
pub fn read<T>(
    get: Env,
    variable: &'static str,
    expected: &str,
    parse: impl Fn(&str) -> Option<T>,
) -> Result<Option<T>, InvalidSetting> {
    let Some(value) = get(variable) else {
        return Ok(None);
    };
    match parse(value.trim()) {
        Some(parsed) => Ok(Some(parsed)),
        None => Err(InvalidSetting {
            variable,
            value,
            expected: expected.to_owned(),
        }),
    }
}

/// What [`flag`] accepts, for messages.
pub const FLAG_VALUES: &str = "one of 1, true, on, yes, 0, false, off, no";

/// A switch value in any case and with blanks around it.
pub use crate::amg::parse_flag as flag;

/// [`read`] of a switch.
pub fn read_flag(get: Env, variable: &'static str) -> Result<Option<bool>, InvalidSetting> {
    read(get, variable, FLAG_VALUES, flag)
}

/// A finite number above 0.
pub fn positive_f64(s: &str) -> Option<f64> {
    s.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

/// An integer of at least 1.
pub fn positive_usize(s: &str) -> Option<usize> {
    s.parse::<usize>().ok().filter(|&v| v > 0)
}

/// An integer of at least 0.
pub fn any_usize(s: &str) -> Option<usize> {
    s.parse::<usize>().ok()
}

/// The value of an environment read that cannot fail: an invalid setting is reported on stderr
/// and gives `default`.
pub fn or_default<T>(setting: Result<Option<T>, InvalidSetting>, default: T) -> T {
    match setting {
        Ok(value) => value.unwrap_or(default),
        Err(e) => {
            eprintln!("fast-unsteady: warning: {e}; the default is used");
            default
        }
    }
}

/// A switch of the process environment, `default` when it is unset or (with a warning) invalid.
pub fn switch(variable: &'static str, default: bool) -> bool {
    or_default(read_flag(&process_env, variable), default)
}

/// The switches this crate reads with [`switch`].
pub const SWITCHES: &[&str] = &[
    "FAST_UNSTEADY_FAER_BLOCK_SPARSE",
    "FAST_UNSTEADY_FAER_DIAG",
    "FAST_UNSTEADY_FAER_DIRECT",
    "FAST_UNSTEADY_FAER_FAST_1RHS",
    "FAST_UNSTEADY_FAER_FLUSH_SUBNORMALS",
    "FAST_UNSTEADY_FAER_MESH_PARALLEL",
    "FAST_UNSTEADY_FAER_PAR_TOP_SOLVE",
    "FAST_UNSTEADY_FAER_PATH_REFACTOR",
    "FAST_UNSTEADY_FAER_REUSE",
    "FAST_UNSTEADY_FAER_REUSE_DIAG_SCALE",
    "FAST_UNSTEADY_FAER_SMALL_RHS",
    "FAST_UNSTEADY_FAER_STRIP_DIAG",
    "FAST_UNSTEADY_FAER_STRIP_INDUCED",
    "FAST_UNSTEADY_FAER_SUBTREE",
    "FAST_UNSTEADY_FAER_TOP_CHUNKED",
    "FAST_UNSTEADY_FAER_TOP_PARALLEL",
    "FAST_UNSTEADY_FAER_TUNED_RELAX",
    "FAST_UNSTEADY_FAER_WOODBURY_SHADOW",
    "FAST_UNSTEADY_FAER_ZERO_PRUNE",
    "FAST_UNSTEADY_MKL_FLUSH_SUBNORMALS",
    "FAST_UNSTEADY_PARDISO_SPLIT",
    "FAST_UNSTEADY_SPD_PATTERN_CACHE",
    "FAST_UNSTEADY_SPD_SKIP_EQUAL",
];

/// Refuses the first invalid switch of `switches`, and an invalid value of the two faer settings
/// that take a switch or something else.
pub fn check_switches(get: Env, switches: &[&'static str]) -> Result<(), InvalidSetting> {
    for variable in switches {
        read_flag(get, variable)?;
    }
    #[cfg(feature = "faer")]
    {
        crate::faer_spd::woodbury_rank(get)?;
        crate::faer_spd::comp_split(get)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_has_one_grammar() {
        for on in ["1", "true", "TRUE", "on", "Yes", " on "] {
            assert_eq!(flag(on), Some(true), "{on:?}");
        }
        for off in ["0", "false", "False", "OFF", "no", "\toff\n"] {
            assert_eq!(flag(off), Some(false), "{off:?}");
        }
        for bad in ["", " ", "2", "enabled", "force", "0x1", "off off"] {
            assert_eq!(flag(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn numbers_are_read_whole() {
        assert_eq!((positive_usize("3"), any_usize("0")), (Some(3), Some(0)));
        assert_eq!(positive_f64("1e-9"), Some(1e-9));
        for bad in ["", "3x", "1.5", "-1", "+-1", "0"] {
            assert_eq!(positive_usize(bad), None, "{bad:?}");
        }
        for bad in ["", "0", "-1", "nan", "inf", "1e-9 s"] {
            assert_eq!(positive_f64(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn an_invalid_value_is_an_error_and_never_an_on() {
        const NAME: &str = "FAST_UNSTEADY_FAER_DIRECT";
        let set = |value: &'static str| move |_: &str| Some(value.to_owned());
        assert_eq!(read_flag(&|_| None, NAME), Ok(None));
        assert_eq!(read_flag(&set("OFF"), NAME), Ok(Some(false)));
        let error = read_flag(&set("flase"), NAME).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("FAST_UNSTEADY_FAER_DIRECT=\"flase\"")
        );
        for default in [true, false] {
            assert_eq!(or_default(read_flag(&set("flase"), NAME), default), default);
        }
        assert!(check_switches(&set("flase"), &[NAME]).is_err());
        assert!(check_switches(&set("no"), SWITCHES).is_ok());
    }

    /// The preflight checks every switch the sources read.
    #[test]
    fn the_list_of_switches_is_the_one_the_sources_read() {
        let sources = [
            include_str!("faer_spd.rs"),
            include_str!("spd_reuse.rs"),
            include_str!("lib.rs"),
        ];
        let mut read: Vec<&str> = sources
            .iter()
            .flat_map(|text| text.split("settings::switch(").skip(1))
            .filter_map(|call| call.trim_start().strip_prefix('"')?.split('"').next())
            .collect();
        read.sort_unstable();
        read.dedup();
        assert_eq!(read, SWITCHES);
    }
}
