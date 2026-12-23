//! Opt-in 2D rules, static-confirmed and ungraded. Each is off by default.
//!
//! A switch is an environment variable: unset, empty or `0` is off and `1` is on; anything else
//! is an error. The model readers and the command line refuse a bad value.

use std::ffi::{OsStr, OsString};
use std::sync::OnceLock;

/// `1`: the face split of a flow hydrograph takes the square root of the energy slope as
/// `powf(slope, 0.5)` from the loaded Intel library. No effect without the library.
const FACE_SPLIT_INTEL_POWF_ENV: &str = "FAST_UNSTEADY_FACE_SPLIT_INTEL_POWF";
/// `1`: the combined-warmup outflow weight takes its powers, the square root included, from the
/// loaded Intel library's `powf`. No effect without the library.
const WARMUP_WEIGHT_INTEL_POWF_ENV: &str = "FAST_UNSTEADY_WARMUP_WEIGHT_INTEL_POWF";
/// `1`: in a fixed-step plan, a warmup step setting longer than the computation interval is cut
/// to the computation interval.
const CAP_WARMUP_STEP_ENV: &str = "FAST_UNSTEADY_CAP_WARMUP_STEP";
/// `1`: report zero ungated same-mesh segment flow at simulation start.
const ZERO_INITIAL_WEIR_FLOW_ENV: &str = "FAST_UNSTEADY_ZERO_INITIAL_WEIR_FLOW";
/// No effect: same-mesh culvert groups run under `geometry.same_mesh_experimental` alone. Kept so
/// that a receipt still records a set variable.
const SAME_MESH_CULVERT_ENV: &str = "FAST_UNSTEADY_SAME_MESH_CULVERT";
/// `1` with [`SAME_MESH_USER_GATE_ENV`]: the method-4 gate form. Ungated weir-equation overflow
/// runs under `geometry.same_mesh_experimental` alone.
const SAME_MESH_WEIR_EQUATION_ENV: &str = "FAST_UNSTEADY_SAME_MESH_WEIR_EQUATION";
const SAME_MESH_USER_GATE_ENV: &str = "FAST_UNSTEADY_SAME_MESH_USER_GATE";

/// Which of the opt-in 2D rules are on. The solve receipt records each one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuleSwitches {
    pub face_split_intel_powf: bool,
    pub warmup_weight_intel_powf: bool,
    pub cap_warmup_step: bool,
    pub zero_initial_weir_flow: bool,
    pub same_mesh_culvert: bool,
    pub same_mesh_weir_equation: bool,
    pub same_mesh_user_gate: bool,
}

impl RuleSwitches {
    pub fn from_env() -> Result<Self, String> {
        Self::from_values(|name| std::env::var_os(name))
    }

    /// The environment variables of the rules that are on.
    pub fn enabled(&self) -> impl Iterator<Item = &'static str> {
        [
            (self.face_split_intel_powf, FACE_SPLIT_INTEL_POWF_ENV),
            (self.warmup_weight_intel_powf, WARMUP_WEIGHT_INTEL_POWF_ENV),
            (self.cap_warmup_step, CAP_WARMUP_STEP_ENV),
            (self.zero_initial_weir_flow, ZERO_INITIAL_WEIR_FLOW_ENV),
            (self.same_mesh_culvert, SAME_MESH_CULVERT_ENV),
            (self.same_mesh_weir_equation, SAME_MESH_WEIR_EQUATION_ENV),
            (self.same_mesh_user_gate, SAME_MESH_USER_GATE_ENV),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
    }

    fn from_values(value: impl Fn(&str) -> Option<OsString>) -> Result<Self, String> {
        let on = |name| parse_switch(name, value(name).as_deref());
        Ok(Self {
            face_split_intel_powf: on(FACE_SPLIT_INTEL_POWF_ENV)?,
            warmup_weight_intel_powf: on(WARMUP_WEIGHT_INTEL_POWF_ENV)?,
            cap_warmup_step: on(CAP_WARMUP_STEP_ENV)?,
            zero_initial_weir_flow: on(ZERO_INITIAL_WEIR_FLOW_ENV)?,
            same_mesh_culvert: on(SAME_MESH_CULVERT_ENV)?,
            same_mesh_weir_equation: on(SAME_MESH_WEIR_EQUATION_ENV)?,
            same_mesh_user_gate: on(SAME_MESH_USER_GATE_ENV)?,
        })
    }
}

fn parse_switch(name: &str, value: Option<&OsStr>) -> Result<bool, String> {
    match value.map(|v| v.to_str()) {
        None | Some(Some("" | "0")) => Ok(false),
        Some(Some("1")) => Ok(true),
        Some(_) => Err(format!(
            "{name} must be 0 or 1, not {:?}",
            value.unwrap_or_default()
        )),
    }
}

/// The switches of this process, read once. A value [`RuleSwitches::from_env`] refuses reads as
/// all off here; no engine runs on it, because the model readers refuse it first.
pub(crate) fn switches() -> RuleSwitches {
    static SWITCHES: OnceLock<RuleSwitches> = OnceLock::new();
    *SWITCHES.get_or_init(|| RuleSwitches::from_env().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_rule_is_off_unless_its_variable_is_1() {
        for value in [None, Some(""), Some("0")] {
            let switches = RuleSwitches::from_values(|_| value.map(OsString::from)).unwrap();
            assert_eq!(switches, RuleSwitches::default());
            assert_eq!(switches.enabled().count(), 0);
        }
        for name in [
            FACE_SPLIT_INTEL_POWF_ENV,
            WARMUP_WEIGHT_INTEL_POWF_ENV,
            CAP_WARMUP_STEP_ENV,
            ZERO_INITIAL_WEIR_FLOW_ENV,
            SAME_MESH_CULVERT_ENV,
            SAME_MESH_WEIR_EQUATION_ENV,
            SAME_MESH_USER_GATE_ENV,
        ] {
            let switches =
                RuleSwitches::from_values(|asked| (asked == name).then(|| "1".into())).unwrap();
            assert_eq!(switches.enabled().collect::<Vec<_>>(), [name]);
        }
    }

    #[test]
    fn another_value_is_an_error_that_names_the_variable() {
        let error =
            RuleSwitches::from_values(|name| (name == CAP_WARMUP_STEP_ENV).then(|| "yes".into()))
                .unwrap_err();
        assert!(error.contains(CAP_WARMUP_STEP_ENV), "{error}");
        assert!(error.contains("must be 0 or 1"), "{error}");
    }
}
