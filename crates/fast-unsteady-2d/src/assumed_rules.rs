//! Assumption switches of the 2D diffusion-wave engine, all off by default.
//!
//! Static-confirmed, ungraded: no HEC-RAS result has graded any of these rules yet, so the
//! engine keeps its current arithmetic unless a switch is on. A run records the switches it
//! used and marks its result as using an unqualified feature.

use std::ffi::{OsStr, OsString};

/// Rain joins each cell balance after every boundary term, not before.
pub const RAIN_LAST_ENV: &str = "FAST_UNSTEADY_2D_RAIN_AFTER_BOUNDARY_TERMS";
/// The face velocity behind a Courant number: closed perimeter faces carry one, and flow-line
/// faces use the binary32 value.
pub const COURANT_VELOCITY_ENV: &str = "FAST_UNSTEADY_2D_COURANT_FACE_VELOCITY";
/// A Courant step in seconds is its step in hours times 3600.
pub const STEP_FROM_HOURS_ENV: &str = "FAST_UNSTEADY_2D_COURANT_STEP_FROM_HOURS";
/// Edge rules of the Courant step ladder.
pub const LADDER_EDGES_ENV: &str = "FAST_UNSTEADY_2D_COURANT_LADDER_EDGES";
/// The summation order of the rain volume and of the rain interpolation.
pub const RAIN_SUM_ORDER_ENV: &str = "FAST_UNSTEADY_2D_RAIN_SUM_ORDER";

/// The switches in force for one run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AssumedRules {
    pub rain_last: bool,
    pub courant_velocity: bool,
    pub step_from_hours: bool,
    pub ladder_edges: bool,
    pub rain_sum_order: bool,
}

impl AssumedRules {
    /// The switches the environment selects.
    pub fn from_env() -> Result<Self, String> {
        Self::parse(|name| std::env::var_os(name))
    }

    /// Unset, empty or `0` is off and `1` is on; anything else is an error.
    fn parse(value: impl Fn(&str) -> Option<OsString>) -> Result<Self, String> {
        let on = |name: &str| match value(name).as_deref().map(OsStr::to_str) {
            None | Some(Some("" | "0")) => Ok(false),
            Some(Some("1")) => Ok(true),
            Some(_) => Err(format!("{name} must be 0 or 1")),
        };
        Ok(Self {
            rain_last: on(RAIN_LAST_ENV)?,
            courant_velocity: on(COURANT_VELOCITY_ENV)?,
            step_from_hours: on(STEP_FROM_HOURS_ENV)?,
            ladder_edges: on(LADDER_EDGES_ENV)?,
            rain_sum_order: on(RAIN_SUM_ORDER_ENV)?,
        })
    }

    /// The variables of the switches that are on, for the solve receipt and the result file.
    pub fn on(&self) -> Vec<&'static str> {
        [
            (self.rain_last, RAIN_LAST_ENV),
            (self.courant_velocity, COURANT_VELOCITY_ENV),
            (self.step_from_hours, STEP_FROM_HOURS_ENV),
            (self.ladder_edges, LADDER_EDGES_ENV),
            (self.rain_sum_order, RAIN_SUM_ORDER_ENV),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect()
    }
}

#[cfg(test)]
mod assumed_rules_tests {
    use super::*;

    fn parsed(name: &'static str, text: &str) -> Result<AssumedRules, String> {
        AssumedRules::parse(|asked| (asked == name).then(|| OsString::from(text)))
    }

    #[test]
    fn every_switch_is_off_without_a_variable() {
        let rules = AssumedRules::parse(|_| None).unwrap();
        assert_eq!(rules, AssumedRules::default());
        assert!(rules.on().is_empty());
    }

    #[test]
    fn each_variable_turns_on_only_its_own_rule() {
        for name in [
            RAIN_LAST_ENV,
            COURANT_VELOCITY_ENV,
            STEP_FROM_HOURS_ENV,
            LADDER_EDGES_ENV,
            RAIN_SUM_ORDER_ENV,
        ] {
            assert_eq!(parsed(name, "1").unwrap().on(), [name]);
            assert_eq!(parsed(name, "0").unwrap(), AssumedRules::default());
            assert_eq!(parsed(name, "").unwrap(), AssumedRules::default());
            let error = parsed(name, "yes").unwrap_err();
            assert!(error.contains(name), "{error}");
        }
    }
}
