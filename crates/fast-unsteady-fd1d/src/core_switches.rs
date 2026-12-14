//! Default-off switches for 1D rules identified by static inspection that no HEC-RAS result has
//! confirmed yet. Each is read from its own environment variable: unset, empty or `0` is off,
//! `1` is on, and anything else is invalid input.

use std::ffi::{OsStr, OsString};

/// Adds the volumes of the 1D and coupled volume error in a second order. Only the rounding
/// differs.
pub const VOLUME_ERROR_TERM_ORDER_ENV: &str = "FAST_UNSTEADY_VOLUME_ERROR_TERM_ORDER";
/// Admits the friction slope averaging option "program selects appropriate method".
pub const PROGRAM_SELECTS_FRICTION_ENV: &str = "FAST_UNSTEADY_PROGRAM_SELECTS_FRICTION";
/// Rebuilds a lateral structure's velocity coefficient above the top of a cross-section table.
pub const LATERAL_HEAD_ABOVE_TABLE_ENV: &str = "FAST_UNSTEADY_LATERAL_HEAD_ABOVE_TABLE";
/// At a stage exactly on the pilot channel's top, scales the first regular row.
pub const PILOT_TIE_FIRST_ROW_ENV: &str = "FAST_UNSTEADY_PILOT_TIE_FIRST_ROW";
/// Switches pumps once per step, from the headwater accepted at the previous step instead of
/// the current iterate.
pub const PUMP_SWITCH_ACCEPTED_STAGE_ENV: &str = "FAST_UNSTEADY_PUMP_SWITCH_ACCEPTED_STAGE";
/// At an energy-option confluence, puts theta instead of 1 on an incoming reach end in its stage
/// row. The two differ only when theta is below 1.
pub const ENERGY_JUNCTION_THETA_ENV: &str = "FAST_UNSTEADY_ENERGY_JUNCTION_THETA";
/// Reports the boundary volumes of a model with storage areas from the single-precision step
/// volumes, as on other models, in place of the second double-precision sum.
pub const STEP_BOUNDARY_VOLUMES_ENV: &str = "FAST_UNSTEADY_STEP_BOUNDARY_VOLUMES";
/// Below a pilot channel's top, scales the section from the invert to the first regular row, as
/// on a section without a pilot channel, instead of stopping the run.
pub const PILOT_BELOW_TOP_FROM_INVERT_ENV: &str = "FAST_UNSTEADY_PILOT_BELOW_TOP_FROM_INVERT";

/// The switches of one run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoreSwitches {
    pub volume_error_term_order: bool,
    pub program_selects_friction: bool,
    pub lateral_head_above_table: bool,
    pub pilot_tie_first_row: bool,
    pub pump_switch_accepted_stage: bool,
    pub energy_junction_theta: bool,
    pub step_boundary_volumes: bool,
    pub pilot_below_top_from_invert: bool,
}

impl CoreSwitches {
    /// Reads the variables above. The error names the variable with a value that is not accepted.
    pub fn from_env() -> Result<Self, String> {
        Self::read(|name| std::env::var_os(name))
    }

    fn read(value: impl Fn(&str) -> Option<OsString>) -> Result<Self, String> {
        let on = |name| parse(name, value(name).as_deref());
        Ok(Self {
            volume_error_term_order: on(VOLUME_ERROR_TERM_ORDER_ENV)?,
            program_selects_friction: on(PROGRAM_SELECTS_FRICTION_ENV)?,
            lateral_head_above_table: on(LATERAL_HEAD_ABOVE_TABLE_ENV)?,
            pilot_tie_first_row: on(PILOT_TIE_FIRST_ROW_ENV)?,
            pump_switch_accepted_stage: on(PUMP_SWITCH_ACCEPTED_STAGE_ENV)?,
            energy_junction_theta: on(ENERGY_JUNCTION_THETA_ENV)?,
            step_boundary_volumes: on(STEP_BOUNDARY_VOLUMES_ENV)?,
            pilot_below_top_from_invert: on(PILOT_BELOW_TOP_FROM_INVERT_ENV)?,
        })
    }

    /// The variables that are on, in the order of the fields.
    pub fn enabled(&self) -> Vec<&'static str> {
        [
            (self.volume_error_term_order, VOLUME_ERROR_TERM_ORDER_ENV),
            (self.program_selects_friction, PROGRAM_SELECTS_FRICTION_ENV),
            (self.lateral_head_above_table, LATERAL_HEAD_ABOVE_TABLE_ENV),
            (self.pilot_tie_first_row, PILOT_TIE_FIRST_ROW_ENV),
            (
                self.pump_switch_accepted_stage,
                PUMP_SWITCH_ACCEPTED_STAGE_ENV,
            ),
            (self.energy_junction_theta, ENERGY_JUNCTION_THETA_ENV),
            (self.step_boundary_volumes, STEP_BOUNDARY_VOLUMES_ENV),
            (
                self.pilot_below_top_from_invert,
                PILOT_BELOW_TOP_FROM_INVERT_ENV,
            ),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect()
    }
}

fn parse(name: &str, value: Option<&OsStr>) -> Result<bool, String> {
    match value.map(OsStr::to_str) {
        None | Some(Some("" | "0")) => Ok(false),
        Some(Some("1")) => Ok(true),
        Some(_) => Err(format!(
            "{name} must be 0 or 1, not {:?}",
            value.unwrap_or_default()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_are_off_by_default_and_accept_only_zero_and_one() {
        assert_eq!(CoreSwitches::read(|_| None), Ok(CoreSwitches::default()));
        for off in ["", "0"] {
            let read = CoreSwitches::read(|_| Some(off.into()));
            assert_eq!(read, Ok(CoreSwitches::default()));
        }
        let all = CoreSwitches::read(|_| Some("1".into())).unwrap();
        assert_eq!(all.enabled().len(), 8);
        for name in [
            VOLUME_ERROR_TERM_ORDER_ENV,
            PROGRAM_SELECTS_FRICTION_ENV,
            LATERAL_HEAD_ABOVE_TABLE_ENV,
            PILOT_TIE_FIRST_ROW_ENV,
            PUMP_SWITCH_ACCEPTED_STAGE_ENV,
            ENERGY_JUNCTION_THETA_ENV,
            STEP_BOUNDARY_VOLUMES_ENV,
            PILOT_BELOW_TOP_FROM_INVERT_ENV,
        ] {
            let error =
                CoreSwitches::read(|read| (read == name).then(|| "yes".into())).unwrap_err();
            assert!(error.contains(name), "{error}");
            assert!(error.contains("must be 0 or 1"), "{error}");
            let one = CoreSwitches::read(|read| (read == name).then(|| "1".into())).unwrap();
            assert_eq!(one.enabled(), [name]);
        }
    }
}
