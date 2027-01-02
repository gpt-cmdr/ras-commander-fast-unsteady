//! What a command asks to run, settled once from its flags and environment and before a plan is
//! opened: the physics, the granted opt-in keys and the switches that change results.
//!
//! A request keeps what is asked apart from what is granted. Asking for something that needs a
//! key it was not granted is a refusal (exit 3); a value that cannot be read is invalid input
//! (exit 2).

use crate::Args;
use crate::solver_env::SettingRefusal;
use fast_unsteady_2d::precipitation::RainScale;
use fast_unsteady_2d::route::{self, PhysicsMode};

/// Why a request does not run.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Stop {
    /// Invalid input: exit 2.
    Invalid(String),
    /// A typed refusal: exit 3.
    Refused(SettingRefusal),
}

impl From<String> for Stop {
    fn from(e: String) -> Self {
        Self::Invalid(e)
    }
}

/// A run as asked for, with everything it needs granted.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RunRequest {
    pub physics: PhysicsMode,
    /// The opt-in keys given, sorted, each once. What a run used is in its provenance.
    pub grants: Vec<String>,
    /// `--rain-scale`, when given.
    pub rain_scale: Option<f64>,
}

impl RunRequest {
    /// Settles the request of `args` and the environment. `runs` is false for the commands that
    /// take no solver settings (`inspect`): their values are read, and nothing is refused.
    pub fn settle(args: &Args, runs: bool) -> Result<Self, Stop> {
        let refused =
            |key: &'static str, detail: String| Err(Stop::Refused(SettingRefusal { key, detail }));
        // Which physics runs is settled first: no other setting, and no plan, can change it.
        if runs && let Some(refusal) = args.physics_refusal() {
            return Err(Stop::Refused(refusal));
        }
        if fast_unsteady_2d::dw::strict_volume_from_env()? && runs {
            let key = route::UNQUALIFIED_STRICT_VOLUME;
            let name = fast_unsteady_2d::dw::STRICT_VOLUME_ENV;
            if !args.allows(key) {
                return refused(
                    key,
                    format!(
                        "{name}=1 changes when a diffusion-wave step has converged, and with it \
                         the results; it needs --allow-unqualified-feature {key}"
                    ),
                );
            }
        }
        if runs && args.allows(fast_unsteady_2d::dw_substep::KEY) {
            fast_unsteady_2d::dw_substep::Config::from_env()?;
        }
        let key = route::UNQUALIFIED_SLAB_CHECKPOINT;
        if let Some(name) = route::slab_setting_from_env()?
            && runs
            && !args.allows(key)
        {
            return refused(
                key,
                format!(
                    "{name} makes the run a part of the window or replaces its state on the way; \
                     it needs --allow-unqualified-feature {key}"
                ),
            );
        }
        let mut grants = args.allow_unqualified.clone();
        grants.sort();
        grants.dedup();
        Ok(Self {
            physics: args.physics,
            grants,
            rain_scale: args.rain_scale,
        })
    }

    /// Sets the storm multiplier on this thread for as long as the guard lives, so concurrent
    /// storms each read their own rain, and says on stderr what is unqualified.
    pub fn begin(&self) -> Result<Option<RainScale>, String> {
        let rain = self.rain_scale.map(RainScale::set).transpose()?;
        if let Some(x) = self.rain_scale {
            eprintln!("fast-unsteady: note: opt-in storm rain scale {x} (unqualified)");
        }
        Ok(rain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settle(flags: &[&str], runs: bool) -> Result<RunRequest, Stop> {
        let flags: Vec<String> = flags.iter().map(|f| (*f).to_owned()).collect();
        RunRequest::settle(&crate::parse(&flags).unwrap(), runs)
    }

    #[test]
    fn a_request_keeps_the_ask_apart_from_the_grant() {
        let plain = settle(&["p.hdf"], true).unwrap();
        assert_eq!(plain.physics, PhysicsMode::HecRas702);
        assert!(plain.grants.is_empty());

        let key = route::PHYSICS_SWE_SX;
        let ask = ["p.hdf", "--physics", "swe-sx"];
        let grant = [
            "--allow-unqualified-feature",
            key,
            "--allow-unqualified-feature",
            "event.wind",
            "--allow-unqualified-feature",
            key,
        ];
        assert!(
            matches!(settle(&ask, true), Err(Stop::Refused(r)) if r.key == key),
            "an ask without its grant"
        );
        let granted = settle(&grant, true).unwrap();
        assert_eq!(granted.grants, ["event.wind", key]);
        // A grant alone asks for nothing, and a command that runs nothing refuses nothing.
        assert_eq!(granted.physics, PhysicsMode::HecRas702);
        assert!(settle(&ask, false).is_ok());
    }

    #[test]
    fn the_physics_of_a_request_is_never_chosen_for_the_caller() {
        for name in ["auto", "hecras-702"] {
            let request = settle(
                &[
                    "p.hdf",
                    "--physics",
                    name,
                    "--allow-unqualified-feature",
                    route::PHYSICS_SWE_SX,
                ],
                true,
            );
            assert_eq!(request.unwrap().physics, PhysicsMode::HecRas702);
        }
        let asked = settle(&["p.hdf", "--physics", "swe-sx"], true);
        assert!(matches!(asked, Err(Stop::Refused(r)) if r.key == route::PHYSICS_SWE_SX));
    }
}
