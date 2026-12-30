//! The physics a run solves: the HEC-RAS 7.0.2 equations and discretizations, or one of the
//! research engines that do not claim parity with HEC-RAS.
//!
//! The choice is explicit. A plan, a machine or a solver never selects a research engine, and a
//! research engine never stands in for the regulatory one: [`PhysicsMode::from_name`] maps `auto`
//! to [`PhysicsMode::HecRas702`] on every plan.

use super::Refusal;

/// Opt-in key of [`PhysicsMode::SweHllTsg`].
pub const PHYSICS_SWE_HLL_TSG: &str = "physics.swe_hll_tsg";
/// Opt-in key of [`PhysicsMode::SweSx`].
pub const PHYSICS_SWE_SX: &str = "physics.swe_sx";
/// Opt-in key of [`PhysicsMode::Ras2025Explicit`].
pub const PHYSICS_RAS2025_EXPLICIT: &str = "physics.ras2025_explicit";
/// Refusal key of a research engine that the caller opted in to and this build does not have.
pub const PHYSICS_NOT_WIRED: &str = "physics.not_wired";

/// Which physics a run solves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PhysicsMode {
    /// The equations and discretizations of HEC-RAS 7.0.2. The only mode with a parity claim.
    #[default]
    HecRas702,
    /// Conservative explicit shallow water with the HLL-TSG subgrid flux. No parity claim.
    SweHllTsg,
    /// Conservative shallow water with weighted semi-explicit splitting. No parity claim.
    SweSx,
    /// The explicit scheme of HEC-RAS 2025, a development release. No claim of parity with
    /// HEC-RAS 7.0.2.
    Ras2025Explicit,
}

impl PhysicsMode {
    pub const ALL: [Self; 4] = [
        Self::HecRas702,
        Self::SweHllTsg,
        Self::SweSx,
        Self::Ras2025Explicit,
    ];

    /// The name of the mode on the command line and in the run records.
    pub fn name(self) -> &'static str {
        match self {
            Self::HecRas702 => "hecras-702",
            Self::SweHllTsg => "swe-hll-tsg",
            Self::SweSx => "swe-sx",
            Self::Ras2025Explicit => "ras2025-explicit",
        }
    }

    /// The mode of a name, or `None`. `auto` is the HEC-RAS 7.0.2 mode, always.
    pub fn from_name(name: &str) -> Option<Self> {
        if name == "auto" {
            return Some(Self::HecRas702);
        }
        Self::ALL.into_iter().find(|mode| mode.name() == name)
    }

    /// The key the caller must grant to run this mode; `None` for the default one.
    pub fn opt_in_key(self) -> Option<&'static str> {
        match self {
            Self::HecRas702 => None,
            Self::SweHllTsg => Some(PHYSICS_SWE_HLL_TSG),
            Self::SweSx => Some(PHYSICS_SWE_SX),
            Self::Ras2025Explicit => Some(PHYSICS_RAS2025_EXPLICIT),
        }
    }

    /// Whether results of this mode may be compared with HEC-RAS 7.0.2 for a parity claim.
    pub fn regulatory_parity_eligible(self) -> bool {
        self == Self::HecRas702
    }

    /// Why this mode cannot run, or `None`. `granted` tells whether the caller opted in to a key.
    pub fn refusal(self, granted: impl Fn(&str) -> bool) -> Option<Refusal> {
        let key = self.opt_in_key()?;
        let name = self.name();
        Some(if granted(key) {
            super::refusal(
                PHYSICS_NOT_WIRED,
                format!(
                    "--physics {name} is unsupported: its engine is not yet wired into this \
                     build; nothing was run, and no other physics replaces it"
                ),
                "v0.6.0",
            )
        } else {
            super::refusal(
                key,
                format!(
                    "--physics {name} makes no claim of parity with HEC-RAS 7.0.2; it needs \
                     --allow-unqualified-feature {key}"
                ),
                "v0.6.0",
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_and_the_default_are_the_hecras_mode() {
        assert_eq!(PhysicsMode::default(), PhysicsMode::HecRas702);
        assert_eq!(PhysicsMode::from_name("auto"), Some(PhysicsMode::HecRas702));
        for mode in PhysicsMode::ALL {
            assert_eq!(PhysicsMode::from_name(mode.name()), Some(mode));
            assert_eq!(
                mode.regulatory_parity_eligible(),
                mode.opt_in_key().is_none()
            );
        }
        for name in ["", "AUTO", "swe", "swe_sx", "hecras"] {
            assert_eq!(PhysicsMode::from_name(name), None, "{name:?}");
        }
    }

    #[test]
    fn a_research_mode_needs_its_own_key_and_then_has_no_engine() {
        assert_eq!(PhysicsMode::HecRas702.refusal(|_| false), None);
        assert_eq!(PhysicsMode::HecRas702.refusal(|_| true), None);
        let keys = [
            PHYSICS_SWE_HLL_TSG,
            PHYSICS_SWE_SX,
            PHYSICS_RAS2025_EXPLICIT,
        ];
        let research = PhysicsMode::ALL.into_iter().skip(1);
        for (mode, key) in research.zip(keys) {
            // Every key but the mode's own leaves it ungranted.
            let refused = mode.refusal(|granted| granted != key).unwrap();
            assert_eq!(refused.key, key);
            assert!(refused.detail.contains(key), "{}", refused.detail);
            let refused = mode.refusal(|granted| granted == key).unwrap();
            assert_eq!(refused.key, PHYSICS_NOT_WIRED);
            assert!(
                refused.detail.contains("not yet wired"),
                "{}",
                refused.detail
            );
            assert_eq!(refused.gate, None);
        }
    }
}
