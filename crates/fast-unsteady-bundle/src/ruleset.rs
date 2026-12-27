//! HEC-RAS version rule sets.
//!
//! A plan is solved under the rules of the HEC-RAS release that compiled it, never silently under
//! another release's rules: a bundle written by HEC-RAS 6.6 must reproduce 6.6 results, not 7.0.2
//! results. The rule set is taken from the root `File Version` attribute of the plan HDF, and the
//! boundary and execution sidecars must carry the same release header (checked in
//! [`crate::Bundle::open`]).
//!
//! | Rule set | `File Version` prefix | Routes | Status |
//! |---|---|---|---|
//! | [`RuleSet::Hecras70`] | `HEC-RAS 7.0` | all | qualified (see `equivalence/evidence.json`) |
//! | [`RuleSet::Hecras66`] | `HEC-RAS 6.6` (whole word) | 2D only, FD 1D | FD 1D and diffusion wave qualified; SWE-ELM qualified on the oneMKL 2021.3 runtime (the HEC-RAS 6.6 build) |
//!
//! The 6.6 rule set covers the 2D-only routes and the finite-difference 1D engine. The
//! finite-volume 1D engine, the coupled 1D + 2D route and the restart reader stay 7.0-only, and the
//! capability report refuses a 6.6 plan on them.
//!
//! A rule set is not a tolerance. Where the 6.6 and 7.0 solvers differ, the difference is
//! implemented as an explicit rule selected by [`RuleSet`], documented in `docs/rulesets.md` and
//! qualified against 6.6 reference runs. Qualification is per 2D equation set
//! ([`TwoDEquations`]) and, for SWE-ELM, per oneMKL runtime: a 6.6 diffusion-wave plan is
//! qualified; a 6.6 SWE-ELM plan is qualified on oneMKL 2021.3 (the HEC-RAS 6.6 build) and
//! refused with `ruleset.hecras_6_6` on any other runtime, and on a 2D-only route
//! `--allow-unqualified-ruleset` admits it for qualification runs, and the capability report,
//! solve report and result file record that it did.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::hdf::Value;

/// The 2D equation sets a plan uses, from the plan parameter `2D Equation Set` (one entry per 2D
/// area).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoDEquations {
    /// Every 2D area uses diffusion wave.
    DiffusionWave,
    /// At least one 2D area uses a shallow-water equation set (SWE-ELM or SWE-EM), or the plan
    /// does not say.
    ShallowWater,
}

impl TwoDEquations {
    /// Classifies the plan parameters. A missing or empty `2D Equation Set` is treated as
    /// shallow water, the conservative choice.
    pub fn from_plan_parameters(parameters: &BTreeMap<String, Value>) -> Self {
        let sets: Vec<&str> = match parameters.get("2D Equation Set") {
            Some(Value::Text(s)) => vec![s.as_str()],
            Some(Value::Texts(v)) => v.iter().map(String::as_str).collect(),
            _ => Vec::new(),
        };
        if !sets.is_empty() && sets.iter().all(|s| s.trim() == "Diffusion Wave") {
            Self::DiffusionWave
        } else {
            Self::ShallowWater
        }
    }
}

/// The oneMKL release HEC-RAS 6.6 ships, which 6.6 SWE-ELM parity requires.
pub const HECRAS66_MKL: (u32, u32) = (2021, 3);

/// The HEC-RAS release whose solver rules a plan is solved under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum RuleSet {
    /// HEC-RAS 7.0.x (7.0.1 Linux, 7.0.2 Windows): the reference the engines were built against.
    #[serde(rename = "hecras_7_0")]
    Hecras70,
    /// HEC-RAS 6.6 (September 2024).
    #[serde(rename = "hecras_6_6")]
    Hecras66,
}

impl RuleSet {
    /// The rule set for a plan HDF `File Version`, or `None` for an unsupported release.
    pub fn from_file_version(file_version: &str) -> Option<Self> {
        if file_version.starts_with("HEC-RAS 7.0") {
            Some(Self::Hecras70)
        } else if file_version == "HEC-RAS 6.6" || file_version.starts_with("HEC-RAS 6.6 ") {
            Some(Self::Hecras66)
        } else {
            None
        }
    }

    /// Stable machine name, reported in JSON and refusal keys.
    pub fn name(self) -> &'static str {
        match self {
            Self::Hecras70 => "hecras_7_0",
            Self::Hecras66 => "hecras_6_6",
        }
    }

    /// The label written into result files.
    pub fn label(self) -> &'static str {
        match self {
            Self::Hecras70 => "HEC-RAS 7.0",
            Self::Hecras66 => "HEC-RAS 6.6",
        }
    }

    /// Whether the rule set is qualified for a 2D route with these equation sets on the oneMKL
    /// runtime `mkl` (year, update) the process loaded. An unqualified rule set is refused unless
    /// the caller opts in.
    ///
    /// Diffusion wave is qualified under both rule sets. SWE-ELM parity depends on the PARDISO
    /// build: 6.6 SWE-ELM is qualified only on oneMKL 2021.3, the runtime HEC-RAS 6.6 ships (the
    /// HEC-RAS 6.6 build), and 7.0 SWE-ELM on any other runtime (the standard build).
    pub fn qualified_2d(self, equations: TwoDEquations, mkl: Option<(u32, u32)>) -> bool {
        match (self, equations) {
            (_, TwoDEquations::DiffusionWave) => true,
            (Self::Hecras70, TwoDEquations::ShallowWater) => !matches!(mkl, Some((2021, _))),
            (Self::Hecras66, TwoDEquations::ShallowWater) => mkl == Some(HECRAS66_MKL),
        }
    }

    /// Whether the finite-volume 1D route may run under this rule set.
    pub fn admits_finite_volume_1d(self) -> bool {
        matches!(self, Self::Hecras70)
    }

    /// Whether the coupled 1D + 2D routes may run under this rule set.
    pub fn admits_coupled(self) -> bool {
        matches!(self, Self::Hecras70)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_versions_map_to_rule_sets() {
        assert_eq!(
            RuleSet::from_file_version("HEC-RAS 7.0.2 October 2026"),
            Some(RuleSet::Hecras70)
        );
        assert_eq!(
            RuleSet::from_file_version("HEC-RAS 7.0.1"),
            Some(RuleSet::Hecras70)
        );
        assert_eq!(
            RuleSet::from_file_version("HEC-RAS 6.6 September 2024"),
            Some(RuleSet::Hecras66)
        );
        for other in [
            "HEC-RAS 6.5 February 2024",
            "HEC-RAS 6.60",
            "",
            "HEC-RAS 7.1",
        ] {
            assert_eq!(RuleSet::from_file_version(other), None, "{other}");
        }
    }

    #[test]
    fn names_are_stable() {
        // ras-commander reports these names; changing one is a contract change.
        assert_eq!(RuleSet::Hecras70.name(), "hecras_7_0");
        assert_eq!(RuleSet::Hecras66.name(), "hecras_6_6");
        use TwoDEquations::*;
        let (new, old) = (Some((2026, 1)), Some(HECRAS66_MKL));
        assert!(RuleSet::Hecras70.admits_finite_volume_1d());
        assert!(!RuleSet::Hecras66.admits_finite_volume_1d());
        assert!(RuleSet::Hecras70.admits_coupled() && !RuleSet::Hecras66.admits_coupled());
        for mkl in [new, old, None] {
            assert!(RuleSet::Hecras70.qualified_2d(DiffusionWave, mkl));
            assert!(RuleSet::Hecras66.qualified_2d(DiffusionWave, mkl));
        }
        assert!(RuleSet::Hecras70.qualified_2d(ShallowWater, new));
        assert!(RuleSet::Hecras70.qualified_2d(ShallowWater, None));
        assert!(!RuleSet::Hecras70.qualified_2d(ShallowWater, old));
        assert!(RuleSet::Hecras66.qualified_2d(ShallowWater, old));
        assert!(!RuleSet::Hecras66.qualified_2d(ShallowWater, new));
        assert!(!RuleSet::Hecras66.qualified_2d(ShallowWater, None));
        for r in [RuleSet::Hecras70, RuleSet::Hecras66] {
            assert_eq!(
                serde_json::to_value(r).unwrap(),
                serde_json::Value::from(r.name())
            );
        }
    }

    #[test]
    fn equation_sets_classify_conservatively() {
        let classify = |v: Option<Value>| {
            let mut p = BTreeMap::new();
            if let Some(v) = v {
                p.insert("2D Equation Set".to_owned(), v);
            }
            TwoDEquations::from_plan_parameters(&p)
        };
        let dw = || "Diffusion Wave".to_owned();
        assert_eq!(
            classify(Some(Value::Text(dw()))),
            TwoDEquations::DiffusionWave
        );
        assert_eq!(
            classify(Some(Value::Texts(vec![dw(), dw()]))),
            TwoDEquations::DiffusionWave
        );
        assert_eq!(
            classify(Some(Value::Texts(vec![dw(), "SWE-ELM".into()]))),
            TwoDEquations::ShallowWater
        );
        assert_eq!(
            classify(Some(Value::Text("SWE-EM".into()))),
            TwoDEquations::ShallowWater
        );
        assert_eq!(
            classify(Some(Value::Texts(Vec::new()))),
            TwoDEquations::ShallowWater
        );
        assert_eq!(classify(None), TwoDEquations::ShallowWater);
    }
}
