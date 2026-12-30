//! Admission of the SWE-LIA (local inertia approximation) equation set.
//!
//! One standalone area runs on the SWE-ELM engine without the advection term
//! ([`crate::swe_elm::local_inertia`]). Each graded form has a switch here; a form whose switch is
//! off, or that no HEC-RAS result covers, is refused under `plan.2d_equation_set` with that key's
//! gate, so `--allow-unqualified-feature plan.2d_equation_set` runs it for qualification. A plan
//! outside the engine's form gets the same key without a gate.

use super::admission::Gate;
use super::{
    AREAS, QualifiedAdmission, Refusal, STORAGE, STRUCTURES, area_infiltration,
    calibration_regions, has_2d_normal_depth_line, has_gridded_rain, refusal, refusal_gated, rows,
    texts,
};
use crate::adaptive::NativeCourantControls;
use crate::additional_outputs::AdditionalOutputs;
use crate::swe_elm::{CoriolisSetting, SWE_LIA, coriolis_setting};
use fast_unsteady_bundle::{Bundle, hdf::Value, ruleset::RuleSet};

/// Default admission of each graded SWE-LIA form.
pub mod admitted {
    /// Fixed steps without rainfall: L2 at 20 s (0.0052 ft) and at 1 min (water surface and flow
    /// bitwise).
    pub const FIXED: bool = true;
    /// Courant-controlled steps without rainfall: L2 with two sets of Courant bounds (0.00018 ft).
    pub const COURANT: bool = true;
    /// Gridded rainfall on fixed steps: L2 (0.0052 ft).
    pub const RAIN: bool = true;
    /// Gridded rainfall with Courant-controlled steps: L2 (0.0039 ft).
    pub const RAIN_COURANT: bool = true;
    /// The Coriolis term beside an admitted form. Off: its flows are outside L2.
    pub const CORIOLIS: bool = false;
    /// The additional 2D outputs on fixed steps without rainfall: L2 (0.0052 ft, `Face Flow`
    /// within 2.43 cfs, `Face Water Surface` within 0.0099 ft). The other steps and rainfall
    /// have no HEC-RAS result with them and keep the opt-in.
    pub const ADDITIONAL_OUTPUTS_FIXED: bool = true;
}

/// The plan scope of the default SWE-LIA forms.
pub const QUALIFIED_FORM: &str = "qualified only on HEC-RAS 7.0 2D-only SWE-LIA plans with one 2D area, flow and stage boundaries, no structures, no storage areas, no infiltration, no Coriolis and the standard outputs (the additional 2D outputs on fixed steps without rainfall only)";

/// Qualification evidence behind the [`admitted`] switches.
pub const EVIDENCE: &str =
    "Chippewa_2D p02 with SWE-LIA, L2 against HEC-RAS 7.0.2 (docs/known-gaps.md)";

/// What the admission reads of a plan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Form {
    /// The first condition the engine does not run, if any.
    unsupported: Option<&'static str>,
    normal_depth: bool,
    rain: bool,
    courant: bool,
    coriolis: bool,
    additional_outputs: bool,
}

impl Form {
    /// The [`admitted`] switch of the form's step and rain combination, and its name.
    fn switch(self) -> (bool, &'static str) {
        match (self.rain, self.courant) {
            (false, false) => (admitted::FIXED, "LIA_FIXED"),
            (false, true) => (admitted::COURANT, "LIA_COURANT"),
            (true, false) => (admitted::RAIN, "LIA_RAIN"),
            (true, true) => (admitted::RAIN_COURANT, "LIA_RAIN_COURANT"),
        }
    }

    /// The refusal of the form, or `None` when its switches admit it.
    fn refusal(self) -> Option<Refusal> {
        let gate = Gate::CoupledSweElm;
        if let Some(what) = self.unsupported {
            return Some(refusal(
                gate.name(),
                format!("2D Equation Set = {SWE_LIA} {what}"),
                "P4b",
            ));
        }
        let gap = if self.normal_depth {
            "with a normal-depth boundary"
        } else if !self.switch().0 {
            match (self.rain, self.courant) {
                (false, false) => "on fixed steps",
                (false, true) => "with Courant stepping",
                (true, false) => "with gridded rainfall on fixed steps",
                (true, true) => "with gridded rainfall and Courant stepping",
            }
        } else if self.coriolis && !admitted::CORIOLIS {
            "with the Coriolis term"
        } else if self.additional_outputs
            && (self.rain || self.courant || !admitted::ADDITIONAL_OUTPUTS_FIXED)
        {
            "with HDF Additional Output Variables beside rainfall or Courant stepping"
        } else {
            return None;
        };
        Some(refusal_gated(
            gate.name(),
            format!("2D Equation Set = {SWE_LIA} {gap} is not qualified"),
            "P4b",
            gate,
        ))
    }
}

fn form(bundle: &Bundle) -> Result<Form, String> {
    let parameters = &bundle.summary.plan_parameters;
    let courant = NativeCourantControls::read(&bundle.h5)?.is_some();
    let reference = bundle.h5.exists("Geometry/Reference Lines/Attributes")?
        || bundle.h5.exists("Geometry/Reference Points/Attributes")?;
    let unsupported = if bundle.summary.ruleset != Some(RuleSet::Hecras70) {
        Some("outside the HEC-RAS 7.0 rule set")
    } else if parameters.get("2D Only").and_then(Value::as_text) != Some("True") {
        Some("with 1D elements")
    } else if rows(bundle, AREAS)? != 1 {
        Some("with more than one 2D flow area")
    } else if rows(bundle, STRUCTURES)? != 0 {
        Some("with structures")
    } else if rows(bundle, STORAGE)? != 0 {
        Some("with storage areas")
    } else if area_infiltration(&bundle.h5)?
        .iter()
        .any(|a| a.layer.is_some())
    {
        Some("with an infiltration layer")
    } else if calibration_regions(bundle)? != 0 {
        Some("with land-cover calibration regions")
    } else if courant && reference {
        Some("with reference lines or points under Courant stepping")
    } else {
        None
    };
    Ok(Form {
        unsupported,
        normal_depth: has_2d_normal_depth_line(&bundle.h5)?,
        rain: has_gridded_rain(bundle)?,
        courant,
        coriolis: !matches!(coriolis_setting(parameters), CoriolisSetting::Off),
        additional_outputs: AdditionalOutputs::requested(parameters).any(),
    })
}

/// Whether every 2D area of the plan uses SWE-LIA.
pub(crate) fn selected(bundle: &Bundle) -> bool {
    let sets = texts(bundle.summary.plan_parameters.get("2D Equation Set"));
    !sets.is_empty() && sets.iter().all(|set| set == SWE_LIA)
}

/// The refusal of a SWE-LIA plan, or `None` when its form is admitted by default.
pub(crate) fn refusal_of(bundle: &Bundle) -> Result<Option<Refusal>, String> {
    Ok(form(bundle)?.refusal())
}

/// The default admission a SWE-LIA plan received, if any.
pub(crate) fn admission(bundle: &Bundle) -> Result<Option<QualifiedAdmission>, String> {
    let form = form(bundle)?;
    Ok(form.refusal().is_none().then(|| QualifiedAdmission {
        rule_set: "HEC-RAS 7.0",
        switch: form.switch().1,
        form: QUALIFIED_FORM,
        evidence: EVIDENCE,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEPS: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

    fn form(rain: bool, courant: bool) -> Form {
        Form {
            rain,
            courant,
            ..Form::default()
        }
    }

    /// The four graded step and rain combinations run without an opt-in.
    #[test]
    fn the_graded_forms_are_admitted() {
        for (rain, courant) in STEPS {
            let form = form(rain, courant);
            assert!(form.switch().0, "rain {rain} courant {courant}");
            assert_eq!(form.refusal(), None, "rain {rain} courant {courant}");
        }
    }

    /// A form outside L2, or that no HEC-RAS result covers, needs the opt-in whatever the steps.
    #[test]
    fn the_other_forms_need_the_opt_in() {
        for (rain, courant) in STEPS {
            let base = form(rain, courant);
            for (form, named) in [
                (
                    Form {
                        normal_depth: true,
                        ..base
                    },
                    "normal-depth",
                ),
                (
                    Form {
                        coriolis: true,
                        ..base
                    },
                    "Coriolis",
                ),
                (
                    Form {
                        additional_outputs: true,
                        ..base
                    },
                    "Additional Output",
                ),
            ] {
                if form.additional_outputs && !rain && !courant {
                    // The one graded form of the additional outputs.
                    assert_eq!(form.refusal(), None);
                    continue;
                }
                let found = form.refusal().expect(named);
                assert_eq!(found.key, "plan.2d_equation_set");
                assert_eq!(found.gate, Some(Gate::CoupledSweElm));
                assert!(found.detail.contains(named), "{}", found.detail);
            }
        }
    }

    /// A form the engine does not run keeps a refusal that no opt-in waives.
    #[test]
    fn an_unsupported_form_carries_no_gate() {
        let found = Form {
            unsupported: Some("with structures"),
            ..form(false, true)
        }
        .refusal()
        .expect("unsupported");
        assert_eq!(found.key, "plan.2d_equation_set");
        assert_eq!(found.gate, None);
        assert_eq!(found.detail, "2D Equation Set = SWE-LIA with structures");
    }

    #[test]
    fn the_provenance_names_the_equation_set() {
        assert!(QUALIFIED_FORM.contains(SWE_LIA) && EVIDENCE.contains(SWE_LIA));
    }
}
