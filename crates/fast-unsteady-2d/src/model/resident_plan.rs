//! Diffusion-wave plan checks shared by the resident driver and CPU-only solver matrices.

use super::Model;
use crate::assumed_rules::AssumedRules;
use crate::boundary::BoundaryKind;

impl Model {
    /// Why `solve` refuses this plan on the resident backend for its form, whichever device path
    /// it takes and whatever the build, the environment and the card are. `capabilities` asks the
    /// same question of the model it routed (`route::planned_resident_refusal`).
    pub(crate) fn resident_plan_refusal(&self) -> Option<String> {
        if self.needs_device_areas() {
            self.device_areas_form_refusal()
        } else {
            self.resident_form_refusal(self.native_courant.is_some())
        }
        .map(|reason| resident_refusal_text(&reason))
    }

    /// Whether a flow line takes water out of a mesh that gets rain.
    fn withdraws_under_rain(&self) -> bool {
        self.precipitation.is_some()
            && self.boundaries.iter().flatten().any(|line| {
                matches!(&line.kind, BoundaryKind::Flow { series, .. }
                    if series.has_negative_ordinate())
            })
    }

    pub(super) fn resident_form_refusal(&self, courant: bool) -> Option<String> {
        let rules_ok = if courant {
            courant_vram_rules_supported(self.rules)
        } else {
            fixed_step_vram_rules_supported(self.rules)
        };
        first_failing([
            (
                self.internal_lines.iter().any(|lines| !lines.is_empty()),
                "an internal boundary-condition line",
            ),
            (self.geometry.areas.len() != 1, "more than one 2D area"),
            (self.evapotranspiration.is_some(), "evapotranspiration"),
            (
                // The device limits a withdrawal by the stored water and the inflow of the step
                // before ([`FaceForcing::limit_withdrawals`] also counts the rain of the step).
                self.withdraws_under_rain(),
                "a flow line that withdraws water under rain",
            ),
            (self.pool_connection.is_some(), "a storage-area connection"),
            (!self.mesh_links.is_empty(), "a two-mesh (2D to 2D) link"),
            (!self.bridges.is_empty(), "a bridge"),
            (
                courant != self.native_courant.is_some(),
                "the plan's time-step control is not this driver's",
            ),
            (
                self.corrections.face_courant_record,
                "the face Courant record correction",
            ),
            (
                // The device's largest Courant number takes in the faces of a weir equation, which
                // HEC-RAS leaves out (`FaceForcing::weir_faces`): the steps would be cut too soon.
                courant && (self.same_mesh_links.iter()).any(|link| link.has_equation_overflow()),
                "overflow by the weir equation under Courant stepping",
            ),
            (
                !rules_ok,
                "an assumed rule that changes the device arithmetic (only the Courant ladder \
                 switches are honoured, and on a fixed step they act nowhere)",
            ),
            (
                self.areas[0].step.native_partial_structure_seeds,
                "local-grid structure seeds",
            ),
        ])
    }

    /// Keep the fast, output-only readback path for plain plans. Features requiring
    /// accepted stages or host accounting at each step use the same area sessions
    /// as inter-area links. No plan state is advanced during selection.
    pub(crate) fn needs_device_areas(&self) -> bool {
        self.geometry.areas.len() > 1
            || self.bridge_trial
            || !self.bridges.is_empty()
            || self.pool_connection.is_some()
            || !self.mesh_links.is_empty()
            || self.internal_lines.iter().any(|lines| !lines.is_empty())
            || self.evapotranspiration.is_some()
            || self.corrections.face_courant_record
            // The resident drivers do both as well; only same-mesh plans, which no other device
            // path steps, take them there.
            || (self.same_mesh_links.is_empty()
                && (self.additional.needs_host_dw()
                    || (self.native_courant.is_some()
                        && self.areas.iter().any(|a| a.step.native_iteration_cap))))
            || self.rules.rain_sum_order
    }

    pub(super) fn device_areas_form_refusal(&self) -> Option<String> {
        first_failing([
            (
                !self.same_mesh_links.is_empty(),
                "a same-mesh connection with host-managed area steps",
            ),
            (self.rules.rain_last, "rain after boundary terms"),
            (
                // The device limits a withdrawal by the stored water and the inflow of the step
                // before ([`FaceForcing::limit_withdrawals`] also counts the rain of the step).
                self.withdraws_under_rain(),
                "a flow line that withdraws water under rain",
            ),
            (
                !fixed_step_vram_rules_supported(self.rules),
                "an assumed rule that changes the device arithmetic",
            ),
            (
                self.areas
                    .iter()
                    .any(|setup| setup.step.native_partial_structure_seeds),
                "local-grid structure seeds",
            ),
        ])
    }
}

/// Whether the VRAM-resident Courant loop runs under these assumption switches. The ladder
/// edge rules act only in the host step controller, which this loop shares with the host
/// driver; every other rule changes arithmetic the device engine does not carry.
pub(super) fn courant_vram_rules_supported(rules: AssumedRules) -> bool {
    AssumedRules {
        ladder_edges: false,
        ..rules
    }
    .on()
    .is_empty()
}

/// Whether the fixed-step resident loop runs under these assumption switches. The three Courant
/// switches (face velocity, step from hours, ladder edges) act only on the Courant clock, so on
/// a fixed step they change nothing, on the host or on the device; the two rain switches change
/// arithmetic the device engine does not carry.
pub(super) fn fixed_step_vram_rules_supported(rules: AssumedRules) -> bool {
    AssumedRules {
        courant_velocity: false,
        step_from_hours: false,
        ladder_edges: false,
        ..rules
    }
    .on()
    .is_empty()
}

pub(super) fn resident_refusal_text(reason: &str) -> String {
    format!("the plan does not qualify for the VRAM-resident diffusion-wave path: {reason}")
}

pub(super) fn first_failing<const N: usize>(checks: [(bool, &str); N]) -> Option<String> {
    checks
        .into_iter()
        .find(|(fails, _)| *fails)
        .map(|(_, reason)| reason.to_owned())
}
