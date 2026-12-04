//! Free-overflow controls for an inline structure. Stages, lengths and flows are in
//! US customary units. The caller must select another closure for submerged flow.

use crate::libm::powf;

/// A single gate group with identical openings.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct OpenAirOverflow {
    pub width: f32,
    pub height: f32,
    pub invert: f32,
    pub count: u32,
    pub coefficient: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct GateFlow {
    pub discharge: f32,
    pub upstream_slope: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub(crate) enum SharpCrestCoefficient {
    Specified,
    Rehbock { design_height: f32 },
    KindsvaterCarter { design_height: f32 },
}

impl SharpCrestCoefficient {
    fn coefficient(self, specified: f32, head: f32) -> f32 {
        match self {
            Self::Specified => specified,
            Self::Rehbock { design_height } => 0.428 * (head / design_height) + 3.27,
            // The preprocessor's method 8 corresponds to native ninth contraction option.
            Self::KindsvaterCarter { design_height } => {
                (0.589 - 0.0018 * (head / design_height)) * 5.35
            }
        }
    }
}

/// Free sluice and overflow transition for a closed-top gate with downstream water below
/// its sill. The slope follows the native interpolation of the two discharge sensitivities.
pub(crate) fn closed_top_free_flow(
    gate: OpenAirOverflow,
    opening: f32,
    energy: f32,
    sill: f32,
    sluice_coefficient: f32,
    gravity: f32,
) -> GateFlow {
    let h = energy - sill;
    if h <= 0.0 || opening <= 0.0 {
        return GateFlow {
            discharge: 0.0,
            upstream_slope: 0.0,
        };
    }
    let weir = || {
        let q = (gate.coefficient * gate.width) * powf(h, 1.5);
        (q, (q * 1.5) / h.max(0.001))
    };
    let sluice = || {
        let q =
            powf(gravity + gravity, 0.5) * sluice_coefficient * gate.width * opening * powf(h, 0.5);
        (q, (q * 0.5) / h)
    };
    let (q, z) = if h <= opening {
        weir()
    } else if h >= 1.25 * opening {
        sluice()
    } else {
        let (qw, zw) = weir();
        let (qs, zs) = sluice();
        let ratio = h / opening;
        let blend = |w, s| (s - w) * (1.25 - ratio) / (1.0 - 1.25) + s;
        (blend(qw, qs), blend(zw, zs))
    };
    GateFlow {
        discharge: gate.count as f32 * q,
        upstream_slope: gate.count as f32 * z,
    }
}

impl OpenAirOverflow {
    /// Discharge and stage coefficient for forward free flow over an open-air gate.
    /// The headwater argument is the upstream energy elevation.
    pub fn free_flow(self, opening: f32, headwater: f32) -> GateFlow {
        self.free_flow_with(opening, headwater, SharpCrestCoefficient::Specified)
    }

    pub(crate) fn free_flow_with(
        self,
        opening: f32,
        headwater: f32,
        method: SharpCrestCoefficient,
    ) -> GateFlow {
        let crest = (self.invert + self.height) - opening;
        let head = headwater - crest;
        if head <= 0.0 {
            return GateFlow {
                discharge: 0.0,
                upstream_slope: 0.0,
            };
        }
        let coefficient = method.coefficient(self.coefficient, head);
        let per_gate = coefficient * self.width * powf(head, 1.5);
        let slope = (per_gate * 1.5) / head.max(0.001);
        GateFlow {
            discharge: self.count as f32 * per_gate,
            upstream_slope: self.count as f32 * slope,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_open_air_gate_can_pass_overflow() {
        // Win 7.0.2 first unsteady the native routine evaluation on the stock Overflow p01 plan.
        let gate = OpenAirOverflow {
            width: 6.0,
            height: 6.0,
            invert: 89.0,
            count: 2,
            coefficient: 3.2,
        };
        let event = gate.free_flow(0.0, 95.328_22);
        assert_eq!(event.discharge.to_bits(), 7.220_577_7_f32.to_bits());
        assert_eq!(event.upstream_slope.to_bits(), 32.999_15_f32.to_bits());
        assert_eq!(gate.free_flow(0.0, 95.0).discharge, 0.0);
    }
}
