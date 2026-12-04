//! Ogee coefficient and radial-gate closure for the forward inline flow path.

use crate::libm::powf;
use crate::structure_inline::OpenAirOverflow;

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct Ogee {
    pub(crate) design_head: f32,
}

fn interpolate(xl: f32, xr: f32, x: f32, yl: f32, yr: f32) -> f32 {
    (yr - yl) * (xr - x) / (xl - xr) + yr
}

impl Ogee {
    pub(crate) fn correction(self, head: f32) -> f32 {
        const HEAD: [f32; 8] = [0.0, 0.04, 0.16, 0.31, 0.61, 1.0, 1.35, 1.6];
        const COEFFICIENT: [f32; 8] = [0.785, 0.8, 0.84, 0.88, 0.94, 1.0, 1.04, 1.07];
        let ratio = head / self.design_head;
        let i = HEAD
            .partition_point(|&v| v <= ratio)
            .clamp(1, HEAD.len() - 1);
        interpolate(
            HEAD[i - 1],
            HEAD[i],
            ratio.min(1.6),
            COEFFICIENT[i - 1],
            COEFFICIENT[i],
        )
    }

    pub(crate) fn submergence(
        self,
        crest: f32,
        head: f32,
        headwater: f32,
        tailwater: f32,
        tail_energy: f32,
    ) -> (f32, f32) {
        const HEAD: [f32; 8] = [0.0, 0.052, 0.086, 0.23, 0.34, 0.495, 0.705, 0.85];
        const LOSS: [f32; 8] = [100.0, 60.0, 40.0, 10.0, 6.0, 3.0, 1.0, 0.0];
        let energy_ratio = ((tail_energy - crest) / head).min(1.0);
        let mut ratio = ((tailwater - crest) / head).min(1.0);
        let relative_head = if energy_ratio > 0.95 {
            for threshold in [0.95, 0.97, 0.99] {
                if energy_ratio > threshold {
                    ratio = interpolate(threshold, 1.0, energy_ratio, ratio, energy_ratio);
                }
            }
            1.0 - ratio
        } else {
            (headwater - tailwater) / head
        };
        let x = relative_head.clamp(0.0001, 0.85);
        let i = HEAD.partition_point(|&v| v <= x).min(HEAD.len() - 1);
        let frac = (x - HEAD[i - 1]) / (HEAD[i] - HEAD[i - 1]);
        let loss = LOSS[i - 1] - frac * (LOSS[i - 1] - LOSS[i]);
        ((100.0 - loss) * 0.01, ratio.clamp(0.0, 1.0))
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct RadialGate {
    pub(crate) radial: f32,
    pub(crate) orifice: f32,
    pub(crate) sill: Ogee,
    pub(crate) exponents: Option<RadialExponents>,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct RadialExponents {
    pub(crate) trunnion_height: f32,
    pub(crate) trunnion: f32,
    pub(crate) opening: f32,
    pub(crate) head: f32,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RadialFlow {
    pub(crate) discharge: f32,
    pub(crate) upstream_slope: f32,
    pub(crate) downstream_slope: f32,
    pub(crate) needs_difference: bool,
}

impl RadialFlow {
    fn blend(self, other: Self, left: f32, right: f32, x: f32) -> Self {
        let blend = |a, b| interpolate(left, right, x, a, b);
        Self {
            discharge: blend(self.discharge, other.discharge),
            upstream_slope: blend(self.upstream_slope, other.upstream_slope),
            downstream_slope: blend(self.downstream_slope, other.downstream_slope),
            needs_difference: self.needs_difference || other.needs_difference,
        }
    }
}

impl RadialGate {
    pub(crate) fn evaluate(
        self,
        gate: OpenAirOverflow,
        opening: f32,
        headwater: f32,
        tailwater: f32,
        tail_energy: f32,
        gravity: f32,
    ) -> RadialFlow {
        let head = headwater - gate.invert;
        if head <= 0.0 || opening <= 0.0 {
            return RadialFlow::default();
        }
        let fraction = (tailwater - gate.invert).max(0.0) / head;
        let head_difference = headwater - tailwater;
        let energy_difference = headwater - tail_energy;
        let mut free = RadialFlow::default();
        if head > opening && fraction < 0.8 {
            let exponent = self.exponents.map_or(0.5, |powers| powers.head);
            let (radial_head, factor) = if fraction < 0.67 {
                (head, 1.0)
            } else {
                let effective = if energy_difference < 0.1 {
                    interpolate(
                        0.1,
                        0.0,
                        energy_difference,
                        head_difference,
                        energy_difference,
                    )
                } else {
                    head_difference
                };
                (effective, powf(3.0, exponent))
            };
            if radial_head > 0.001 {
                let scale = factor * powf(gravity + gravity, 0.5) * self.radial * gate.width;
                let q = if let Some(powers) = self.exponents {
                    scale
                        * powf(powers.trunnion_height, powers.trunnion)
                        * powf(opening, powers.opening)
                        * powf(radial_head, powers.head)
                } else {
                    scale * opening * powf(radial_head, 0.5)
                };
                free = RadialFlow {
                    discharge: q,
                    upstream_slope: (q * exponent) / radial_head,
                    downstream_slope: 0.0,
                    needs_difference: false,
                };
            }
        }
        let mut submerged = RadialFlow::default();
        if head > opening && fraction > 0.67 {
            let energy_ratio = (tail_energy - gate.invert).max(0.0) / head;
            let difference = if energy_ratio > 0.95 {
                let weight = interpolate(0.95, 1.0, energy_ratio, 0.0, 1.0).clamp(0.0, 1.0);
                energy_difference * weight + (1.0 - weight) * head_difference
            } else {
                head_difference
            };
            if difference > 0.001 {
                let q = self.orifice
                    * (gate.width * opening)
                    * powf((gravity + gravity) * difference, 0.5);
                let derivative = (q * 0.5) / difference;
                submerged = RadialFlow {
                    discharge: q,
                    upstream_slope: derivative,
                    downstream_slope: -derivative,
                    needs_difference: false,
                };
            }
        }
        let gate_flow = if free.discharge > 0.0 && submerged.discharge > 0.0 {
            let mut result = free.blend(submerged, 0.67, 0.8, fraction);
            result.downstream_slope = -result.upstream_slope;
            result
        } else if free.discharge > 0.0 {
            free
        } else {
            submerged
        };
        let uses_sill = head < 1.25 * opening;
        let flow = if uses_sill {
            let (reduction, _) =
                self.sill
                    .submergence(gate.invert, head, headwater, tailwater, tail_energy);
            let q = gate.coefficient
                * reduction
                * self.sill.correction(head)
                * gate.width
                * powf(head, 1.5);
            let weir = RadialFlow {
                discharge: q,
                upstream_slope: (q * 1.5) / head.max(0.001),
                downstream_slope: 0.0,
                needs_difference: false,
            };
            if q > 0.0 && gate_flow.discharge > 0.0 {
                weir.blend(gate_flow, 1.0, 1.25, head / opening)
            } else if q > 0.0 {
                weir
            } else {
                gate_flow
            }
        } else {
            gate_flow
        };
        let n = gate.count as f32;
        RadialFlow {
            discharge: n * flow.discharge,
            upstream_slope: n * flow.upstream_slope,
            downstream_slope: n * flow.downstream_slope,
            needs_difference: uses_sill && fraction > 0.75 && flow.discharge > 0.0,
        }
    }
}
