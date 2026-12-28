//! Ogee coefficients and gate closures for the forward inline flow path.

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
    /// As for [`SluiceBroad::energy_tail`].
    pub(crate) energy_tail: bool,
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

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct CenterlineSluice {
    pub(crate) free_coefficient: f32,
    pub(crate) submerged_coefficient: f32,
    /// As for [`SluiceBroad::energy_tail`].
    pub(crate) energy_tail: bool,
}

impl CenterlineSluice {
    pub(crate) fn evaluate(
        self,
        gate: OpenAirOverflow,
        opening: f32,
        headwater: f32,
        tailwater: f32,
        tail_energy: f32,
        gravity: f32,
    ) -> RadialFlow {
        const START_SUBMERGENCE: f32 = 0.67;
        const FULL_SUBMERGENCE: f32 = 0.8;
        let head = headwater - gate.invert;
        if head <= 0.0 || opening <= 0.0 {
            return RadialFlow::default();
        }
        let fraction = (tailwater - gate.invert).max(0.0) / head;
        let gate_flow = if head > opening {
            let free = if fraction < FULL_SUBMERGENCE {
                let centerline_head = head - 0.5 * opening;
                let scale = powf(gravity + gravity, 0.5) * self.free_coefficient * gate.width;
                let discharge = if centerline_head > 0.001 {
                    scale * opening * powf(centerline_head, 0.5)
                } else {
                    0.0
                };
                RadialFlow {
                    discharge,
                    upstream_slope: (0.5 * discharge) / centerline_head,
                    ..RadialFlow::default()
                }
            } else {
                RadialFlow::default()
            };
            let submerged = if fraction > START_SUBMERGENCE {
                let stage_difference = headwater - tailwater;
                let energy_ratio = (tail_energy - gate.invert).max(0.0) / head;
                let difference = if self.energy_tail {
                    headwater - tail_energy
                } else if energy_ratio > 0.95 {
                    let weight = interpolate(0.95, 1.0, energy_ratio, 0.0, 1.0).clamp(0.0, 1.0);
                    (headwater - tail_energy) * weight + (1.0 - weight) * stage_difference
                } else {
                    stage_difference
                };
                if difference > 0.001 {
                    let discharge = self.submerged_coefficient
                        * (opening * gate.width)
                        * powf((gravity + gravity) * difference, 0.5);
                    let slope = (0.5 * discharge) / difference;
                    RadialFlow {
                        discharge,
                        upstream_slope: slope,
                        downstream_slope: -slope,
                        ..RadialFlow::default()
                    }
                } else {
                    RadialFlow::default()
                }
            } else {
                RadialFlow::default()
            };
            if free.discharge > 0.0 && submerged.discharge > 0.0 {
                let mut flow = free.blend(submerged, START_SUBMERGENCE, FULL_SUBMERGENCE, fraction);
                flow.downstream_slope = -flow.upstream_slope;
                flow
            } else if free.discharge > 0.0 {
                free
            } else {
                submerged
            }
        } else {
            RadialFlow::default()
        };
        let uses_sill = head < 1.25 * opening;
        let flow = if uses_sill {
            let ratio =
                crate::weir_submergence::blended_ratio(gate.invert, head, tailwater, tail_energy);
            let discharge = gate.coefficient
                * crate::weir_submergence::broad_crest_factor(ratio)
                * gate.width
                * powf(head, 1.5);
            let weir = RadialFlow {
                discharge,
                upstream_slope: (1.5 * discharge) / head.max(0.001),
                needs_difference: fraction > 0.75,
                ..RadialFlow::default()
            };
            if weir.discharge > 0.0 && gate_flow.discharge > 0.0 {
                weir.blend(gate_flow, 1.0, 1.25, head / opening)
            } else if weir.discharge > 0.0 {
                weir
            } else {
                gate_flow
            }
        } else {
            gate_flow
        };
        let count = gate.count as f32;
        RadialFlow {
            discharge: count * flow.discharge,
            upstream_slope: count * flow.upstream_slope,
            downstream_slope: count * flow.downstream_slope,
            needs_difference: flow.needs_difference,
        }
    }
}

/// A sluice gate (method 0) on a broad-crested spillway whose head is referenced to the gate
/// invert (Head Reference 0), qualified for free flow only.
///
/// Free flow is `Cs * sqrt(2 g) * width * opening * sqrt(head)` with the head measured from the
/// gate invert, as in the radial gate's free branch with the sluice coefficient `Cs`. The
/// evidence is Bald Eagle Loc Hav 81500, gate #1, on BaldEagle p01 and ContExp p01, p03 and
/// p04: every native row is free sluice flow, with no sill, blend or submerged row.
/// [`SluiceBroad::evaluate`] returns `None` outside that regime (a closed gate, a head below
/// 1.25 openings, or a tailwater fraction of 0.67 or more) so the solve fails with the typed
/// `structure.gate_regime_unqualified` refusal rather than extrapolating the sill, blend or
/// submerged equations. [`SluiceBroad::failed_test`] names the test that a state failed.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct SluiceBroad {
    pub(crate) free_coefficient: f32,
    /// Take [`STANDARD_GRAVITY`] in the gate law in place of the plan gravity.
    pub(crate) standard_gravity: bool,
    /// Orifice (fully submerged) coefficient of the gate group.
    pub(crate) orifice_coefficient: f32,
    /// Opt-in (`structure.inline_gate_regimes`): evaluate the closed, sill, blended and
    /// submerged regimes with [`SluiceBroad::evaluate_regimes`] instead of stopping the solve.
    pub(crate) regimes: bool,
    /// The plan's gate submergence decay exponent, a power on the sill's submergence factor.
    pub(crate) decay: f32,
    /// The submerged orifice takes its head to the tailwater energy instead of the tailwater
    /// surface (6.6 rule set).
    pub(crate) energy_tail: bool,
}

/// Qualification switch for the regime law of an opted-in broad-crested sluice: `centerline`
/// (default; the centerline sluice law with the head referenced to the gate invert) or `mesh`
/// (the 2D gate law: a `3 (HW - TW)` sluice head blended toward the orifice from a tailwater
/// fraction of 0.67 to 0.8).
pub const GATE_REGIME_LAW_ENV: &str = "FAST_UNSTEADY_GATE_REGIME_LAW";

fn mesh_regime_law() -> bool {
    static MESH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MESH.get_or_init(|| std::env::var(GATE_REGIME_LAW_ENV).as_deref() == Ok("mesh"))
}

/// Standard gravity, 9.80665 m/s^2, in ft/s^2.
pub(crate) const STANDARD_GRAVITY: f32 = (9.806_65_f64 / 0.304_8) as f32;

/// The root of twice [`STANDARD_GRAVITY`], as the gate law and the direct gate stage take it,
/// with the sum and the root in binary32. An IEEE square root is correctly rounded, so the number
/// does not depend on the platform or on the power function in use.
pub(crate) fn standard_gravity_root() -> f32 {
    (STANDARD_GRAVITY + STANDARD_GRAVITY).sqrt()
}

/// The test of the free-flow regime that a broad-crested sluice state failed first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FreeFlowTest {
    /// The opening or the head is not a number.
    NotANumber,
    /// The gate is closed (opening not above zero).
    ClosedGate,
    /// The head over the gate invert is not above 0.001 ft.
    NoHead,
    /// The head is below 1.25 openings (native uses the broad-crested sill).
    SillRegime,
    /// The tailwater fraction is 0.67 or more (native blends in the submerged equation).
    Submerged,
}

impl FreeFlowTest {
    pub(crate) fn describe(self) -> &'static str {
        match self {
            Self::NotANumber => "the opening or the head is not a number",
            Self::ClosedGate => "the gate is closed (opening not above zero)",
            Self::NoHead => "the head over the gate invert is not above 0.001 ft",
            Self::SillRegime => "the head is below 1.25 gate openings (broad-crested sill regime)",
            Self::Submerged => "the tailwater fraction is 0.67 or more (blend/submerged regime)",
        }
    }
}

impl SluiceBroad {
    /// Head, in gate openings, below which native switches to the broad-crested sill.
    const SILL_HEAD_RATIO: f32 = 1.25;
    /// Tailwater fraction at which native starts blending in the submerged equation.
    const START_SUBMERGENCE: f32 = 0.67;

    /// The first free-flow test the state fails, or `None` when it is qualified. The tests are
    /// the negation of the single conjunction the evaluation has always used (opening above
    /// zero, head above 0.001 ft, head at least 1.25 openings, tailwater fraction below 0.67),
    /// so a NaN opening or head, which fails every comparison, is never qualified.
    pub(crate) fn failed_test(
        self,
        gate: OpenAirOverflow,
        opening: f32,
        headwater: f32,
        tailwater: f32,
    ) -> Option<FreeFlowTest> {
        let head = headwater - gate.invert;
        let fraction = (tailwater - gate.invert).max(0.0) / head;
        if opening.is_nan() || head.is_nan() {
            Some(FreeFlowTest::NotANumber)
        } else if self.regimes {
            None
        } else if opening <= 0.0 {
            Some(FreeFlowTest::ClosedGate)
        } else if head <= 0.001 {
            Some(FreeFlowTest::NoHead)
        } else if head < Self::SILL_HEAD_RATIO * opening {
            Some(FreeFlowTest::SillRegime)
        } else if fraction.is_nan() || fraction >= Self::START_SUBMERGENCE {
            Some(FreeFlowTest::Submerged)
        } else {
            None
        }
    }

    pub(crate) fn evaluate(
        self,
        gate: OpenAirOverflow,
        opening: f32,
        headwater: f32,
        tailwater: f32,
        gravity: f32,
    ) -> Option<RadialFlow> {
        let head = headwater - gate.invert;
        let failed = self.failed_test(gate, opening, headwater, tailwater);
        if failed.is_some() {
            return None;
        }
        let root = if self.standard_gravity {
            standard_gravity_root()
        } else {
            powf(gravity + gravity, 0.5)
        };
        let scale = root * self.free_coefficient * gate.width;
        let q = scale * opening * powf(head, 0.5);
        let count = gate.count as f32;
        Some(RadialFlow {
            discharge: count * q,
            upstream_slope: count * ((q * 0.5) / head),
            downstream_slope: count * 0.0,
            needs_difference: false,
        })
    }

    /// Every regime of an opted-in gate (see [`Self::regimes`]): a closed gate or a head of
    /// 0.001 ft or less passes nothing; at 1.25 openings of head or more the sluice law
    /// (free, blended toward the submerged equation from a tailwater fraction of 0.67, fully
    /// submerged from 0.8); at one opening or less the broad-crested weir over the gate sill
    /// with its submergence factor; between them the weir blended into the sluice law.
    pub(crate) fn evaluate_regimes(
        self,
        gate: OpenAirOverflow,
        opening: f32,
        headwater: f32,
        tailwater: f32,
        tail_energy: f32,
        gravity: f32,
    ) -> RadialFlow {
        const START_SUBMERGENCE: f32 = 0.67;
        const FULL_SUBMERGENCE: f32 = 0.8;
        const LEAST_HEAD: f32 = 0.001;
        let head = headwater - gate.invert;
        if head.is_nan() || head <= LEAST_HEAD || opening.is_nan() || opening <= 0.0 {
            return RadialFlow::default();
        }
        let root = if self.standard_gravity {
            standard_gravity_root()
        } else {
            powf(gravity + gravity, 0.5)
        };
        let area_root = root * gate.width * opening;
        let fraction = (tailwater - gate.invert).max(0.0) / head;
        let difference = if self.energy_tail {
            headwater - tail_energy
        } else {
            headwater - tailwater
        };
        let free = || {
            // Grouped as in `evaluate`, so free flow is the same to the bit.
            let scale = root * self.free_coefficient * gate.width;
            let discharge = scale * opening * powf(head, 0.5);
            RadialFlow {
                discharge,
                upstream_slope: (0.5 * discharge) / head,
                ..RadialFlow::default()
            }
        };
        // `coefficient * area_root * sqrt(scale * difference)`, with its stage slopes.
        let submerged = |coefficient: f32, scale: f32| {
            if difference > LEAST_HEAD {
                let discharge = if self.energy_tail {
                    // The order of operations that gives the 6.6 results bitwise.
                    let twice = STANDARD_GRAVITY + STANDARD_GRAVITY;
                    let area = coefficient * gate.width * opening;
                    area * powf(twice * scale * difference, 0.5)
                } else {
                    coefficient * area_root * powf(scale * difference, 0.5)
                };
                let slope = (0.5 * discharge) / difference;
                RadialFlow {
                    discharge,
                    upstream_slope: slope,
                    downstream_slope: -slope,
                    ..RadialFlow::default()
                }
            } else {
                RadialFlow::default()
            }
        };
        let sluice = if head > opening {
            if fraction < START_SUBMERGENCE {
                free()
            } else if fraction >= FULL_SUBMERGENCE {
                submerged(self.orifice_coefficient, 1.0)
            } else {
                let partial = if mesh_regime_law() {
                    submerged(self.free_coefficient, 3.0)
                } else {
                    free()
                };
                let orifice = submerged(self.orifice_coefficient, 1.0);
                let mut flow =
                    partial.blend(orifice, START_SUBMERGENCE, FULL_SUBMERGENCE, fraction);
                flow.downstream_slope = -flow.upstream_slope;
                flow
            }
        } else {
            RadialFlow::default()
        };
        let flow = if head < 1.25 * opening {
            let ratio = if mesh_regime_law() {
                fraction
            } else {
                crate::weir_submergence::blended_ratio(gate.invert, head, tailwater, tail_energy)
            };
            let mut factor = crate::weir_submergence::broad_crest_factor(ratio);
            if self.decay != 1.0 {
                factor = powf(factor, self.decay);
            }
            let discharge = gate.coefficient * factor * gate.width * powf(head, 1.5);
            let weir = RadialFlow {
                discharge,
                upstream_slope: (1.5 * discharge) / head,
                // A drowned gate that passes nothing asks HEC-RAS 6.6 for no slopes.
                needs_difference: fraction > 0.75 && !(self.energy_tail && discharge == 0.0),
                ..RadialFlow::default()
            };
            if head > opening && sluice.discharge > 0.0 {
                weir.blend(sluice, 1.0, 1.25, head / opening)
            } else {
                weir
            }
        } else {
            sluice
        };
        let count = gate.count as f32;
        RadialFlow {
            discharge: count * flow.discharge,
            upstream_slope: count * flow.upstream_slope,
            downstream_slope: count * flow.downstream_slope,
            needs_difference: flow.needs_difference,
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
            let difference = if self.energy_tail {
                energy_difference
            } else if energy_ratio > 0.95 {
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

#[cfg(test)]
mod tests {
    use super::*;

    const GATE: OpenAirOverflow = OpenAirOverflow {
        width: 7.0,
        height: 15.0,
        invert: 590.0,
        count: 2,
        coefficient: 3.0,
    };
    const SLUICE: CenterlineSluice = CenterlineSluice {
        free_coefficient: 0.65,
        submerged_coefficient: 0.8,
        energy_tail: false,
    };
    const GRAVITY: f32 = 32.174;

    #[test]
    fn centerline_sluice_free_flow_uses_half_the_opening() {
        // First base row of the stock p15 result at RS 81454.
        let flow = SLUICE.evaluate(GATE, 2.0, 656.9987, 587.03625, 587.03625, GRAVITY);
        assert!((flow.discharge - 1186.0608).abs() < 0.002);
        assert_eq!(flow.downstream_slope, 0.0);
        assert!(!flow.needs_difference);
    }

    #[test]
    fn centerline_sluice_blends_the_free_and_submerged_equations() {
        let headwater = 650.0;
        let opening = 4.0;
        let tailwater = 634.1;
        let fraction = (tailwater - GATE.invert) / (headwater - GATE.invert);
        let free = 0.65 * (14.0 * opening) * (2.0 * GRAVITY * 58.0).sqrt();
        let submerged = 0.8 * (14.0 * opening) * (2.0 * GRAVITY * (headwater - tailwater)).sqrt();
        let expected = interpolate(0.67, 0.8, fraction, free, submerged);
        let flow = SLUICE.evaluate(GATE, opening, headwater, tailwater, tailwater, GRAVITY);
        assert!((flow.discharge - expected).abs() < 0.001);
        assert_eq!(flow.downstream_slope, -flow.upstream_slope);
        assert!(!flow.needs_difference);

        let submerged = SLUICE.evaluate(GATE, opening, headwater, 640.0, 640.0, GRAVITY);
        let expected = 0.8 * 14.0 * opening * (2.0 * GRAVITY * 10.0).sqrt();
        assert!((submerged.discharge - expected).abs() < 0.001);
    }

    #[test]
    fn centerline_sluice_uses_the_sill_below_the_gate_opening() {
        let flow = SLUICE.evaluate(GATE, 4.0, 593.0, 589.0, 589.0, GRAVITY);
        let expected = 3.0 * 14.0 * 3.0_f32.powf(1.5);
        assert!((flow.discharge - expected).abs() < 0.0001);
        assert_eq!(flow.downstream_slope, 0.0);
    }

    const BROAD: SluiceBroad = SluiceBroad {
        free_coefficient: 0.65,
        standard_gravity: false,
        orifice_coefficient: 0.8,
        regimes: false,
        decay: 1.0,
        energy_tail: false,
    };

    #[test]
    fn opted_in_regimes_match_free_flow_and_cover_the_stopped_states() {
        let regimes = SluiceBroad {
            regimes: true,
            ..BROAD
        };
        let gate = OpenAirOverflow {
            width: 7.0,
            height: 15.0,
            invert: 590.0,
            count: 2,
            coefficient: 3.0,
        };
        // Free flow is the qualified law, bit for bit.
        let free = BROAD.evaluate(gate, 4.0, 610.0, 595.0, GRAVITY).unwrap();
        let same = regimes.evaluate_regimes(gate, 4.0, 610.0, 595.0, 595.0, GRAVITY);
        assert_eq!(free.discharge.to_bits(), same.discharge.to_bits());
        // The stopped states now have a flow instead of a stop.
        assert!(BROAD.failed_test(gate, 0.0, 610.0, 595.0).is_some());
        assert_eq!(regimes.failed_test(gate, 0.0, 610.0, 595.0), None);
        let closed = regimes.evaluate_regimes(gate, 0.0, 610.0, 595.0, 595.0, GRAVITY);
        assert_eq!(closed.discharge, 0.0);
        let sill = regimes.evaluate_regimes(gate, 15.0, 600.0, 591.0, 591.0, GRAVITY);
        let weir = 2.0 * 3.0 * 7.0 * 10.0_f32.powf(1.5);
        assert!((sill.discharge - weir).abs() < 1e-2, "{}", sill.discharge);
        let drowned = regimes.evaluate_regimes(gate, 2.0, 610.0, 608.0, 608.0, GRAVITY);
        let orifice = 2.0 * 0.8 * 7.0 * 2.0 * (2.0 * GRAVITY * 2.0).sqrt();
        assert!(
            (drowned.discharge - orifice).abs() < 1e-2,
            "{}",
            drowned.discharge
        );
        assert!(drowned.downstream_slope < 0.0);
    }

    #[test]
    fn a_6_6_broad_sluice_uses_the_tail_energy_and_the_plan_exponent() {
        let gate = OpenAirOverflow {
            width: 7.0,
            height: 15.0,
            invert: 590.0,
            count: 1,
            coefficient: 3.0,
        };
        let legacy = SluiceBroad {
            regimes: true,
            energy_tail: true,
            ..BROAD
        };
        // The submerged orifice loses its head to the tailwater energy, not to its surface.
        let flow = legacy.evaluate_regimes(gate, 2.0, 610.0, 607.0, 608.0, GRAVITY);
        let orifice = 0.8 * 7.0 * 2.0 * (2.0 * GRAVITY * 2.0).sqrt();
        assert!((flow.discharge - orifice).abs() < 1e-2);
        // The exponent is a power on the submergence factor of the sill.
        let decayed = SluiceBroad {
            decay: 3.0,
            ..legacy
        };
        let sill =
            |law: SluiceBroad| law.evaluate_regimes(gate, 15.0, 600.0, 599.0, 599.0, GRAVITY);
        let free = 3.0 * 7.0 * 10.0_f32.powf(1.5);
        let factor = sill(legacy).discharge / free;
        assert!(0.0 < factor && factor < 1.0);
        assert!((sill(decayed).discharge / free - factor.powi(3)).abs() < 1e-5);
        // A drowned gate that passes nothing asks for no slopes.
        let drowned = legacy.evaluate_regimes(gate, 15.0, 600.0, 600.0, 600.0, GRAVITY);
        assert_eq!(drowned.discharge, 0.0);
        assert!(!drowned.needs_difference);
    }

    #[test]
    fn standard_gravity_or_a_plan_gravity_of_32_17405_gives_the_retained_gate_flow() {
        // Initial row of the retained BaldEagle p01 result at RS 81500. The gate law takes the
        // upstream energy; the stored gate flow is 1999.882080078125 cfs.
        let energy = f32::from_bits(0x4418_b658);
        let flow = |sluice: SluiceBroad, gravity: f32| {
            sluice
                .evaluate(GATE, 6.0, energy, 589.369, gravity)
                .expect("free flow is inside the qualified regime")
                .discharge
        };
        let standard = SluiceBroad {
            standard_gravity: true,
            ..BROAD
        };
        assert_eq!(flow(standard, GRAVITY), 1_999.882_1);
        assert_eq!(flow(BROAD, 32.174_05), 1_999.882_1);
        assert_eq!(flow(BROAD, GRAVITY), 1_999.880_6);
    }

    #[test]
    fn the_root_of_twice_standard_gravity_is_fixed_to_the_bit() {
        // The function the gate law and the direct gate stage call.
        assert_eq!(standard_gravity_root().to_bits(), 0x4100_58fe);
    }

    #[test]
    fn at_a_gravity_of_32_17405_standard_gravity_changes_nothing() {
        assert_eq!(STANDARD_GRAVITY.to_bits(), 32.174_05_f32.to_bits());
        let standard = SluiceBroad {
            standard_gravity: true,
            ..BROAD
        };
        let headwater = f32::from_bits(0x4418_b5b8);
        for (opening, head) in [(6.0, headwater), (2.0, 600.0), (4.5, 612.25)] {
            let flow = |sluice: SluiceBroad| {
                sluice
                    .evaluate(GATE, opening, head, 589.369, 32.174_05)
                    .expect("free flow is inside the qualified regime")
                    .discharge
                    .to_bits()
            };
            assert_eq!(flow(standard), flow(BROAD), "opening {opening}");
        }
    }

    #[test]
    fn broad_sluice_free_flow_is_referenced_to_the_invert() {
        // First base row of the native BaldEagle p01 result at RS 81500 (opening 6 ft).
        let headwater = 610.83936;
        let flow = BROAD
            .evaluate(GATE, 6.0, headwater, 589.369, GRAVITY)
            .expect("free flow is inside the qualified regime");
        let head = headwater - GATE.invert;
        let expected = 14.0 * 0.65 * 6.0 * (2.0 * GRAVITY * head).sqrt();
        assert!((flow.discharge - expected).abs() < 0.01);
        assert!((flow.upstream_slope - 0.5 * flow.discharge / head).abs() < 0.01);
        assert_eq!(flow.downstream_slope, 0.0);
        assert!(!flow.needs_difference);
    }

    #[test]
    fn broad_sluice_is_qualified_down_to_the_sill_and_submergence_limits() {
        // A head of exactly 1.25 openings and a tailwater fraction just under 0.67 are the
        // edges of the evidenced free regime.
        assert!(BROAD.evaluate(GATE, 6.0, 597.5, 589.0, GRAVITY).is_some());
        assert!(BROAD.evaluate(GATE, 4.0, 650.0, 629.6, GRAVITY).is_some());
    }

    #[test]
    fn broad_sluice_refuses_every_regime_outside_the_free_flow_evidence() {
        // Closed or negative openings.
        assert!(BROAD.evaluate(GATE, 0.0, 650.0, 589.0, GRAVITY).is_none());
        assert!(BROAD.evaluate(GATE, -1.0, 650.0, 589.0, GRAVITY).is_none());
        // Head below 1.25 openings (the sill regime) or below the invert.
        assert!(BROAD.evaluate(GATE, 4.0, 593.0, 589.0, GRAVITY).is_none());
        assert!(BROAD.evaluate(GATE, 6.0, 597.49, 589.0, GRAVITY).is_none());
        assert!(BROAD.evaluate(GATE, 4.0, 585.0, 580.0, GRAVITY).is_none());
        // Tailwater fraction of 0.67 or more (the blended and submerged regimes).
        assert!(BROAD.evaluate(GATE, 4.0, 650.0, 634.1, GRAVITY).is_none());
        assert!(BROAD.evaluate(GATE, 4.0, 650.0, 640.0, GRAVITY).is_none());
        // Non-finite inputs never pass as free flow.
        assert!(
            BROAD
                .evaluate(GATE, f32::NAN, 650.0, 589.0, GRAVITY)
                .is_none()
        );
        assert!(
            BROAD
                .evaluate(GATE, 4.0, f32::NAN, 589.0, GRAVITY)
                .is_none()
        );
    }

    fn failed(opening: f32, headwater: f32, tailwater: f32) -> Option<FreeFlowTest> {
        BROAD.failed_test(GATE, opening, headwater, tailwater)
    }

    #[test]
    fn broad_sluice_names_the_free_flow_test_a_state_fails() {
        // The gate invert is 590 ft. A qualified state fails no test.
        assert_eq!(failed(6.0, 610.83936, 589.369), None);
        assert_eq!(failed(0.0, 650.0, 589.0), Some(FreeFlowTest::ClosedGate));
        assert_eq!(failed(4.0, 585.0, 580.0), Some(FreeFlowTest::NoHead));
        assert_eq!(failed(4.0, 593.0, 589.0), Some(FreeFlowTest::SillRegime));
        assert_eq!(failed(4.0, 650.0, 640.0), Some(FreeFlowTest::Submerged));
        assert_eq!(
            failed(f32::NAN, 650.0, 589.0),
            Some(FreeFlowTest::NotANumber)
        );
        assert_eq!(failed(4.0, f32::NAN, 589.0), Some(FreeFlowTest::NotANumber));
        // Evaluation and classification agree on every state above.
        for (opening, headwater, tailwater) in [
            (6.0, 610.83936, 589.369),
            (0.0, 650.0, 589.0),
            (4.0, 585.0, 580.0),
            (4.0, 593.0, 589.0),
            (4.0, 650.0, 640.0),
        ] {
            let qualified = BROAD
                .evaluate(GATE, opening, headwater, tailwater, GRAVITY)
                .is_some();
            assert_eq!(qualified, failed(opening, headwater, tailwater).is_none());
        }
    }
}
