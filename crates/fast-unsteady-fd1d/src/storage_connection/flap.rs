//! Direct SA connection hydraulics with a one-way culvert flap.

use super::{PoolTransfer, Weir};
use crate::{lateral_culvert::StartupBox, libm::powf};

#[derive(Debug, Clone)]
pub(super) struct FlapCulvert {
    pub(super) barrel: StartupBox,
    pub(super) initial: f32,
    reverse_only: bool,
}

impl FlapCulvert {
    pub(super) fn new(barrel: StartupBox, reverse_only: bool, stage: [f32; 2]) -> Self {
        let initial = if reverse_only == (stage[1] > stage[0]) {
            barrel.flow(stage)
        } else {
            0.0
        };
        Self {
            barrel,
            initial,
            reverse_only,
        }
    }

    fn sample(&self, weir: &Weir, stage: [f32; 2], probe: bool) -> ([f32; 3], [f32; 2], f32) {
        let reverse = stage[1] > stage[0];
        let high = usize::from(reverse);
        let low = 1 - high;
        let head = stage[high] - weir.crest;
        let tail = stage[low] - weir.crest;
        let ratio = if head > 0.01 { tail / head } else { 0.0 };
        let crest = if head > 0.01 {
            (broad_crest_factor(ratio) * weir.coefficient) * weir.width * powf(head, 1.5)
        } else {
            0.0
        };
        // the native routine reorders the perturbed stages by head but clears the reversal
        // flag for the culvert flap check while evaluating the Jacobian.
        let (barrel, mut slopes) = if (reverse && !probe) == self.reverse_only {
            self.barrel.live_transfer(stage)
        } else {
            (if reverse { -0.0 } else { 0.0 }, [0.0; 2])
        };
        let crest_slope = (crest * 1.5) / head.max(0.001);
        slopes[high] += if reverse { -crest_slope } else { crest_slope };
        let crest = if reverse { -crest } else { crest };
        ([0.0 + crest + barrel, crest, barrel], slopes, ratio)
    }

    pub(super) fn transfer(&self, weir: &Weir, stage: [f32; 2]) -> PoolTransfer {
        let ([discharge, crest, barrel], mut slopes, ratio) = self.sample(weir, stage, false);
        if crest != 0.0 && ratio > 0.75 {
            let head = stage[0].max(stage[1]) - stage[0].min(stage[1]).max(weir.crest);
            let step = (head / 10.0).clamp(0.01, 0.25);
            for (index, slope) in slopes.iter_mut().enumerate() {
                let mut lower = stage;
                let mut upper = stage;
                lower[index] -= step;
                upper[index] += step;
                let lower = self.sample(weir, lower, true).0[0];
                let upper = self.sample(weir, upper, true).0[0];
                *slope = (upper - lower) / (step + step);
            }
        }
        PoolTransfer {
            discharge,
            slopes: slopes.map(|slope| 0.0 + slope * weir.stability),
            components: Some([crest, 0.0 + barrel, barrel]),
        }
    }
}

fn broad_crest_factor(ratio: f32) -> f32 {
    const RATIOS: [f32; 10] = [0.76, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.995, 1.0];
    const FACTORS: [f32; 10] = [1.0, 0.985, 0.96, 0.93, 0.88, 0.82, 0.72, 0.575, 0.35, 0.0];
    if ratio < RATIOS[0] {
        return 1.0;
    }
    if 1.0 - ratio <= 0.0001 {
        return 0.0;
    }
    let i = RATIOS.partition_point(|&r| r <= ratio);
    let f = (ratio - RATIOS[i - 1]) / (RATIOS[i] - RATIOS[i - 1]);
    f * (FACTORS[i] - FACTORS[i - 1]) + FACTORS[i - 1]
}
