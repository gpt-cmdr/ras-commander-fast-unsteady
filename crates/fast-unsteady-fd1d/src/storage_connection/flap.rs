//! SA connection hydraulics solved without a rating table: a culvert with or without a flap.

use super::{PoolTransfer, Weir};
use crate::{
    Refusal,
    lateral_culvert::{ConnectionCulvertGroup, StartupBox},
    libm::powf,
};
use fast_unsteady_bundle::hdf::H5;

#[derive(Debug, Clone)]
enum Barrels {
    One(StartupBox),
    /// Identical barrels without a flap gate. They may slope.
    Open(ConnectionCulvertGroup),
}

#[derive(Debug, Clone)]
pub(super) struct FlapCulvert {
    barrels: Barrels,
    pub(super) initial: f32,
    /// The one direction a flap gate leaves open.
    reverse_only: Option<bool>,
}

impl FlapCulvert {
    pub(super) fn new(barrel: StartupBox, reverse_only: bool, stage: [f32; 2]) -> Self {
        let initial = if reverse_only == (stage[1] > stage[0]) {
            barrel.flow(stage)
        } else {
            0.0
        };
        Self {
            barrels: Barrels::One(barrel),
            initial,
            reverse_only: Some(reverse_only),
        }
    }

    /// The one culvert group of connection `structure`, which has no flap gate.
    pub(super) fn open(
        h: &H5,
        structure: usize,
        gravity: f32,
        stage: [f32; 2],
    ) -> Result<Self, Refusal> {
        let mut groups = ConnectionCulvertGroup::read_all(h, structure, gravity)?;
        let (Some(group), true) = (groups.pop(), groups.is_empty()) else {
            return Err(Refusal::unsupported(
                "structure.storage_culvert_geometry",
                "requires one culvert group in a pool connection without a rating table",
                "P2",
            ));
        };
        Ok(Self::without_flap(group, stage))
    }

    pub(super) fn without_flap(group: ConnectionCulvertGroup, stage: [f32; 2]) -> Self {
        let mut culvert = Self {
            barrels: Barrels::Open(group),
            initial: 0.0,
            reverse_only: None,
        };
        culvert.initial = culvert.barrel_flow(stage).0;
        culvert
    }

    pub(super) fn name(&self) -> &str {
        match &self.barrels {
            Barrels::One(barrel) => &barrel.name,
            Barrels::Open(group) => &group.name,
        }
    }

    fn barrel_flow(&self, stage: [f32; 2]) -> (f32, [f32; 2]) {
        match &self.barrels {
            Barrels::One(barrel) => barrel.live_transfer(stage),
            Barrels::Open(group) => {
                let count = group.stations.len() as f32;
                // A flow that is not finite stops the step as one without a solution.
                group
                    .evaluate(stage)
                    .map_or((f32::NAN, [f32::NAN; 2]), |f| {
                        (f.discharge * count, f.slopes.map(|s| s * count))
                    })
            }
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
            (weir.submergence(ratio) * weir.coefficient) * weir.width * powf(head, 1.5)
        } else {
            0.0
        };
        // The perturbed stages are reordered by head, but the reversal flag is cleared
        // for the culvert flap check while evaluating the Jacobian.
        let open = self
            .reverse_only
            .is_none_or(|reverse_only| (reverse && !probe) == reverse_only);
        let (barrel, mut slopes) = if open {
            self.barrel_flow(stage)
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
