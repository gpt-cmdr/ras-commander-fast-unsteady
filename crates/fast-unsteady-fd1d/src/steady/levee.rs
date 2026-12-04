//! Effective steady-flow limits for levees specified on a cross section.

use super::section_hydraulics::EffectiveFlow;
use crate::Refusal;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Levee {
    station: f32,
    crest: f32,
    ground: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Levees {
    left: Option<Levee>,
    right: Option<Levee>,
}

impl Levees {
    pub(super) fn crests(self) -> impl Iterator<Item = f32> {
        self.left.into_iter().chain(self.right).map(|l| l.crest)
    }

    pub(super) fn with_ground(mut self, ground: impl Fn(f32) -> f32) -> Self {
        for levee in self.left.iter_mut().chain(self.right.iter_mut()) {
            levee.ground = ground(levee.station);
        }
        self
    }

    pub(super) fn read<'a>(field: impl Fn(usize) -> &'a str) -> Result<Self, Refusal> {
        let read = |flag, k| match field(flag) {
            "F" => Ok(None),
            "T" => {
                let number = |j| {
                    let value = field(j);
                    value
                        .parse::<f32>()
                        .ok()
                        .filter(|n| n.is_finite())
                        .ok_or_else(|| Refusal::invalid(format!("levee coordinate {value:?}")))
                };
                Ok(Some(Levee {
                    station: number(k)?,
                    crest: number(k + 1)?,
                    ground: 0.0,
                }))
            }
            flag => Err(Refusal::invalid(format!("levee flag {flag:?}"))),
        };
        let left = read(4, 0)?;
        let right = read(5, 2)?;
        if let (Some(a), Some(b)) = (left, right)
            && a.station >= b.station
        {
            return Err(Refusal::invalid(
                "left levee station must precede right levee",
            ));
        }
        Ok(Self { left, right })
    }

    /// Each wetted face contributes vertical perimeter up to the crest. Roughness and
    /// ineffective-flow boundaries can put the two faces in different pieces.
    pub(super) fn add_perimeter(
        self,
        stage: f32,
        segments: &[[f32; 2]],
        ineffective: &[EffectiveFlow],
        roughness: &[[f32; 2]],
        perimeter: &mut [f32],
    ) {
        for levee in self.left.into_iter().chain(self.right) {
            let station = levee.station;
            let depth = stage.min(levee.crest) - levee.ground;
            if depth <= 0.0 {
                continue;
            }
            let wetted_depth = |left: bool| {
                segments
                    .iter()
                    .zip(ineffective)
                    .find(|&(&[a, b], _)| {
                        if left {
                            a < station && station <= b
                        } else {
                            a <= station && station < b
                        }
                    })
                    .map_or(0.0, |(_, &flow)| match flow {
                        EffectiveFlow::Inactive => 0.0,
                        EffectiveFlow::Above(floor) if levee.crest < stage => {
                            levee.crest - levee.ground.max(floor)
                        }
                        // A non-overtopped face bounds the wet ground interval. The
                        // ineffective floor applies to the area inside that interval.
                        EffectiveFlow::Full | EffectiveFlow::Above(_) => depth,
                    })
            };
            let section = |left: bool| {
                roughness.iter().position(|&[a, b]| {
                    if left {
                        a < station && station <= b
                    } else {
                        a <= station && station < b
                    }
                })
            };
            let left_depth = wetted_depth(true);
            let right_depth = wetted_depth(false);
            let left = (left_depth > 0.0).then(|| section(true)).flatten();
            let right = (right_depth > 0.0).then(|| section(false)).flatten();
            if let Some(i) = left
                && left == right
                && left_depth == right_depth
            {
                perimeter[i] += left_depth + right_depth;
                continue;
            }
            if let Some(i) = left {
                perimeter[i] += left_depth;
            }
            if let Some(i) = right {
                perimeter[i] += right_depth;
            }
        }
    }

    pub(super) fn trim_wet_intervals(self, stage: f32, intervals: &mut Vec<[f32; 2]>) {
        let left = self.left.filter(|l| stage <= l.crest);
        let right = self.right.filter(|l| stage <= l.crest);
        if left.is_none() && right.is_none() {
            return;
        }
        intervals.retain_mut(|ends| {
            if let Some(l) = left {
                ends[0] = ends[0].max(l.station);
            }
            if let Some(r) = right {
                ends[1] = ends[1].min(r.station);
            }
            ends[0] < ends[1]
        });
    }
}
