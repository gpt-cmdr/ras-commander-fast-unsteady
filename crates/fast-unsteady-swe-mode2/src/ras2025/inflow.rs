//! Boundary flows on perimeter faces.
//!
//! A flow is shared between its faces by conveyance at the stage they all see. That stage is at
//! least the one at which the faces together carry the flow at a slope of 0.01. Both the flow and
//! the shares are read from one table of stage, linear between its rows. The rows halve the range
//! from the lowest bottom to the highest top until the flow at the middle of an interval is close
//! enough to the straight line; in the lowest interval the area counts too. The limits are fitted
//! to 95 spacings read from official runs, of which they give 93. The shares of the first row,
//! where every face is dry, are zero: below the second row the faces take in less than the whole
//! flow, as in HEC-RAS 2025, and the ledger records both what entered and what did not.

use super::problem::{Constants, Mesh};
use crate::kernels::cbrt_det;

/// Largest departure of the flow from the straight line across an interval, as a share of the flow
/// at the top of the table.
const FLAT: f64 = 1.0e-4;
/// The same for the lowest interval, where a fifth of the flow itself is added to the departure.
const FLAT_LOWEST: f64 = 2.127e-4;
const LOWEST_FLOW: f64 = 0.2;
/// The same for the area of the lowest interval.
const FLAT_AREA: f64 = 5.72e-4;
/// Departure allowed on top of that, as a share of the flow itself.
const FLAT_RELATIVE: f64 = 2.0e-3;
/// Least height of an interval, 0.01 m, in feet.
const LEAST_RISE: f64 = 0.01 / 0.3048;
/// Halvings of the whole range, at least.
const FEWEST_HALVINGS: u32 = 4;
/// Halvings of the whole range, at most. A bound on the work; none seen reached it.
const MOST_HALVINGS: u32 = 12;
/// Friction slope of the least entry stage.
const ENTRY_SLOPE: f64 = 0.01;

#[derive(Debug, Clone)]
pub struct Rating {
    faces: Vec<u32>,
    stage: Vec<f64>,
    flow: Vec<f64>,
    /// Shares of the faces, a row at a time.
    share: Vec<f64>,
}

/// Conveyance `k/n A R^(2/3)` of a face at a stage, from the smoothness friction uses.
fn conveyance(m: &Mesh, c: &Constants, f: usize, stage: f64) -> f64 {
    let s = m.face.section(f, stage, &mut 0);
    if !(s.smooth > 0.0) {
        return 0.0;
    }
    c.manning * s.area * cbrt_det(s.smooth * s.smooth)
}

/// Stages of the table's rows.
fn rows(base: f64, high: f64, at: &dyn Fn(f64) -> [f64; 2]) -> Vec<f64> {
    let full = at(high);
    let mut out = vec![base];
    // Intervals still to settle, the lowest last.
    let mut open = vec![(base, high, 0)];
    while let Some((low, top, halvings)) = open.pop() {
        let mid = 0.5 * (low + top);
        let (a, b, c) = (at(low), at(top), at(mid));
        let off = |i: usize| 0.5 * (a[i] + b[i]) - c[i];
        let apart = if low == base {
            let flow = (off(0) + LOWEST_FLOW * c[0]) / (FLAT_LOWEST * full[0]);
            let area = off(1) / (FLAT_AREA * full[1] + FLAT_RELATIVE * c[1]);
            flow * flow + area * area > 1.0
        } else {
            off(0).abs() > FLAT * full[0] + FLAT_RELATIVE * c[0]
        };
        let bent = apart || halvings < FEWEST_HALVINGS;
        if bent && top - mid >= LEAST_RISE && halvings < MOST_HALVINGS {
            open.push((mid, top, halvings + 1));
            open.push((low, mid, halvings + 1));
        } else {
            out.push(top);
        }
    }
    out
}

impl Rating {
    pub fn new(m: &Mesh, c: &Constants, faces: &[u32]) -> Self {
        let bottom = |f: &u32| m.face.bottom(*f as usize);
        let top = |f: &u32| m.face.top(*f as usize);
        let base = faces.iter().map(bottom).fold(f64::INFINITY, f64::min);
        let high = faces.iter().map(top).fold(f64::NEG_INFINITY, f64::max);
        let shares_at = |z: f64| -> Vec<f64> {
            faces
                .iter()
                .map(|&f| conveyance(m, c, f as usize, z))
                .collect()
        };
        let flow_at = |z: f64| ENTRY_SLOPE.sqrt() * shares_at(z).iter().sum::<f64>();
        let area_at = |z: f64| -> f64 {
            faces
                .iter()
                .map(|&f| m.face.area(f as usize, z, &mut 0))
                .sum()
        };
        let stage = rows(base, high, &|z| [flow_at(z), area_at(z)]);
        let flow = stage.iter().map(|&z| flow_at(z)).collect();
        let mut share = Vec::with_capacity(stage.len() * faces.len());
        for (i, &z) in stage.iter().enumerate() {
            let k = shares_at(z);
            let total: f64 = k.iter().sum();
            let dry = i == 0 || total <= 0.0;
            share.extend(k.iter().map(|k| if dry { 0.0 } else { k / total }));
        }
        Self {
            faces: faces.to_vec(),
            stage,
            flow,
            share,
        }
    }

    /// The least stage a flow enters at. Under the first row above the bottom the shares add up to
    /// less than one, and the rest of the flow does not enter.
    pub fn entry_stage(&self, flow: f64) -> f64 {
        let need = flow.abs();
        let k = self.flow.partition_point(|&q| q < need);
        if k == 0 {
            return self.stage[0];
        }
        if k == self.flow.len() {
            return self.stage[k - 1];
        }
        let t = (need - self.flow[k - 1]) / (self.flow[k] - self.flow[k - 1]);
        self.stage[k - 1] + t * (self.stage[k] - self.stage[k - 1])
    }

    /// Each face's share of the flow at a stage, into `out`.
    pub fn shares(&self, stage: f64, out: &mut [f64]) {
        let n = self.faces.len();
        let k = self
            .stage
            .partition_point(|&z| z <= stage)
            .clamp(1, self.stage.len() - 1);
        let t = ((stage - self.stage[k - 1]) / (self.stage[k] - self.stage[k - 1])).clamp(0.0, 1.0);
        for (i, o) in out.iter_mut().enumerate() {
            let low = self.share[(k - 1) * n + i];
            *o = low + t * (self.share[k * n + i] - low);
        }
    }

    pub fn faces(&self) -> &[u32] {
        &self.faces
    }

    /// The table itself, for the GPU engine, which reads the entry stage and the shares from the
    /// same rows on the device: stages, the flow at each, and the shares a row at a time.
    pub fn table(&self) -> (&[f64], &[f64], &[f64]) {
        (&self.stage, &self.flow, &self.share)
    }
}
