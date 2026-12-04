//! Tabulated headwater-only gate discharges.

use crate::{Refusal, structure_inline::GateFlow};
use fast_unsteady_bundle::hdf::H5;

const CURVES: &str = "Geometry/Structures/Gate Groups/User Curves";

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct UserGateCurve {
    headwater: Vec<f32>,
    opening: Vec<f32>,
    discharge: Vec<f32>,
}

impl UserGateCurve {
    pub(crate) fn read(h: &H5, structure: usize, name: &str) -> Result<Self, Refusal> {
        let attributes = format!("{CURVES}/Attributes");
        let rows = h.compound_strings(
            &attributes,
            &[
                "Name",
                "Dataset Head Water",
                "Dataset Open Height",
                "Dataset Flows",
            ],
        )?;
        let ids = h.compound_number(&attributes, "Structure ID")?;
        let row = rows
            .iter()
            .zip(ids)
            .find(|(row, id)| *id == structure as f64 && row[0] == name)
            .map(|(row, _)| row)
            .ok_or_else(|| Refusal::invalid(format!("missing user gate curve {name:?}")))?;
        let read = |dataset: &str| h.f32_array(&format!("{CURVES}/{dataset}"));
        let (hshape, headwater) = read(&row[1])?;
        let (oshape, opening) = read(&row[2])?;
        let (qshape, discharge) = read(&row[3])?;
        let axis = |a: &[f32]| {
            a.len() >= 2 && a.iter().all(|x| x.is_finite()) && a.windows(2).all(|x| x[0] < x[1])
        };
        let heads = headwater.len() as u64;
        let openings = opening.len() as u64;
        if hshape != [heads]
            || oshape != [openings]
            || qshape != [openings, heads]
            || !axis(&headwater)
            || !axis(&opening)
            || opening[0] != 0.0
            || discharge.iter().any(|&q| !q.is_finite() || q < 0.0)
        {
            return Err(Refusal::invalid(format!(
                "invalid user gate curve {name:?}"
            )));
        }
        Ok(Self {
            headwater,
            opening,
            discharge,
        })
    }

    pub(crate) fn evaluate(&self, count: u32, opening: f32, stage: f32) -> GateFlow {
        let n = self.headwater.len();
        let evaluate = |row: usize| {
            let v = &self.discharge[row * n..(row + 1) * n];
            let t = self.headwater.partition_point(|&z| z < stage);
            if t == 0 {
                return [v[0], 0.0];
            }
            if t == n {
                return [v[n - 1], 0.0];
            }
            let [h0, h1] = [self.headwater[t - 1], self.headwater[t]];
            let [q0, q1] = [v[t - 1], v[t]];
            let slope = (q1 - q0) / (h1 - h0);
            [((q1 - q0) * (h1 - stage)) / (h0 - h1) + q1, slope]
        };
        let t = self.opening.partition_point(|&o| o < opening);
        let [q, dz] = if t == 0 {
            evaluate(0)
        } else if t == self.opening.len() || self.opening[t] == opening {
            evaluate(t.min(self.opening.len() - 1))
        } else {
            let [o0, o1] = [self.opening[t - 1], self.opening[t]];
            let [q0, d0] = evaluate(t - 1);
            let [q1, d1] = evaluate(t);
            let blend = |lo, hi| ((hi - lo) * (o1 - opening)) / (o0 - o1) + hi;
            [blend(q0, q1), blend(d0, d1)]
        };
        GateFlow {
            discharge: count as f32 * q,
            upstream_slope: count as f32 * dz,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::UserGateCurve;

    /// Rio Toro Negro Upper p05 Curve Set#1 (first seven headwater points).
    fn curve() -> UserGateCurve {
        let headwater = vec![2960.0, 2961.0, 2962.0, 2963.0, 2964.0, 2965.0, 2966.0];
        let mut discharge = vec![0.0; 7];
        discharge.extend([0.0, 510.048, 1442.634, 2650.287, 4080.384, 5702.51, 7500.0]);
        UserGateCurve {
            headwater,
            opening: vec![0.0, 1.0],
            discharge,
        }
    }

    #[test]
    fn opening_on_a_knot_reads_that_row() {
        let flow = curve().evaluate(1, 1.0, 2965.5);
        assert_eq!(
            flow.discharge,
            ((7500.0f32 - 5702.51) * 0.5) / -1.0 + 7500.0
        );
        assert_eq!(flow.upstream_slope, 7500.0 - 5702.51);
    }

    #[test]
    fn headwater_outside_the_table_holds_the_end_values() {
        assert_eq!(curve().evaluate(2, 1.0, 2970.0).discharge, 15000.0);
        assert_eq!(curve().evaluate(1, 1.0, 2950.0).discharge, 0.0);
    }

    #[test]
    fn closed_gate_passes_nothing() {
        assert_eq!(curve().evaluate(1, 0.0, 2965.5).discharge, 0.0);
    }
}
