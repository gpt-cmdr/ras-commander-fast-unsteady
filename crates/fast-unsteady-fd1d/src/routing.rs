//! Modified Puls routing reach, opt-in and unqualified
//! (`--allow-unqualified-feature geometry.modified_puls_experimental`). The rule is an
//! assumption: no solve with it has been graded.
//!
//! The first `count` sections of a single river reach are routed. Each step, before the solve, the
//! routed flows are marched downstream from the boundary inflow; the matrix then holds each routed
//! section's flow and rating stage, and the first dynamic section takes the last routed flow.

use crate::Refusal;
use crate::htab::XsTable;

const TITLE: &str = "Section - Modified Puls Routing";
/// Root tolerance of a routed flow, in flow units.
const FLOW_TOLERANCE: f64 = 0.005;

#[derive(Debug, Clone)]
pub(crate) struct Region {
    /// Routed sections: nodes `0..count`.
    pub(crate) count: usize,
    /// Per routed section, the (flow, stage) points of its rating curve.
    rating: Vec<Vec<[f32; 2]>>,
}

fn unsupported(detail: &str) -> Refusal {
    Refusal::unsupported(
        "geometry.routing_reach",
        format!("Modified Puls: {detail}"),
        "P2",
    )
}

/// The 8-column fields of one sidecar line.
fn fields(line: &str) -> Vec<&str> {
    let line = line.trim_end();
    (0..line.len())
        .step_by(8)
        .map(|k| {
            line.get(k..line.len().min(k + 8))
                .unwrap_or_default()
                .trim()
        })
        .collect()
}

impl Region {
    /// Reads the region from the execution sidecar text; `None` when it has no such section.
    pub(crate) fn parse(text: &str) -> Result<Option<Self>, Refusal> {
        let mut lines = text.lines();
        if !lines.by_ref().any(|l| l.trim_end() == TITLE) {
            return Ok(None);
        }
        let bad = || unsupported("the section layout is not the verified one");
        let mut next = || lines.next().map(fields).ok_or_else(bad);
        let first = next()?;
        let second = next()?;
        let count: usize = second.get(2).and_then(|v| v.parse().ok()).ok_or_else(bad)?;
        let n = count.to_string();
        if count < 2 || first != ["1", n.as_str(), "F"] || second != ["1", n.as_str(), n.as_str()] {
            return Err(unsupported(
                "only one region from the first section is verified",
            ));
        }
        let mut rating = Vec::new();
        for _ in 0..count {
            let points: usize = next()?
                .first()
                .and_then(|v| v.parse().ok())
                .ok_or_else(bad)?;
            let mut values: Vec<f32> = Vec::new();
            while values.len() < points.saturating_mul(2) {
                let row = next()?;
                if row.is_empty() {
                    return Err(bad());
                }
                for v in row {
                    values.push(v.parse().map_err(|_| bad())?);
                }
            }
            let curve: Vec<[f32; 2]> = values.as_chunks::<2>().0.to_vec();
            if points < 2
                || values.len() != 2 * points
                || !curve
                    .windows(2)
                    .all(|w| w[1][0] > w[0][0] && w[1][1] >= w[0][1])
            {
                return Err(unsupported("a rating curve is not increasing"));
            }
            rating.push(curve);
        }
        if lines.next().is_some_and(|l| !l.starts_with("Section - ")) {
            return Err(bad());
        }
        Ok(Some(Self { count, rating }))
    }

    /// Stage of routed section `node` at flow `q`: its rating curve, linear beyond the ends.
    pub(crate) fn stage(&self, node: usize, q: f32) -> f32 {
        let curve = &self.rating[node];
        let k = curve
            .partition_point(|p| p[0] <= q)
            .clamp(1, curve.len() - 1)
            - 1;
        let ([q0, z0], [q1, z1]) = (curve[k], curve[k + 1]);
        (q - q0) * (z1 - z0) / (q1 - q0) + z0
    }

    /// Water held between sections `node - 1` and `node` while `q` leaves the segment: both
    /// sections are taken at their rating stage for `q`, channel areas over the channel length
    /// and overbank areas over the overbank length.
    fn storage(
        &self,
        tables: &[XsTable],
        len_ch: &[f32],
        len_ob: &[f32],
        node: usize,
        q: f64,
    ) -> Option<f64> {
        let up = tables[node - 1].eval(self.stage(node - 1, q as f32))?;
        let dn = tables[node].eval(self.stage(node, q as f32))?;
        let channel = (f64::from(up.a1) + f64::from(dn.a1)) * f64::from(len_ch[node - 1]);
        let overbank = (f64::from(up.a2) + f64::from(dn.a2)) * f64::from(len_ob[node - 1]);
        Some(0.5 * (channel + overbank))
    }

    /// The routed flows at the end of a step of `dt` seconds. `q` holds the flows at the step
    /// start and `inflow` the boundary flow at the step end. The error is the node whose section
    /// has no property values at its rating stage.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance(
        &self,
        tables: &[XsTable],
        len_ch: &[f32],
        len_ob: &[f32],
        q: &[f32],
        inflow: f32,
        dt: f32,
        out: &mut Vec<f32>,
    ) -> Result<(), usize> {
        out.clear();
        out.push(inflow);
        let dt = f64::from(dt);
        for node in 1..self.count {
            let storage = |o: f64| self.storage(tables, len_ch, len_ob, node, o).ok_or(node);
            let old = f64::from(q[node]);
            let mean_in = 0.5 * (f64::from(q[node - 1]) + f64::from(out[node - 1]));
            let start = storage(old)?;
            // The residual rises with the outflow at one half or more, so the root lies between
            // `old` and `old - 2 * residual(old)`.
            let residual =
                |o: f64| storage(o).map(|s| (s - start) / dt + 0.5 * (old + o) - mean_in);
            let mut root = old;
            let (mut a, mut fa) = (old, old - mean_in);
            if fa != 0.0 {
                let mut b = (old - 2.0 * fa).max(0.0);
                let mut fb = residual(b)?;
                for _ in 0..60 {
                    if fb == 0.0 || fb == fa {
                        break;
                    }
                    // Illinois false position.
                    let c = b - fb * (b - a) / (fb - fa);
                    let fc = residual(c)?;
                    let moved = (c - b).abs();
                    if fc * fb < 0.0 {
                        (a, fa) = (b, fb);
                    } else {
                        fa *= 0.5;
                    }
                    (b, fb) = (c, fc);
                    if moved <= FLOW_TOLERANCE {
                        break;
                    }
                }
                root = b;
            }
            out.push(root as f32);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::htab::{BIG, XsScalars, col};

    const SIDECAR: &str = concat!(
        "Section - Modified Puls Routing\r\n",
        "       1       2       F\r\n",
        "       1       2       2\r\n",
        "       2\r\n",
        "     100  10.000     200  11.000\r\n",
        "       2\r\n",
        "     100   9.000     200  10.000\r\n",
        "Section - Job Control\r\n",
    );

    #[test]
    fn reads_the_region_and_interpolates() {
        let region = Region::parse(SIDECAR).unwrap().unwrap();
        assert_eq!(region.count, 2);
        assert_eq!(region.stage(0, 150.0), 10.5);
        assert_eq!(region.stage(1, 250.0), 10.5);
        assert!(Region::parse("Section - Job Control\n").unwrap().is_none());
        // A region that does not start at the first section is not read.
        let shifted = SIDECAR.replace("       1       2       2", "       2       3       2");
        assert!(Region::parse(&shifted).is_err());
    }

    /// Area 100 sq ft per foot of depth up to 1 ft.
    fn table() -> XsTable {
        let rows: Vec<[f32; col::N]> = [(0.0, 0.0), (1.0, 100.0), (2.0, 220.0), (3.0, 360.0)]
            .into_iter()
            .map(|(z, area)| {
                let mut row = [0.0; col::N];
                row[col::ELEV] = z;
                row[col::AREA_CH] = area;
                row
            })
            .collect();
        let scalars = XsScalars {
            zstrt: 1.0,
            zinc: 1.0,
            zmn: 0.0,
            elv: 10.0,
            z_ob_store: 10.0,
            pilot_top: BIG,
            slot_elev: BIG,
        };
        XsTable::new(&rows, scalars, 0).unwrap()
    }

    #[test]
    fn a_steady_flow_stays_and_a_rise_is_attenuated_downstream() {
        let region = Region {
            count: 3,
            rating: vec![vec![[0.0, 0.5], [1000.0, 2.5]]; 3],
        };
        let tables = vec![table(), table(), table()];
        let (len, q) = ([1000.0f32; 2], [100.0f32; 3]);
        let mut out = Vec::new();
        region
            .advance(&tables, &len, &len, &q, 100.0, 60.0, &mut out)
            .unwrap();
        assert_eq!(out, [100.0; 3]);
        // Storage rises 200 cubic feet per cfs, so each segment balances
        // (200 / 60) (o - 100) + (100 + o) / 2 against its mean inflow.
        region
            .advance(&tables, &len, &len, &q, 200.0, 60.0, &mut out)
            .unwrap();
        assert_eq!(out[0], 200.0);
        assert!((out[1] - 113.043).abs() < 0.01, "{out:?}");
        assert!((out[2] - 101.701).abs() < 0.01, "{out:?}");
    }
}
