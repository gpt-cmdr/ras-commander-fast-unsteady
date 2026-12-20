//! External boundary conditions from `Event Conditions/Unsteady/Boundary Conditions`.
//!
//! Supported (P1, JunctionHydraulics p04 and 3ReachUnsteady p02):
//! - **Flow hydrograph** at a reach's upstream end. Row: `1 * dQ_1 = Q_bc(t) - Q_1*` (pinned
//!   against the native PARDISO-captured matrix of JH p04, row 1; coefficient is +1, not the
//!   `-theta` of the static reading).
//! - **Normal depth** at a reach's downstream end. Row: `dQ_N - sqrt(S) K'(Z_N*) dZ_N =
//!   sqrt(S) K(Z_N*) - Q_N*` (pinned on JH p04 rows 16 and 24).
//!
//! - **Stage hydrograph** at a reach's downstream end (P1-02 section 6.3, any theta): one
//!   nonzero `dZ_N = 1.0`, rhs `Z_bc(t) - (Z_old + dZc)` with the unweighted stage. Same table
//!   layout and time interpolation as the flow hydrograph.
//! - **Rating curve** at a reach's downstream end (P1-02 section 6.3): `(Q_rc, s) = XINT(Z_old)`
//!   at the step-start stage; `dQ_N = -theta`, `dZ_N = theta s`, rhs `Q* - Q_rc`.
//!
//! Every other boundary group is refused (lateral inflows, ...).
//!
//! Hydrograph interpolation in time: the elapsed time is a double-precision running sum of the
//! step in hours, rounded to float32; the bracketing ordinates are the first one at or after
//! that time and its predecessor, and the value is formed from the right ordinate in float32
//! (see [`FlowHydrograph::at_hours`]). Verified bitwise against native boundary rows on
//! 3ReachUnsteady p02 (600 captured solves). During warm-up the value at the simulation start
//! is held.

use crate::Refusal;
use crate::structure_input::SectionIndex;
use fast_unsteady_bundle::Bundle;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct FlowHydrograph {
    pub name: String,
    /// Zero-based node.
    pub node: usize,
    /// Times in days from the simulation start (float32 as stored).
    pub t_days: Vec<f32>,
    pub q: Vec<f32>,
    /// Uniform spacing in seconds, derived from the stored times.
    pub interval_s: f64,
    /// `Critical Flow` change threshold that requests time slicing (flow hydrographs only).
    pub critical: Option<f32>,
}

impl FlowHydrograph {
    /// Ordinate times in hours (float32), the clock the solver compares against.
    fn t_hours(&self, k: usize) -> f32 {
        (k as f64 * self.interval_s / 3600.0) as f32
    }

    /// Flow at the float32 hour clock `t_h`. The bracketing interval is the first ordinate at or
    /// after `t_h` and its predecessor; the value is extrapolated back from the right ordinate,
    /// `q_r + (q_r - q_l) (t_r - t) / (t_l - t_r)`, all in float32 (so an exact hit on an
    /// ordinate returns it unchanged).
    pub fn at_hours(&self, t_h: f32) -> f32 {
        let n = self.q.len();
        let mut r = 1;
        while r < n - 1 && self.t_hours(r) < t_h {
            r += 1;
        }
        let (tl, tr) = (self.t_hours(r - 1), self.t_hours(r));
        let (ql, qr) = (self.q[r - 1], self.q[r]);
        if tr == tl {
            return (ql + qr) / 2.0;
        }
        ((qr - ql) * (tr - t_h)) / (tl - tr) + qr
    }

    /// Critical-boundary slice request: the change from the node's current
    /// flow to the hydrograph value at the base-step end, against the critical threshold.
    pub fn slice_request(&self, node_flow: f32, t_end: f32) -> u32 {
        let Some(critical) = self.critical else {
            return 0;
        };
        let change = (self.at_hours(t_end) - node_flow).abs();
        if change > critical {
            (change / critical) as u32 + 1
        } else {
            0
        }
    }

    /// Flow at `elapsed_s` seconds from the simulation start (hour clock rounded to float32).
    pub fn at(&self, elapsed_s: f64) -> f32 {
        self.at_hours((elapsed_s / 3600.0) as f32)
    }
}

/// A rating curve: (stage, flow) pairs, linear between pairs and beyond the ends.
#[derive(Debug, Clone, Serialize)]
pub struct RatingCurve {
    pub name: String,
    pub node: usize,
    pub stage: Vec<f32>,
    pub flow: Vec<f32>,
}

impl RatingCurve {
    /// Native `XINT`: the segment is the first pair strictly above `x` (a stage equal to a pair
    /// moves to the next segment; the last segment above the table, the first below it).
    /// Returns (flow, slope), float32 in the native order.
    pub fn xint(&self, x: f32) -> (f32, f32) {
        let (xs, ys) = (&self.stage, &self.flow);
        let n = xs.len();
        let mut k = n;
        for (j, &xj) in xs.iter().enumerate().take(n - 1).skip(1) {
            if x < xj {
                k = j + 1;
                break;
            }
        }
        let s = (ys[k - 1] - ys[k - 2]) / (xs[k - 1] - xs[k - 2]);
        ((x - xs[k - 2]) * s + ys[k - 2], s)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct NormalDepth {
    pub name: String,
    pub node: usize,
    pub slope: f32,
    /// `sqrt(slope)` in float32 (as the captured coefficients imply: 0.02 for 0.0004).
    pub sqrt_slope: f32,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Boundaries {
    pub flow: Vec<FlowHydrograph>,
    pub normal_depth: Vec<NormalDepth>,
    /// Stage hydrographs (same layout as flow hydrographs; `q` holds the stages).
    pub stage: Vec<FlowHydrograph>,
    pub rating: Vec<RatingCurve>,
}

const ROOT: &str = "Event Conditions/Unsteady/Boundary Conditions";

/// The flows HEC-RAS interpolates: the sidecar's text values, which must be the plan HDF's values
/// `hdf` to the precision of an eight-character field. With them the inflow of BaldEagleDamBrk p04
/// and p05 matches HEC-RAS 7.0.2 at every 20-second step; the HDF values miss most steps by one
/// float32 step.
fn sidecar_flows(hdf: &[f32], text: &[f32]) -> Result<Vec<f32>, String> {
    if hdf.len() != text.len() {
        return Err(format!(
            "{} ordinates, but {} in the boundary sidecar",
            hdf.len(),
            text.len()
        ));
    }
    for (k, (a, b)) in hdf.iter().zip(text).enumerate() {
        if (a - b).abs() > 1e-4 * a.abs().max(1.0) {
            return Err(format!(
                "ordinate {k} is {a}, but {b} in the boundary sidecar"
            ));
        }
    }
    Ok(text.to_vec())
}

impl Boundaries {
    pub fn read(b: &Bundle, nodes: usize) -> Result<Self, Refusal> {
        Self::read_domain(b, nodes, false)
    }

    pub(crate) fn read_with_mesh(b: &Bundle, nodes: usize) -> Result<Self, Refusal> {
        Self::read_domain(b, nodes, true)
    }

    fn read_domain(b: &Bundle, nodes: usize, mesh: bool) -> Result<Self, Refusal> {
        let h5 = &b.h5;
        let (groups, sets) = h5.members(ROOT).map_err(Refusal::invalid)?;
        if !sets.is_empty() {
            return Err(Refusal::unsupported(
                "bc.unknown_dataset",
                format!("datasets directly under {ROOT}: {sets:?}"),
                "P1",
            ));
        }
        let mut out = Self::default();
        let sections = SectionIndex::read(b)?;
        // The sidecar limit card is the critical flag; the HDF attribute follows the authored
        // threshold even when the boundary is not critical.
        let cards =
            fast_unsteady_bundle::lateral_inflow::upstream_flows(&b.summary.boundary_sidecar.path)
                .map_err(Refusal::invalid)?;
        let node_of = |path: &str| -> Result<usize, Refusal> {
            let a = h5.attrs(path).map_err(Refusal::invalid)?;
            let v = a
                .get("Node Index")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| Refusal::invalid(format!("{path}: no Node Index")))?;
            let node = usize::try_from(v)
                .map_err(|_| Refusal::invalid(format!("{path}: negative Node Index {v}")))?;
            let section = sections.section(node, path)?;
            if section >= nodes {
                return Err(Refusal::invalid(format!(
                    "{path}: cross section out of range"
                )));
            }
            Ok(section)
        };
        for g in groups {
            let gp = format!("{ROOT}/{g}");
            let (sub, items) = h5.members(&gp).map_err(Refusal::invalid)?;
            if !sub.is_empty() {
                return Err(Refusal::unsupported(
                    "bc.nested",
                    format!("{gp} has subgroups"),
                    "P1",
                ));
            }
            for name in items {
                let p = format!("{gp}/{name}");
                if mesh {
                    let attributes = h5.attrs(&p)?;
                    if ["2D Flow Area", "BC Line"].into_iter().all(|key| {
                        attributes
                            .get(key)
                            .and_then(|value| value.as_text())
                            .is_some()
                    }) {
                        // The mesh reader validates and consumes the area's boundary series.
                        continue;
                    }
                }
                match g.as_str() {
                    "Flow Hydrographs" | "Stage Hydrographs" => {
                        let a = h5.attrs(&p).map_err(Refusal::invalid)?;
                        let interval = a.get("Interval").and_then(|v| v.as_text()).unwrap_or("");
                        let dtype = a.get("Data Type").and_then(|v| v.as_text()).unwrap_or("");
                        if interval != "Days" || dtype != "INST-VAL" {
                            return Err(Refusal::unsupported(
                                "bc.flow_hydrograph_form",
                                format!("{p}: Interval {interval:?}, Data Type {dtype:?}"),
                                "P1",
                            ));
                        }
                        let (shape, v) = h5.f32_array(&p).map_err(Refusal::invalid)?;
                        if shape.len() != 2 || shape[1] != 2 || shape[0] < 2 {
                            return Err(Refusal::invalid(format!("{p}: shape {shape:?}")));
                        }
                        let t_days: Vec<f32> = v.iter().step_by(2).copied().collect();
                        let mut q: Vec<f32> = v.iter().skip(1).step_by(2).copied().collect();
                        let interval_s = (f64::from(t_days[1]) * 86400.0 * 1000.0).round() / 1000.0;
                        for (k, &t) in t_days.iter().enumerate() {
                            let expect = k as f64 * interval_s / 86400.0;
                            if (f64::from(t) - expect).abs() > 1e-6 * (1.0 + expect) {
                                return Err(Refusal::unsupported(
                                    "bc.flow_hydrograph_irregular",
                                    format!("{p}: irregular time ordinates at row {k}"),
                                    "P1",
                                ));
                            }
                        }
                        if t_days[0] != 0.0 {
                            return Err(Refusal::unsupported(
                                "bc.flow_hydrograph_offset",
                                format!("{p}: series does not start at the simulation start"),
                                "P1",
                            ));
                        }
                        // HEC-RAS stores 3.4e38 (or nothing) when the threshold is disabled.
                        let critical = a
                            .get("Critical Flow")
                            .and_then(|v| v.as_f64())
                            .filter(|&c| c > 0.0 && c < 3.0e38)
                            .map(|c| c as f32);
                        let card = cards
                            .iter()
                            .find(|card| g == "Flow Hydrographs" && card.location == name);
                        if let Some(card) = card {
                            q = sidecar_flows(&q, &card.flows)
                                .map_err(|e| Refusal::invalid(format!("{p}: {e}")))?;
                        }
                        let critical = match card {
                            Some(card) => card.critical,
                            None if critical.is_some() && g == "Flow Hydrographs" => {
                                return Err(Refusal::invalid(format!(
                                    "{p}: no sidecar limit card for the critical threshold"
                                )));
                            }
                            None => critical,
                        };
                        if critical.is_some() && g != "Flow Hydrographs" {
                            return Err(Refusal::unsupported(
                                "bc.critical_flow",
                                format!("{p}: critical-change time slicing on a stage boundary"),
                                "P5",
                            ));
                        }
                        let h = FlowHydrograph {
                            name: name.clone(),
                            node: node_of(&p)?,
                            t_days,
                            q,
                            interval_s,
                            critical,
                        };
                        if g == "Flow Hydrographs" {
                            out.flow.push(h);
                        } else {
                            out.stage.push(h);
                        }
                    }
                    "Normal Depths" => {
                        let (_, v) = h5.f32_array(&p).map_err(Refusal::invalid)?;
                        let slope = *v
                            .first()
                            .ok_or_else(|| Refusal::invalid(format!("{p}: empty")))?;
                        if slope.is_nan() || slope <= 0.0 {
                            return Err(Refusal::invalid(format!("{p}: slope {slope}")));
                        }
                        out.normal_depth.push(NormalDepth {
                            name: name.clone(),
                            node: node_of(&p)?,
                            slope,
                            sqrt_slope: slope.sqrt(),
                        });
                    }
                    "Rating Curves" => {
                        let (shape, v) = h5.f32_array(&p).map_err(Refusal::invalid)?;
                        if shape.len() != 2 || shape[1] != 2 || shape[0] < 2 {
                            return Err(Refusal::unsupported(
                                "bc.rating_curve_form",
                                format!("{p}: shape {shape:?} (a one-pair table is not valid)"),
                                "P1",
                            ));
                        }
                        let stage: Vec<f32> = v.iter().step_by(2).copied().collect();
                        let flow: Vec<f32> = v.iter().skip(1).step_by(2).copied().collect();
                        out.rating.push(RatingCurve {
                            name: name.clone(),
                            node: node_of(&p)?,
                            stage,
                            flow,
                        });
                    }
                    other => {
                        return Err(Refusal::unsupported(
                            "bc.type",
                            format!("boundary type {other:?} ({name}) is not supported in P1"),
                            "P1",
                        ));
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hydrograph_interpolation() {
        let h = FlowHydrograph {
            name: "t".into(),
            node: 0,
            t_days: vec![0.0, 1.0 / 24.0, 2.0 / 24.0],
            q: vec![505.71, 522.79, 551.11],
            interval_s: 3600.0,
            critical: None,
        };
        assert_eq!(h.at(0.0), 505.71);
        assert_eq!(h.at(3600.0), 522.79);
        // 5 min into the first hour; the native first step implies Q_bc = 507.13333 (f32).
        assert_eq!(h.at(300.0), 507.133_33_f32);
        assert_eq!(h.at_hours(2.0), 551.11);
    }

    #[test]
    fn flows_come_from_the_sidecar_text() {
        let hdf = [1_137.762_2, 536.04];
        assert_eq!(
            sidecar_flows(&hdf, &[1137.762, 536.04]).unwrap(),
            [1137.762, 536.04]
        );
        assert!(sidecar_flows(&hdf, &[1137.762]).is_err());
        assert!(sidecar_flows(&hdf, &[1137.762, 537.0]).is_err());
    }

    #[test]
    fn critical_flow_slice_request() {
        let h = FlowHydrograph {
            name: "t".into(),
            node: 0,
            t_days: vec![0.0, 1.0 / 24.0],
            q: vec![100.0, 1100.0],
            interval_s: 3600.0,
            critical: Some(50.0),
        };
        // A 15 s step changes the boundary by 4.17 cfs, below the threshold.
        assert_eq!(h.slice_request(100.0, 15.0 / 3600.0), 0);
        // A change equal to the threshold does not slice; above it requests trunc + 1.
        assert_eq!(h.slice_request(1050.0, 1.0), 0);
        assert_eq!(h.slice_request(129.0, 1.0), 20);
    }

    #[test]
    fn rating_curve_xint() {
        let rc = RatingCurve {
            name: "r".into(),
            node: 0,
            stage: vec![70.0, 72.0, 75.0],
            flow: vec![0.0, 100.0, 400.0],
        };
        // Inside, on a pair (moves to the next segment), below and above the table.
        assert_eq!(rc.xint(71.0), (50.0, 50.0));
        assert_eq!(rc.xint(72.0), (100.0, 100.0));
        assert_eq!(rc.xint(69.0), (-50.0, 50.0));
        assert_eq!(rc.xint(76.0), (500.0, 100.0));
    }
}
