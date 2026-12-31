//! Bridge and culvert families made by the geometry preprocessor.

use crate::Refusal;
use fast_unsteady_bundle::Bundle;
use std::cell::Cell;
use std::collections::BTreeMap;

mod flow;

const TABLES: &str = "Geometry/Structures/Property Tables";
const IBC: &str = "Geometry/GeomPreprocess/IBC_CON";
const LOOKUP: &str = "Geometry/GeomPreprocess/NODE2ICS";

/// One ordinate in a structure rating curve, in cfs and feet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RatingPoint {
    pub flow: f32,
    pub headwater: f32,
}

/// One free-flow curve followed by submerged curves in order of increasing tailwater.
#[derive(Debug, Clone, PartialEq)]
pub struct RatingFamily {
    free_flow: Vec<RatingPoint>,
    submerged: Vec<Vec<RatingPoint>>,
}

/// Limits crossed by one trial or accepted state. More than one may apply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OutsideRating {
    pub high_tailwater: bool,
    pub low_tailwater: bool,
    pub free_flow: bool,
    pub submerged_flow: bool,
}

/// In-range interpolation of the submerged family at a prescribed flow and tailwater.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubmergedHeadwater {
    pub elevation: f32,
    pub flow_slope: f32,
    pub tailwater_slope: f32,
}

/// Feet by which a tailwater must exceed the free-flow headwater for the state to count as a
/// gap in the table. BaldEagle p01 RS 23828 sits 1.0 to 1.1 ft inside the gap; Rio Grande de
/// Manati RS 9.1 sits 4.08 ft or more outside it in every accepted state of the 13 L1 bridge
/// plans (Linux margin run).
const GAP_TOLERANCE: f32 = 0.1;

/// Smallest depth, ft, the initial headwater keeps above the first point of the free-flow curve,
/// so that a crossing with no flow does not start dry. An assumption until HEC-RAS results
/// confirm it: no retained result has such a state.
const MINIMUM_INITIAL_DEPTH: f32 = 0.01;

/// A state below the lowest submerged curve that the free-flow curve does not control either:
/// the tailwater is above the free-flow headwater. The solve ends on it, unless the low-tailwater
/// lookup is on and extrapolates the two lowest curves there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LowTailwaterGap {
    pub(crate) free_headwater: f32,
    pub(crate) tailwater: f32,
    pub(crate) lowest_curve: f32,
}

impl RatingFamily {
    /// Free flow rises 4 ft over 2,500 cfs from 544 ft; the lowest tailwater curve starts at 548.
    #[cfg(test)]
    pub(crate) fn gap_example() -> Self {
        let point = |flow, headwater| RatingPoint { flow, headwater };
        Self {
            free_flow: vec![
                point(0.0, 544.0),
                point(2500.0, 548.0),
                point(10_000.0, 552.0),
            ],
            submerged: vec![
                vec![point(0.0, 548.0), point(3000.0, 549.0)],
                vec![point(0.0, 552.0), point(5000.0, 553.0)],
            ],
        }
    }

    pub fn free_flow(&self) -> &[RatingPoint] {
        &self.free_flow
    }

    pub fn submerged(&self) -> &[Vec<RatingPoint>] {
        &self.submerged
    }

    /// Interpolates the family in discharge and tailwater. A repeated discharge coincident
    /// with the query has an ambiguous slope, and cases above the tabulated range use a
    /// different solver closure. Those inputs return None.
    pub fn submerged_headwater(&self, flow: f32, tailwater: f32) -> Option<SubmergedHeadwater> {
        let [left, right] = self.tailwater_bracket(tailwater)?;
        self.submerged_from_bracket(flow, tailwater, left, right)
    }

    /// The native time-step lookup. Above the highest tailwater curve the outer two curves are
    /// extrapolated; when that headwater exceeds the free-flow headwater, it is replaced with
    /// the tailwater and zero slopes (no head loss). `free` is the free-flow
    /// headwater at the same section. With `low_tailwater` (opt-in, assumption) a tailwater at or
    /// below the lowest curve goes to [`Self::low_tailwater_headwater`]; without it there is no
    /// submerged entry below that curve. `curve_index`, when given, is the crossing's stored upper
    /// curve index (one-based, 0 = unset). `None` means the free-flow row.
    pub(crate) fn crossing_submerged_headwater(
        &self,
        flow: f32,
        tailwater: f32,
        free: f32,
        curve_index: Option<&Cell<u32>>,
        low_tailwater: bool,
    ) -> Option<SubmergedHeadwater> {
        let [left, right] = self.crossing_bracket(flow, tailwater, curve_index, low_tailwater)?;
        let s = self.submerged_from_bracket(flow, tailwater, left, right)?;
        Some(if tailwater > right[0].headwater && s.elevation > free {
            SubmergedHeadwater {
                elevation: tailwater,
                flow_slope: 0.0,
                tailwater_slope: 0.0,
            }
        } else {
            s
        })
    }

    /// Choose the same pair for the solve and for range checks, including curve-memory ties.
    fn crossing_bracket(
        &self,
        flow: f32,
        tailwater: f32,
        curve_index: Option<&Cell<u32>>,
        low_tailwater: bool,
    ) -> Option<[&[RatingPoint]; 2]> {
        let n = self.submerged.len();
        if n < 2 || !tailwater.is_finite() {
            return None;
        }
        if tailwater <= self.submerged[0][0].headwater {
            if let Some(index) = curve_index {
                if self.beyond_the_lowest_curve(flow, tailwater) {
                    return None;
                }
                index.set(2);
            }
            if low_tailwater {
                return (!self.beyond_the_lowest_curve(flow, tailwater))
                    .then(|| [self.submerged[0].as_slice(), self.submerged[1].as_slice()]);
            }
        }
        if tailwater > self.submerged[n - 1][0].headwater {
            if let Some(index) = curve_index {
                index.set(n as u32);
            }
            return Some([&self.submerged[n - 2], &self.submerged[n - 1]]);
        }
        match curve_index {
            Some(index) => self.tailwater_bracket_from(tailwater, index),
            None => self.tailwater_bracket(tailwater),
        }
    }

    /// Check the two geometric section discharges separately. A dry tailwater for which the
    /// solver only uses the free-flow row is not a downward extrapolation. Probing an accepted
    /// state must never change which pair the following Newton iteration uses.
    pub(crate) fn outside_rating(
        &self,
        [qu, qd]: [f32; 2],
        tailwater: f32,
        curve_index: Option<&Cell<u32>>,
        low_tailwater: bool,
    ) -> OutsideRating {
        let mut outside = OutsideRating {
            free_flow: qu > self.free_flow.last().unwrap().flow,
            ..Default::default()
        };
        let index = curve_index.cloned();
        if let Some([left, right]) =
            self.crossing_bracket(qd, tailwater, index.as_ref(), low_tailwater)
        {
            outside.low_tailwater = tailwater < left[0].headwater;
            outside.high_tailwater = tailwater > right[0].headwater;
            // Beyond the right curve the lookup returns to free flow. Beyond the left
            // curve only, it substitutes the free ordinate for that side of the blend.
            let beyond_left = qd > left.last().unwrap().flow;
            let beyond_right = qd > right.last().unwrap().flow;
            outside.submerged_flow =
                beyond_right || (beyond_left && tailwater != right[0].headwater);
            if beyond_left && !beyond_right {
                outside.free_flow |= qd > self.free_flow.last().unwrap().flow;
            }
        }
        outside
    }

    /// At or below the lowest submerged curve: the free-flow row is taken when the flow reaches
    /// that curve's last flow; otherwise the two lowest curves are extrapolated down to the
    /// tailwater with the same blend as between curves. `None` means the free-flow row.
    pub(crate) fn low_tailwater_headwater(
        &self,
        flow: f32,
        tailwater: f32,
    ) -> Option<SubmergedHeadwater> {
        let [lowest, next] = [self.submerged.first()?, self.submerged.get(1)?];
        if !flow.is_finite() || !tailwater.is_finite() || flow >= lowest.last()?.flow {
            return None;
        }
        self.submerged_from_bracket(flow, tailwater, lowest, next)
    }

    /// The pair of curves around the tailwater, found from the pair used last (opt-in,
    /// assumption). The choice matters only at a tailwater exactly on a curve, where the pair
    /// depends on the side the search came from; no retained result has such a state. `stored`
    /// is the upper curve of the pair, counted from one; unset, the search starts at the lowest
    /// pair.
    fn tailwater_bracket_from(
        &self,
        tailwater: f32,
        stored: &Cell<u32>,
    ) -> Option<[&[RatingPoint]; 2]> {
        let curves = &self.submerged;
        let n = curves.len();
        if n < 2 || !tailwater.is_finite() {
            return None;
        }
        if tailwater < curves[0][0].headwater || tailwater > curves[n - 1][0].headwater {
            return None;
        }
        let key = |u: usize| curves[u - 1][0].headwater;
        let s = stored.get() as usize;
        let u = if s == 0 || s > n {
            self.seed_curve_index(tailwater) as usize
        } else if tailwater > key(s) {
            (s + 1..=n).find(|&u| key(u) > tailwater).unwrap_or(n)
        } else {
            (2..=s).rev().find(|&u| key(u - 1) < tailwater).unwrap_or(2)
        };
        stored.set(u as u32);
        Some([&curves[u - 2], &curves[u - 1]])
    }

    /// The upper curve (counted from one) of the pair a search starting at the lowest pair
    /// arrives at: what the initial condition leaves stored, and what an unset index takes.
    pub(crate) fn seed_curve_index(&self, tailwater: f32) -> u32 {
        let n = self.submerged.len();
        if n < 2 {
            return 0;
        }
        let key = |u: usize| self.submerged[u - 1][0].headwater;
        let upper = if tailwater > key(2) {
            (3..=n).find(|&u| key(u) > tailwater).unwrap_or(n)
        } else {
            2
        };
        upper as u32
    }

    /// A tailwater at or below the lowest curve with a flow at or above that curve's last flow:
    /// the family gives no headwater there.
    fn beyond_the_lowest_curve(&self, flow: f32, tailwater: f32) -> bool {
        self.submerged.first().is_some_and(|lowest| {
            tailwater <= lowest[0].headwater && lowest.last().is_some_and(|p| flow >= p.flow)
        })
    }

    /// The headwater the lookup hands a 2D bridge face, used as it is (opt-in, assumption): the
    /// in-family value, the outer pair extrapolated above the highest curve or below the lowest
    /// one, or the free-flow headwater where the lookup takes the free-flow curve.
    pub fn direct_headwater(&self, flow: f32, tailwater: f32) -> f32 {
        let free = self.free_headwater(flow).0;
        let n = self.submerged.len();
        if n < 2 {
            return free;
        }
        let lookup = if tailwater <= self.submerged[0][0].headwater {
            self.low_tailwater_headwater(flow, tailwater)
        } else if tailwater > self.submerged[n - 1][0].headwater {
            self.submerged_from_bracket(
                flow,
                tailwater,
                &self.submerged[n - 2],
                &self.submerged[n - 1],
            )
        } else {
            self.submerged_headwater(flow, tailwater)
        };
        lookup.map_or(free, |s| s.elevation)
    }

    /// The headwater HEC-RAS 6.6 compares a 2D bridge with. A flow past the end of the upper curve
    /// of the pair extends that curve's last segment, where 7.0.2 takes the free-flow curve. At or
    /// below the lowest curve, a flow past its end has no headwater: HEC-RAS 6.6 then uses zero.
    pub fn hecras66_bridge_headwater(&self, flow: f32, tailwater: f32) -> f32 {
        let free = self.free_headwater(flow).0;
        let curves = &self.submerged;
        if curves.len() < 2 || !flow.is_finite() || !tailwater.is_finite() {
            return free;
        }
        if self.beyond_the_lowest_curve(flow, tailwater) {
            return 0.0;
        }
        let upper = curves
            .partition_point(|c| c[0].headwater < tailwater)
            .clamp(1, curves.len() - 1);
        let [left, right] = [&curves[upper - 1], &curves[upper]];
        let low = if left.last().is_some_and(|last| flow <= last.flow) {
            curve_headwater(left, flow).map(|(head, _)| head)
        } else {
            Some(free)
        };
        let high = curve_headwater(right, flow).map(|(head, _)| head);
        let [t1, t2] = [left[0].headwater, right[0].headwater];
        match (low, high) {
            (Some(h1), Some(h2)) => ((t2 - tailwater) * (h2 - h1)) / (t1 - t2) + h2,
            _ => free,
        }
    }

    fn tailwater_bracket(&self, tailwater: f32) -> Option<[&[RatingPoint]; 2]> {
        let curves = &self.submerged;
        if curves.len() < 2 || !tailwater.is_finite() {
            return None;
        }
        if tailwater < curves[0][0].headwater || tailwater > curves.last()?[0].headwater {
            return None;
        }
        let r = curves
            .partition_point(|c| c[0].headwater < tailwater)
            .clamp(1, curves.len() - 1);
        Some([&curves[r - 1], &curves[r]])
    }

    fn submerged_from_bracket(
        &self,
        flow: f32,
        tailwater: f32,
        left: &[RatingPoint],
        right: &[RatingPoint],
    ) -> Option<SubmergedHeadwater> {
        if !flow.is_finite() || flow < 0.0 {
            return None;
        }
        let t1 = left[0].headwater;
        let t2 = right[0].headwater;
        if flow > right.last()?.flow {
            return None;
        }
        let (h1, f1) = if flow <= left.last()?.flow {
            curve_headwater(left, flow)?
        } else {
            self.free_headwater(flow)
        };
        let (h2, f2) = curve_headwater(right, flow)?;
        Some(SubmergedHeadwater {
            elevation: ((t2 - tailwater) * (h2 - h1)) / (t1 - t2) + h2,
            flow_slope: ((f2 - f1) / (t2 - t1)) * (tailwater - t1) + f1,
            tailwater_slope: (h2 - h1) / (t2 - t1),
        })
    }

    /// The initial-condition headwater at the upstream section: the largest of the free-flow
    /// headwater (kept [`MINIMUM_INITIAL_DEPTH`] above the free-flow curve's first point), the
    /// submerged headwater when the lookup takes it, and the tailwater. `None` only for a state
    /// that is not finite.
    pub(crate) fn initial_headwater(
        &self,
        flow: f32,
        tailwater: f32,
        low_tailwater: bool,
    ) -> Option<f32> {
        if !flow.is_finite() || !tailwater.is_finite() {
            return None;
        }
        let flow = flow.abs();
        let mut head = self
            .free_headwater(flow)
            .0
            .max(self.free_flow.first()?.headwater + MINIMUM_INITIAL_DEPTH);
        if let Some(s) = self.initial_submerged(flow, tailwater, low_tailwater) {
            head = s.elevation.max(head);
        }
        Some(head.max(tailwater))
    }

    /// The submerged headwater as the initial condition reads it, with the curve pair of
    /// [`Self::seed_curve_index`]. There is none above the highest curve (the no-head-loss
    /// replacement of a time step does not apply), exactly on the highest of three or more
    /// curves, or where the free-flow curve is taken.
    fn initial_submerged(
        &self,
        flow: f32,
        tailwater: f32,
        low_tailwater: bool,
    ) -> Option<SubmergedHeadwater> {
        if low_tailwater && tailwater <= self.submerged.first()?.first()?.headwater {
            return self.low_tailwater_headwater(flow, tailwater);
        }
        let n = self.submerged.len();
        if self.beyond_the_lowest_curve(flow, tailwater)
            || (n > 2 && tailwater == self.submerged[n - 1][0].headwater)
        {
            return None;
        }
        let [left, right] = self.tailwater_bracket_from(tailwater, &Cell::new(2))?;
        self.submerged_from_bracket(flow, tailwater, left, right)
    }

    /// The state at `flow` (the upstream section's magnitude) and `tailwater` when it falls in
    /// the gap below the lowest submerged curve (see [`LowTailwaterGap`]). Tailwater below that
    /// curve with the free-flow headwater above it is the covered free-flow regime.
    pub(crate) fn low_tailwater_gap(&self, flow: f32, tailwater: f32) -> Option<LowTailwaterGap> {
        let lowest_curve = self.submerged.first()?.first()?.headwater;
        if !flow.is_finite() || !tailwater.is_finite() || tailwater >= lowest_curve {
            return None;
        }
        let free_headwater = self.free_headwater(flow).0;
        if tailwater - free_headwater <= GAP_TOLERANCE {
            return None;
        }
        Some(LowTailwaterGap {
            free_headwater,
            tailwater,
            lowest_curve,
        })
    }

    /// The preprocessor's free-flow headwater and its slope with respect to discharge.
    /// The line is anchored at the lower point, and the end segments extend outside the range.
    pub fn free_headwater(&self, flow: f32) -> (f32, f32) {
        let curve = &self.free_flow;
        let r = curve
            .partition_point(|p| p.flow < flow)
            .clamp(1, curve.len() - 1);
        let [left, right] = [curve[r - 1], curve[r]];
        let slope = (right.headwater - left.headwater) / (right.flow - left.flow);
        (slope * (flow - left.flow) + left.headwater, slope)
    }
}

/// At a tabulated flow: that point's elevation, with the mean of the slopes beside it.
fn curve_headwater(curve: &[RatingPoint], flow: f32) -> Option<(f32, f32)> {
    if curve.len() == 1 {
        return Some((curve[0].headwater, 0.0));
    }
    let j = curve.partition_point(|p| p.flow < flow);
    let slope = |lo: RatingPoint, hi: RatingPoint| {
        if lo.flow == hi.flow {
            0.0
        } else {
            (hi.headwater - lo.headwater) / (hi.flow - lo.flow)
        }
    };
    if let Some(&p) = curve.get(j).filter(|p| p.flow == flow) {
        if curve.get(j + 1).is_some_and(|next| next.flow == flow) {
            return None;
        }
        let d = if j == 0 {
            slope(p, curve[1])
        } else if j + 1 == curve.len() {
            slope(curve[j - 1], p)
        } else {
            (slope(curve[j - 1], p) + slope(p, curve[j + 1])) * 0.5
        };
        return Some((p.headwater, d));
    }
    let r = j.clamp(1, curve.len() - 1);
    let [lo, hi] = [curve[r - 1], curve[r]];
    let d = slope(lo, hi);
    let head = if lo.flow == hi.flow {
        (lo.headwater + hi.headwater) * 0.5
    } else {
        ((hi.flow - flow) * (hi.headwater - lo.headwater)) / (lo.flow - hi.flow) + hi.headwater
    };
    Some((head, d))
}

/// A preprocessor bridge/culvert connection and the family used in its river segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiverRatingBoundary {
    pub upstream: usize,
    pub downstream: usize,
    pub family_number: i64,
    pub schematic_node: usize,
    /// Zero-based entry in the native IBC arrays, including other boundary types.
    pub boundary_index: usize,
}

/// Joins hydraulic section indices to preprocessor family numbers through schematic
/// nodes. Other internal boundary types, including SA connections, are ignored here.
pub fn read_river_boundaries(bundle: &Bundle) -> Result<Vec<RiverRatingBoundary>, Refusal> {
    let h = &bundle.h5;
    if !h.exists(&format!("{IBC}/IBCTYP"))? {
        return Ok(Vec::new());
    }
    let values = |name| h.i32_array(&format!("{IBC}/{name}")).map(|(_, v)| v);
    let types = values("IBCTYP")?;
    if !types.contains(&5) {
        return Ok(Vec::new());
    }
    let names = [values("N1IBC")?, values("N2IBC")?, values("snet_node_pt")?];
    if names.iter().any(|values| values.len() != types.len()) {
        return Err(Refusal::invalid("inconsistent internal boundary arrays"));
    }
    let (_, curve_map) = h.i32_array(&format!("{LOOKUP}/NODE2NRC"))?;
    let index = |v: i32, limit: usize| {
        usize::try_from(v)
            .ok()
            .and_then(|i| i.checked_sub(1))
            .filter(|&i| i < limit)
            .ok_or_else(|| Refusal::invalid(format!("invalid internal boundary index {v}")))
    };
    let count = bundle.summary.cross_sections as usize;
    let mut out = Vec::new();
    for (i, &kind) in types.iter().enumerate() {
        if kind != 5 {
            continue;
        }
        let upstream = index(names[0][i], count)?;
        let downstream = index(names[1][i], count)?;
        let node = index(names[2][i], curve_map.len())?;
        let number = curve_map[node];
        if number <= 0 || downstream != upstream + 1 {
            return Err(Refusal::unsupported(
                "geometry.internal_boundary",
                "bridge/culvert family or adjacent cross section missing",
                "P2",
            ));
        }
        out.push(RiverRatingBoundary {
            upstream,
            downstream,
            family_number: i64::from(number),
            schematic_node: node,
            boundary_index: i,
        });
    }
    Ok(out)
}

/// Bind a named pool family to its type-9 connection and upstream pool index.
pub(crate) fn read_pool_family(
    h: &fast_unsteady_bundle::hdf::H5,
    name: &str,
    schematic_node: i32,
    upstream_pool: usize,
) -> Result<RatingFamily, Refusal> {
    let invalid = || Refusal::invalid(format!("inconsistent rated pool connection {name:?}"));
    let index = |value: i32| {
        usize::try_from(value)
            .ok()
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(invalid)
    };
    let node = index(schematic_node)?;
    let (_, to_boundary) = h.i32_array(&format!("{LOOKUP}/NODE2IBC"))?;
    let (_, to_family) = h.i32_array(&format!("{LOOKUP}/NODE2NRC"))?;
    let boundary = index(*to_boundary.get(node).ok_or_else(invalid)?)?;
    let family = *to_family.get(node).ok_or_else(invalid)?;
    let matches = |key, expected| -> Result<bool, Refusal> {
        Ok(h.i32_array(&format!("{IBC}/{key}"))?.1.get(boundary) == Some(&expected))
    };
    let upstream = i32::try_from(upstream_pool + 1).map_err(|_| invalid())?;
    let attrs = h.attrs(&format!("{TABLES}/{name}"))?;
    if family <= 0
        || !matches("IBCTYP", 9)?
        || !matches("snet_node_pt", schematic_node)?
        || !matches("N1IBC", -upstream)?
        || !matches("N2IBC", 0)?
        || attrs.get("SSN ID").and_then(|v| v.as_i64()) != Some(i64::from(schematic_node))
        || attrs.get("IB Curve Number").and_then(|v| v.as_i64()) != Some(i64::from(family))
    {
        return Err(invalid());
    }
    read_family(h, name)
}

/// The family number the preprocessor's lookup gives each river crossing, by table name.
fn crossing_numbers(
    h: &fast_unsteady_bundle::hdf::H5,
) -> Result<std::collections::HashMap<String, i64>, Refusal> {
    const NODES: &str = "Geometry/GeomPreprocess/Node Info/Node Attributes";
    let lookup = format!("{LOOKUP}/NODE2NRC");
    if !h.exists(NODES)? || !h.exists(&lookup)? {
        return Ok(Default::default());
    }
    let nodes = h.compound_strings(NODES, &["River", "Reach", "Station"])?;
    Ok(numbers_by_crossing(&nodes, &h.i32_array(&lookup)?.1))
}

/// The nodes with a family, under the name of the family's table: `River, Reach (Station)`.
fn numbers_by_crossing(
    nodes: &[Vec<String>],
    numbers: &[i32],
) -> std::collections::HashMap<String, i64> {
    nodes
        .iter()
        .zip(numbers)
        .filter(|&(_, &number)| number > 0)
        .map(|(n, &number)| {
            let name = format!("{}, {} ({})", n[0], n[1], n[2]);
            (name, i64::from(number))
        })
        .collect()
}

/// Read the native pre-solve family tables keyed by the one-based `IB Curve Number`.
/// The HDF links that number to the internal boundary through NODE2NRC.
pub fn read_families(bundle: &Bundle) -> Result<BTreeMap<i64, RatingFamily>, Refusal> {
    read_family_tables(bundle)?.into_values().collect()
}

/// One result per property table, keyed by its full HDF path. Keeping errors attached to their
/// own tables lets the 2D reader diagnose every bridge without parsing error messages.
pub type FamilyTables = BTreeMap<String, Result<(i64, RatingFamily), Refusal>>;

pub fn read_family_tables(bundle: &Bundle) -> Result<FamilyTables, Refusal> {
    let h = &bundle.h5;
    let mut tables = FamilyTables::new();
    if !h.exists(TABLES)? {
        return Ok(tables);
    }
    let (groups, datasets) = h.members(TABLES)?;
    if !datasets.is_empty() {
        return Err(Refusal::invalid(
            "structure property tables: expected family groups",
        ));
    }
    let numbers = crossing_numbers(h)?;
    let read = |group: &str| -> Result<(i64, RatingFamily), Refusal> {
        let path = format!("{TABLES}/{group}");
        let attrs = h.attrs(&path)?;
        // Deleting a crossing renumbers the lookup but leaves the other tables' attributes.
        let id = numbers
            .get(group)
            .copied()
            .or_else(|| attrs.get("IB Curve Number").and_then(|a| a.as_i64()))
            .filter(|&n| n > 0)
            .ok_or_else(|| Refusal::invalid(format!("{path}: missing IB Curve Number")))?;
        Ok((id, read_family(h, group)?))
    };
    let mut owners = BTreeMap::new();
    for group in groups {
        let path = format!("{TABLES}/{group}");
        let result = read(&group);
        if let Ok((id, _)) = &result
            && let Some(first) = owners.insert(*id, path.clone())
        {
            let duplicate = |name: &str| {
                Err(Refusal::invalid(format!(
                    "{name}: duplicate IB Curve Number {id}"
                )))
            };
            tables.insert(first.clone(), duplicate(&first));
            tables.insert(path.clone(), duplicate(&path));
        } else {
            tables.insert(path, result);
        }
    }
    Ok(tables)
}

pub(crate) fn read_family(
    h: &fast_unsteady_bundle::hdf::H5,
    name: &str,
) -> Result<RatingFamily, Refusal> {
    let path = format!("{TABLES}/{name}");
    let (ishape, info) = h.i32_array(&format!("{path}/Info"))?;
    let (vshape, values) = h.f32_array(&format!("{path}/Values"))?;
    if ishape.len() != 2 || ishape[1] != 2 || vshape.len() != 2 || vshape[1] != 2 {
        return Err(Refusal::invalid(format!(
            "{path}: expected two columns in Info and Values"
        )));
    }
    decode(&info, &values)
        .ok_or_else(|| Refusal::invalid(format!("{path}: invalid or unsupported rating family")))
}

fn decode(info: &[i32], values: &[f32]) -> Option<RatingFamily> {
    let mut curves = Vec::new();
    let mut next_start = 0;
    for row in info.as_chunks::<2>().0 {
        let start = usize::try_from(row[0]).ok()?;
        let count = usize::try_from(row[1]).ok()?;
        if start != next_start || count == 0 {
            return None;
        }
        let start_values = start.checked_mul(2)?;
        next_start = start.checked_add(count)?;
        let end_values = next_start.checked_mul(2)?;
        let curve: Vec<RatingPoint> = values
            .get(start_values..end_values)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| RatingPoint {
                flow: p[0],
                headwater: p[1],
            })
            .collect();
        if curve
            .iter()
            .any(|p| !p.flow.is_finite() || !p.headwater.is_finite())
            || curve.windows(2).any(|p| p[0].flow > p[1].flow)
        {
            return None;
        }
        curves.push(curve);
    }
    let mut curves = curves.into_iter();
    let free_flow = curves.next()?;
    let submerged: Vec<_> = curves.collect();
    if free_flow.len() < 2
        || free_flow.windows(2).any(|p| p[0].flow >= p[1].flow)
        || next_start.checked_mul(2)? != values.len()
        || submerged.iter().any(|curve| curve[0].flow != 0.0)
        || submerged
            .windows(2)
            .any(|curves| curves[0][0].headwater >= curves[1][0].headwater)
    {
        return None;
    }
    Some(RatingFamily {
        free_flow,
        submerged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lookup_numbers_a_family_by_the_place_of_its_crossing() {
        let node = |station: &str| vec!["Mill Creek".into(), "Upper".into(), station.into()];
        let nodes = [node("300"), node("250.5"), node("200"), node("150")];
        let numbers = super::numbers_by_crossing(&nodes, &[0, 1, 0, 2]);
        assert_eq!(numbers.len(), 2);
        assert_eq!(numbers["Mill Creek, Upper (250.5)"], 1);
        assert_eq!(numbers["Mill Creek, Upper (150)"], 2);
    }

    #[test]
    fn splits_packed_family_and_interpolates_free_headwater() {
        // The first four free-flow ordinates of JunctionHydraulics p01's Butte Cr. bridge.
        let info = [0, 4, 4, 2];
        let values = [
            0.0,
            70.01,
            2.752_719,
            71.074_75,
            6.881_797_3,
            71.873_87,
            16.516_314,
            72.243_4,
            0.0,
            70.467_026,
            0.376_619_43,
            70.489_97,
        ];
        let family = decode(&info, &values).unwrap();
        assert_eq!(family.submerged()[0][0].headwater, 70.467_026);
        let (head, slope) = family.free_headwater(5.0);
        assert_eq!(head.to_bits(), 71.509_68_f32.to_bits());
        assert_eq!(slope.to_bits(), 0.193_534_24_f32.to_bits());
        assert!(decode(&[0, 4, 5, 2], &values).is_none());
    }

    #[test]
    fn a_tailwater_above_the_free_headwater_and_below_the_curves_is_a_gap() {
        let family = RatingFamily::gap_example();
        // At 2,000 cfs the free headwater is 547.2 ft and the tailwater 547.9 ft.
        let gap = family.low_tailwater_gap(2000.0, 547.9).expect("in the gap");
        assert_eq!(gap.tailwater, 547.9);
        assert_eq!(gap.lowest_curve, 548.0);
        assert!((gap.free_headwater - 547.2).abs() < 1e-3, "{gap:?}");
    }

    #[test]
    fn below_the_lowest_curve_the_two_lowest_curves_are_extrapolated() {
        let family = RatingFamily::gap_example();
        // 2,000 cfs is below the lowest curve's last flow (3,000 cfs): the curves at 548 and
        // 552 ft are extrapolated down to a 547.9 ft tailwater.
        let s = family
            .low_tailwater_headwater(2000.0, 547.9)
            .expect("extrapolated");
        let free = family.free_headwater(2000.0).0;
        assert!(s.elevation > free, "{s:?} against {free}");
        let stepped = family.crossing_submerged_headwater(2000.0, 547.9, free, None, true);
        assert_eq!(stepped, Some(s));
        // Off, the default: no submerged entry below the lowest curve, and at that curve the
        // value of the curves themselves.
        assert_eq!(
            family.crossing_submerged_headwater(2000.0, 547.9, free, None, false),
            None
        );
        assert_eq!(
            family.crossing_submerged_headwater(2000.0, 548.0, free, None, false),
            family.submerged_headwater(2000.0, 548.0)
        );
        // At or above the lowest curve's last flow the free row is taken.
        assert_eq!(family.low_tailwater_headwater(3000.0, 547.9), None);
        assert_eq!(family.low_tailwater_headwater(3500.0, 540.0), None);
        assert_eq!(family.low_tailwater_headwater(f32::NAN, 547.9), None);
    }

    #[test]
    fn the_initial_headwater_is_the_largest_of_free_submerged_and_tailwater() {
        let family = RatingFamily::gap_example();
        let initial = |flow, tailwater| family.initial_headwater(flow, tailwater, true).unwrap();
        // Below the lowest curve and below its last flow: the extrapolated submerged value.
        let below = family.low_tailwater_headwater(2000.0, 547.9).unwrap();
        assert_eq!(initial(2000.0, 547.9), below.elevation.max(547.9));
        // Above every curve with the tailwater below the free headwater: the free headwater.
        assert_eq!(initial(20_000.0, 553.0), family.free_headwater(20_000.0).0);
        // A tailwater above everything else is the headwater.
        assert_eq!(initial(100.0, 560.0), 560.0);
        // Zero and reversed flow are states; the first free point keeps the minimum depth.
        assert_eq!(initial(0.0, 540.0), 544.0 + MINIMUM_INITIAL_DEPTH);
        assert_eq!(initial(-2000.0, 547.9), initial(2000.0, 547.9));
        assert_eq!(family.initial_headwater(f32::NAN, 547.9, true), None);
        // Off, the default: below the lowest curve the free headwater or the tailwater.
        assert_eq!(
            family.initial_headwater(2000.0, 547.9, false),
            Some(family.free_headwater(2000.0).0.max(547.9))
        );
    }

    /// Three submerged curves with keys 548, 550 and 552 ft.
    fn three_curves() -> RatingFamily {
        let point = |flow, headwater| RatingPoint { flow, headwater };
        RatingFamily {
            free_flow: vec![point(0.0, 544.0), point(10_000.0, 556.0)],
            submerged: vec![
                vec![point(0.0, 548.0), point(5000.0, 549.0)],
                vec![point(0.0, 550.0), point(5000.0, 552.0)],
                vec![point(0.0, 552.0), point(5000.0, 553.0)],
            ],
        }
    }

    #[test]
    fn only_actual_rating_limits_count_and_probing_does_not_move_the_pair() {
        let family = three_curves();
        let memory = Cell::new(3);
        let probe = |qu, qd, tw| family.outside_rating([qu, qd], tw, Some(&memory), true);
        let inside = OutsideRating::default();
        for tw in [548.0, 550.0, 552.0] {
            assert_eq!(probe(10_000.0, 5000.0, tw), inside);
        }
        assert_eq!(
            probe(10_001.0, 5001.0, 553.0),
            OutsideRating {
                free_flow: true,
                submerged_flow: true,
                high_tailwater: true,
                ..inside
            }
        );
        assert_eq!(
            probe(10_000.0, 4999.0, 547.0),
            OutsideRating {
                low_tailwater: true,
                ..inside
            }
        );
        // At the lower curve's end the solver switches to free flow.
        assert_eq!(probe(10_000.0, 5000.0, 547.0), inside);
        assert_eq!(family.outside_rating([1.0; 2], 547.0, None, false), inside);
        assert_eq!(memory.get(), 3);
    }

    #[test]
    fn a_shorter_lower_curve_counts_only_when_it_participates_in_the_blend() {
        let mut family = three_curves();
        family.submerged[0][1].flow = 3000.0;
        let flow = [100.0, 4000.0];
        assert!(
            family
                .outside_rating(flow, 549.0, None, true)
                .submerged_flow
        );
        assert_eq!(
            family.outside_rating(flow, 550.0, None, true),
            OutsideRating::default()
        );
        family.submerged.clear();
        assert_eq!(
            family.outside_rating(flow, 553.0, None, true),
            OutsideRating::default()
        );
        assert!(
            family
                .outside_rating([12_000.0, 1.0], 550.0, None, false)
                .free_flow
        );
    }

    #[test]
    fn a_stored_index_chooses_the_side_of_an_exact_tie() {
        let family = three_curves();
        let free = family.free_headwater(2000.0).0;
        let at = |stored: u32, tailwater: f32| {
            let index = Cell::new(stored);
            let value =
                family.crossing_submerged_headwater(2000.0, tailwater, free, Some(&index), true);
            (value.expect("in the family"), index.get())
        };
        // At the second key: from below the pair is (2,3), from above it is (1,2).
        let (up, up_index) = at(1, 550.0);
        let (down, down_index) = at(3, 550.0);
        assert_eq!((up_index, down_index), (3, 2));
        assert_ne!(up.tailwater_slope, down.tailwater_slope);
        // Unset searches as without an index, and away from a tie every index agrees.
        let stateless = family.submerged_headwater(2000.0, 550.0).unwrap();
        assert_eq!(at(0, 550.0).0, stateless);
        let away = family.submerged_headwater(2000.0, 551.0).unwrap();
        for stored in 0..=3 {
            assert_eq!(at(stored, 551.0), (away, 3), "stored {stored}");
        }
        // Outside the curves the stored index moves to the end pair.
        assert_eq!(at(3, 547.0).1, 2);
        assert_eq!(at(2, 553.0).1, 3);
        assert_eq!(family.seed_curve_index(547.0), 2);
        assert_eq!(family.seed_curve_index(553.0), 3);
    }

    #[test]
    fn the_pair_found_from_the_lowest_one_seeds_the_index_and_the_initial_condition() {
        let family = three_curves();
        for (tailwater, index) in [
            (547.0, 2),
            (549.0, 2),
            (550.0, 2),
            (551.0, 3),
            (552.0, 3),
            (553.0, 3),
        ] {
            assert_eq!(family.seed_curve_index(tailwater), index, "{tailwater}");
        }
        // With a fourth curve, a tailwater exactly on the third takes the pair above it.
        let mut four = three_curves();
        four.submerged.push(vec![
            RatingPoint {
                flow: 0.0,
                headwater: 554.0,
            },
            RatingPoint {
                flow: 5000.0,
                headwater: 555.0,
            },
        ]);
        assert_eq!(four.seed_curve_index(552.0), 4);
        // Exactly on the highest of more than two curves the initial condition leaves the
        // submerged value out; just below it, it does not.
        assert_eq!(family.initial_submerged(2000.0, 552.0, false), None);
        assert!(
            family
                .initial_submerged(2000.0, 552.0f32.next_down(), false)
                .is_some()
        );
        let mut two = three_curves();
        two.submerged.pop();
        assert!(two.initial_submerged(2000.0, 550.0, false).is_some());
        // At the lowest curve's key and last flow there is no submerged value.
        assert_eq!(family.initial_submerged(5000.0, 548.0, false), None);
    }

    #[test]
    fn the_index_stays_where_the_lowest_curve_is_exceeded() {
        let family = three_curves();
        let free = family.free_headwater(5000.0).0;
        for low_tailwater in [false, true] {
            let index = Cell::new(3);
            let value = family.crossing_submerged_headwater(
                5000.0,
                548.0,
                free,
                Some(&index),
                low_tailwater,
            );
            assert_eq!((value, index.get()), (None, 3), "{low_tailwater}");
            let value = family.crossing_submerged_headwater(
                4000.0,
                548.0,
                free,
                Some(&index),
                low_tailwater,
            );
            assert!(value.is_some() && index.get() == 2, "{low_tailwater}");
        }
    }

    #[test]
    fn the_direct_headwater_takes_no_maximum() {
        let family = three_curves();
        // Inside the family the value is the lookup's, also where the free curve is higher.
        let inside = family.submerged_headwater(4900.0, 548.2).unwrap();
        assert!(inside.elevation < family.free_headwater(4900.0).0);
        assert_eq!(family.direct_headwater(4900.0, 548.2), inside.elevation);
        // Above the upper curve's last flow the free curve is taken.
        assert_eq!(
            family.direct_headwater(8000.0, 549.0),
            family.free_headwater(8000.0).0
        );
        // Below the lowest curve: the extrapolation.
        let below = family.low_tailwater_headwater(2000.0, 547.0).unwrap();
        assert_eq!(family.direct_headwater(2000.0, 547.0), below.elevation);
    }

    #[test]
    fn the_66_bridge_headwater_extends_the_upper_curve_and_is_zero_below_the_lowest() {
        let family = three_curves();
        let [lowest, middle] = [&family.submerged[0], &family.submerged[1]];
        let ends = [lowest, middle].map(|curve| curve.last().unwrap().flow);
        let tailwater = 0.5 * (lowest[0].headwater + middle[0].headwater);
        // Within both curves it is the lookup of 7.0.2.
        let inside = 0.5 * ends[0].min(ends[1]);
        assert_eq!(
            family.hecras66_bridge_headwater(inside, tailwater),
            family.direct_headwater(inside, tailwater)
        );
        // Past both: the free-flow curve below, the extended middle curve above.
        let flow = 1.5 * ends[0].max(ends[1]);
        let free = family.free_headwater(flow).0;
        let extended = curve_headwater(middle, flow).unwrap().0;
        let head = family.hecras66_bridge_headwater(flow, tailwater);
        assert!((head - 0.5 * (free + extended)).abs() < 1e-3, "{head}");
        assert_eq!(family.direct_headwater(flow, tailwater), free);
        // At the lowest curve or below it.
        let low = lowest[0].headwater;
        assert_eq!(family.hecras66_bridge_headwater(ends[0], low), 0.0);
        assert_eq!(
            family.hecras66_bridge_headwater(inside, low),
            family.direct_headwater(inside, low)
        );
    }

    #[test]
    fn the_covered_states_are_not_a_gap() {
        let family = RatingFamily::gap_example();
        // Free flow controls: the free headwater (547.84 ft) is above the tailwater.
        assert_eq!(family.low_tailwater_gap(2400.0, 547.5), None);
        // Within the tolerance of the free headwater (547.52 ft).
        assert_eq!(family.low_tailwater_gap(2200.0, 547.55), None);
        // At and above the lowest submerged curve the family has an entry.
        assert_eq!(family.low_tailwater_gap(2000.0, 548.0), None);
        assert_eq!(family.low_tailwater_gap(2000.0, 550.0), None);
        // Inputs the lookup cannot use are not reported as a gap.
        assert_eq!(family.low_tailwater_gap(f32::NAN, 547.9), None);
        assert_eq!(family.low_tailwater_gap(2000.0, f32::INFINITY), None);
    }
}
