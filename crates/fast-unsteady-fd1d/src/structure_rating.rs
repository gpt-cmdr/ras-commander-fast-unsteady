//! Bridge and culvert families made by the geometry preprocessor.

use crate::Refusal;
use fast_unsteady_bundle::Bundle;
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

/// In-range interpolation of the submerged family at a prescribed flow and tailwater.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubmergedHeadwater {
    pub elevation: f32,
    pub flow_slope: f32,
    pub tailwater_slope: f32,
}

impl RatingFamily {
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

    /// Submerged headwater from the tailwater rating curves. Above the highest tailwater curve
    /// the outer two curves are extrapolated; when that headwater exceeds the free-flow
    /// headwater, it is replaced with the tailwater and zero slopes (no head loss). `free` is
    /// the free-flow headwater at the same section.
    pub(crate) fn crossing_submerged_headwater(
        &self,
        flow: f32,
        tailwater: f32,
        free: f32,
    ) -> Option<SubmergedHeadwater> {
        let n = self.submerged.len();
        if n >= 2 && tailwater > self.submerged[n - 1][0].headwater {
            let s = self.submerged_from_bracket(
                flow,
                tailwater,
                &self.submerged[n - 2],
                &self.submerged[n - 1],
            )?;
            return Some(if s.elevation > free {
                SubmergedHeadwater {
                    elevation: tailwater,
                    flow_slope: 0.0,
                    tailwater_slope: 0.0,
                }
            } else {
                s
            });
        }
        self.submerged_headwater(flow, tailwater)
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

    pub(crate) fn initial_headwater(&self, flow: f32, tailwater: f32) -> Option<f32> {
        if flow < 0.001 || !flow.is_finite() || !tailwater.is_finite() {
            return None;
        }
        let free = self.free_headwater(flow).0;
        if tailwater < self.submerged.first()?.first()?.headwater {
            return Some(free);
        }
        if tailwater > self.submerged.last()?.first()?.headwater && tailwater >= free {
            return Some(tailwater);
        }
        let [left, right] = self.tailwater_bracket(tailwater)?;
        // The low-tailwater curves can end below the prescribed flow. In that case the
        // free-flow control supplies the headwater, as in the Beav_Culvert initial profile.
        if tailwater < free && flow > right.last()?.flow {
            return Some(free);
        }
        self.submerged_from_bracket(flow, tailwater, left, right)
            .map(|s| free.max(s.elevation))
    }

    /// The preprocessor's free-flow headwater and its slope with respect to discharge.
    /// The line is anchored at the lower ordinate and uses the end segment outside the range.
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

/// Returns exact-knot elevations with the adjacent slopes averaged; `None` when the flow matches
/// a repeated knot.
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

/// Read the native pre-solve family tables keyed by the one-based `IB Curve Number`.
/// The HDF links that number to the internal boundary through NODE2NRC.
pub fn read_families(bundle: &Bundle) -> Result<BTreeMap<i64, RatingFamily>, Refusal> {
    let h = &bundle.h5;
    let mut out = BTreeMap::new();
    if !h.exists(TABLES)? {
        return Ok(out);
    }
    let (groups, datasets) = h.members(TABLES)?;
    if !datasets.is_empty() {
        return Err(Refusal::invalid(
            "structure property tables: expected family groups",
        ));
    }
    for group in groups {
        let path = format!("{TABLES}/{group}");
        let attrs = h.attrs(&path)?;
        let id = attrs
            .get("IB Curve Number")
            .and_then(|a| a.as_i64())
            .filter(|&n| n > 0)
            .ok_or_else(|| Refusal::invalid(format!("{path}: missing IB Curve Number")))?;
        let family = read_family(h, &group)?;
        if out.insert(id, family).is_some() {
            return Err(Refusal::invalid(format!(
                "{path}: duplicate IB Curve Number {id}"
            )));
        }
    }
    Ok(out)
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
}
