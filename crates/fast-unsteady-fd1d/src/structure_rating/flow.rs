//! Stage-to-discharge evaluation for a rating family between level pools.

use super::{RatingFamily, RatingPoint};
use crate::structure_path::interpolate;

impl RatingFamily {
    /// Returns forward discharge and slopes with respect to headwater and tailwater.
    /// The caller handles connection direction and minimum pool elevations.
    pub(crate) fn pool_discharge(&self, headwater: f32, tailwater: f32) -> Option<(f32, [f32; 2])> {
        if !headwater.is_finite() || !tailwater.is_finite() || headwater < tailwater {
            return None;
        }
        if headwater <= self.free_flow[0].headwater {
            return Some((0.0, [0.0; 2]));
        }
        let (free_q, free_slope) = free_discharge(&self.free_flow, headwater)?;
        let free = (free_q, [free_slope, 0.0]);
        if tailwater < self.submerged.first()?.first()?.headwater
            || tailwater > self.submerged.last()?.first()?.headwater
        {
            return Some(free);
        }
        let [lo, hi] = self.tailwater_bracket(tailwater)?;
        if headwater > hi.last()?.headwater {
            return Some(free);
        }
        let lo_tail = lo[0].headwater;
        let hi_tail = hi[0].headwater;
        let tail_span = hi_tail - lo_tail;
        let near = (hi_tail - tailwater) / tail_span;
        let far = (tailwater - lo_tail) / tail_span;
        let (q, derivatives) = if hi_tail < headwater && headwater < lo.last()?.headwater {
            let (q, slope) = common_flow(lo, hi, headwater, near, far)?;
            let dqdt =
                (curve_discharge(hi, headwater)?.0 - curve_discharge(lo, headwater)?.0) / tail_span;
            (q, [slope, dqdt])
        } else {
            let head_difference = headwater - tailwater;
            let interpolate_curve = |c: &[RatingPoint]| {
                let z = c[0].headwater + head_difference;
                if z > c.last()?.headwater {
                    free_discharge(&self.free_flow, z)
                } else {
                    curve_discharge(c, z)
                }
            };
            let (lo_q, lo_slope) = interpolate_curve(lo)?;
            let (hi_q, hi_slope) = interpolate_curve(hi)?;
            let slope = near * lo_slope + far * hi_slope;
            (lo_q * near + hi_q * far, [slope, -slope])
        };
        Some(if q < free_q { (q, derivatives) } else { free })
    }
}

fn stage_interval(curve: &[RatingPoint], stage: f32) -> Option<[RatingPoint; 2]> {
    if curve.len() < 2 {
        return None;
    }
    let j = curve
        .partition_point(|p| p.headwater < stage)
        .clamp(1, curve.len() - 1);
    let lo = curve[j - 1];
    let hi = curve[j];
    (lo.headwater < hi.headwater).then_some([lo, hi])
}

fn free_discharge(curve: &[RatingPoint], stage: f32) -> Option<(f32, f32)> {
    let [lo, hi] = stage_interval(curve, stage)?;
    let slope = (hi.flow - lo.flow) / (hi.headwater - lo.headwater);
    Some((slope * (stage - lo.headwater) + lo.flow, slope))
}

fn curve_discharge(curve: &[RatingPoint], stage: f32) -> Option<(f32, f32)> {
    let [lo, hi] = stage_interval(curve, stage)?;
    let slope = (hi.flow - lo.flow) / (hi.headwater - lo.headwater);
    let j = curve.partition_point(|p| p.headwater < stage);
    if let Some(knot) = curve.get(j).filter(|k| k.headwater == stage) {
        let slope = match (curve.get(j.wrapping_sub(1)), curve.get(j + 1)) {
            (Some(a), Some(b)) if a.headwater < stage && b.headwater > stage => {
                let l = (knot.flow - a.flow) / (stage - a.headwater);
                let r = (b.flow - knot.flow) / (b.headwater - stage);
                (l + r) * 0.5
            }
            _ => slope,
        };
        return Some((knot.flow, slope));
    }
    Some((
        interpolate(lo.headwater, hi.headwater, stage, lo.flow, hi.flow),
        slope,
    ))
}

fn common_flow(
    lo: &[RatingPoint],
    hi: &[RatingPoint],
    stage: f32,
    near: f32,
    far: f32,
) -> Option<(f32, f32)> {
    let [_, next] = stage_interval(lo, stage)?;
    let mut q_upper = next.flow;
    let stage_at = |q| {
        let l = super::curve_headwater(lo, q)?.0;
        let r = super::curve_headwater(hi, q)?.0;
        Some(l * near + far * r)
    };
    let before = |c: &[RatingPoint], q| c.partition_point(|p| p.flow < q).saturating_sub(1);
    let mut z_upper = stage_at(q_upper)?;
    // Descend the union of flow knots until the adjacent blended stages enclose the query.
    for _ in 0..501 {
        let i = before(lo, q_upper);
        let j = before(hi, q_upper);
        let q_lower = lo[i].flow.max(hi[j].flow);
        let z_lower = stage_at(q_lower)?;
        if z_lower <= stage || q_lower == 0.0 || (i == 0 && j == 0) {
            let span = z_upper - z_lower;
            if span == 0.0 {
                return None;
            }
            let q = interpolate(z_upper, z_lower, stage, q_upper, q_lower);
            return Some((q, (q_upper - q_lower) / span));
        }
        if q_lower >= q_upper {
            return None;
        }
        q_upper = q_lower;
        z_upper = z_lower;
    }
    None
}

#[cfg(test)]
mod tests {
    use fast_unsteady_bundle::{Bundle, hdf::H5};
    use std::path::PathBuf;

    #[test]
    fn beaver_pool_rating_reproduces_coupling_terms() {
        let Some(root) = std::env::var_os("FAST_UNSTEADY_STRUCTURE_FIXTURES").map(PathBuf::from)
        else {
            return;
        };
        let path = root.join("capture/SC01/r2barrel/rating-transfer.tsv");
        let Ok(samples) = std::fs::read_to_string(path) else {
            return;
        };
        let bundle = Bundle::open(
            &root.join("bundles/SC01/n1/Beaver_LS_SAConn.p01.tmp.hdf"),
            None,
        )
        .unwrap();
        let curves = super::super::read_families(&bundle).unwrap();
        let mut mismatches = [0; 3];
        let mut count = 0;
        for row in samples.lines() {
            let words: Vec<_> = row
                .split_ascii_whitespace()
                .map(|word| word.parse::<u32>().unwrap())
                .collect();
            let [hw, tw, q_ref, dh_ref, dt_ref] = words[..] else {
                panic!("invalid rating transfer row");
            };
            let (q, [dh, dt]) = curves[&1]
                .pool_discharge(f32::from_bits(hw), f32::from_bits(tw))
                .unwrap();
            count += 1;
            for (i, (actual, expected)) in [q, dh, dt]
                .into_iter()
                .zip([q_ref, dh_ref, dt_ref])
                .enumerate()
            {
                if actual.to_bits() != expected {
                    mismatches[i] += 1;
                }
            }
        }
        assert!(count > 0);
        assert_eq!(mismatches, [0, 0, 0], "mismatches out of {count}");
    }

    #[test]
    fn beaver_pool_rating_reproduces_published_discharge() {
        let Some(root) = std::env::var_os("FAST_UNSTEADY_STRUCTURE_FIXTURES").map(PathBuf::from)
        else {
            return;
        };
        let bundle = Bundle::open(
            &root.join("bundles/SC01/n1/Beaver_LS_SAConn.p01.tmp.hdf"),
            None,
        )
        .unwrap();
        let native = H5::open(&root.join("runs/SC01/n1/Beaver_LS_SAConn.p01.hdf")).unwrap();
        let curves = super::super::read_families(&bundle).unwrap();
        let conns = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/\
                     SA 2D Area Conn";
        // The fixture has exactly one storage-area connection.
        let (groups, _) = native.members(conns).unwrap();
        let [connection] = groups.as_slice() else {
            panic!("expected one connection, found {groups:?}");
        };
        let (_, rows) = native
            .f32_array(&format!("{conns}/{connection}/Structure Variables"))
            .unwrap();
        assert_eq!(rows.len(), 97 * 5);
        for (i, r) in rows.as_chunks::<5>().0.iter().enumerate() {
            let (q, slopes) = curves[&1].pool_discharge(r[1], r[2]).unwrap();
            assert_eq!(q.to_bits(), r[0].to_bits(), "{connection} row {i}");
            assert!(slopes[0] > 0.0 && slopes[1] < 0.0);
        }
    }
}
