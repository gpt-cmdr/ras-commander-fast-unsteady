//! Conveyance of the reach-end cross section over the station ranges of its mapped 2D faces.
//!
//! A reach drained into a 2D area maps each perimeter face to a fraction range of the end
//! section (`Face Point Fraction Along XS`). [`XsSlices::weights`] gives each face the conveyance
//! of the section's ground between its two fractions at a water surface.
//!
//! The water may stand in several pools with dry ground between them. Within a face's range the
//! last pool of the whole section is a subsection of its own; the pools before it count as one.
//! Read off HEC-RAS 7.0.2 face velocities on derived BaldEagle p15: the shares agree to 2e-6 on
//! 4,680 steps with one to three pools in a range (docs/known-gaps.md,
//! `geometry.direct_1d_2d_interface`).

/// Manning constant in English units.
const MANNING_K: f64 = 1.486;

/// The end section's ground and roughness, cut at the mapped face fractions.
#[derive(Debug, Clone)]
pub struct XsSlices {
    /// Ground points (station, elevation), ordered by station.
    ground: Vec<(f64, f64)>,
    /// Manning's n breaks (station where the value starts, n), ordered by station.
    roughness: Vec<(f64, f64)>,
    /// Face cut stations: face `j` spans `cuts[j]..cuts[j + 1]`.
    cuts: Vec<f64>,
}

impl XsSlices {
    /// Build from the section's ground points, n breaks and the face fractions along it.
    pub fn new(
        ground: Vec<(f64, f64)>,
        roughness: Vec<(f64, f64)>,
        fractions: &[f64],
    ) -> Result<Self, String> {
        let (Some(first), Some(last)) = (ground.first(), ground.last()) else {
            return Err("reach-end section has no ground points".into());
        };
        if roughness.is_empty()
            || roughness.iter().any(|&(_, n)| !(n.is_finite() && n > 0.0))
            || ground.windows(2).any(|w| w[1].0 < w[0].0)
            || roughness.windows(2).any(|w| w[1].0 < w[0].0)
            || fractions.len() < 2
        {
            return Err("invalid reach-end section ground, roughness or face fractions".into());
        }
        let (s0, s1) = (first.0, last.0);
        let cuts = fractions.iter().map(|f| s0 + f * (s1 - s0)).collect();
        Ok(Self {
            ground,
            roughness,
            cuts,
        })
    }

    /// The number of faces the cuts delimit.
    pub fn faces(&self) -> usize {
        self.cuts.len() - 1
    }

    fn ground_at(&self, station: f64) -> f64 {
        let g = &self.ground;
        if station <= g[0].0 {
            return g[0].1;
        }
        let k = g.partition_point(|p| p.0 <= station);
        if k >= g.len() {
            return g[g.len() - 1].1;
        }
        let (a, b) = (g[k - 1], g[k]);
        if b.0 == a.0 {
            b.1
        } else {
            a.1 + (b.1 - a.1) * (station - a.0) / (b.0 - a.0)
        }
    }

    fn n_at(&self, station: f64) -> f64 {
        let k = self.roughness.partition_point(|p| p.0 <= station);
        self.roughness[k.saturating_sub(1)].1
    }

    /// The station of the last dry ground point before the last pool at `ws`, or negative infinity
    /// when no dry point lies before it.
    fn last_pool_start(&self, ws: f64) -> f64 {
        let wet = |p: &(f64, f64)| p.1 < ws;
        let end = self.ground.iter().rposition(wet).unwrap_or(0);
        self.ground[..end]
            .iter()
            .rfind(|p| !wet(p))
            .map_or(f64::NEG_INFINITY, |p| p.0)
    }

    /// The conveyance of the ground between stations `a` and `b` below `ws`, summed over the
    /// roughness regions it crosses, with the ground from station `last_pool` on apart.
    fn slice(&self, a: f64, b: f64, ws: f64, last_pool: f64) -> f64 {
        if b <= a {
            return 0.0;
        }
        let mut stations: Vec<f64> = std::iter::once(a)
            .chain(self.ground.iter().map(|p| p.0).filter(|&s| s > a && s < b))
            .chain(
                self.roughness
                    .iter()
                    .map(|p| p.0)
                    .filter(|&s| s > a && s < b),
            )
            .chain(std::iter::once(b))
            .collect();
        stations.sort_by(f64::total_cmp);
        stations.dedup();
        // ((n, in the last pool), area, wetted perimeter) per region, in the order met.
        let mut regions: Vec<((f64, bool), f64, f64)> = Vec::new();
        for w in stations.windows(2) {
            let (mut x0, mut x1) = (w[0], w[1]);
            let (mut z0, mut z1) = (self.ground_at(x0), self.ground_at(x1));
            let (mut d0, mut d1) = (ws - z0, ws - z1);
            if d0 <= 0.0 && d1 <= 0.0 {
                continue;
            }
            if d0 < 0.0 || d1 < 0.0 {
                let t = d0 / (d0 - d1);
                let xm = x0 + t * (x1 - x0);
                if d0 < 0.0 {
                    (x0, z0, d0) = (xm, ws, 0.0);
                } else {
                    (x1, z1, d1) = (xm, ws, 0.0);
                }
            }
            let area = 0.5 * (d0 + d1) * (x1 - x0);
            let perimeter = (x1 - x0).hypot(z1 - z0);
            let region = (self.n_at(0.5 * (x0 + x1)), w[0] >= last_pool);
            match regions.iter_mut().find(|r| r.0 == region) {
                Some(r) => {
                    r.1 += area;
                    r.2 += perimeter;
                }
                None => regions.push((region, area, perimeter)),
            }
        }
        regions
            .iter()
            .filter(|r| r.2 > 0.0 && r.1 > 0.0)
            .map(|&((n, _), a, p)| MANNING_K / n * a * (a / p).powf(2.0 / 3.0))
            .sum()
    }

    /// Each face's conveyance share of the section at water surface `ws`; `None` when the
    /// section is dry at `ws`.
    pub fn weights(&self, ws: f64) -> Option<Vec<f64>> {
        let last_pool = self.last_pool_start(ws);
        let k: Vec<f64> = self
            .cuts
            .windows(2)
            .map(|w| self.slice(w[0], w[1], ws, last_pool))
            .collect();
        let total: f64 = k.iter().sum();
        (total > 0.0).then(|| k.iter().map(|v| v / total).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_channel_splits_evenly_and_dry_faces_take_none() {
        let ground = vec![(0.0, 10.0), (10.0, 0.0), (20.0, 10.0), (40.0, 10.0)];
        let slices =
            XsSlices::new(ground, vec![(0.0, 0.05)], &[0.0, 0.25, 0.5, 1.0]).expect("slices");
        let w = slices.weights(5.0).expect("wet");
        assert_eq!(slices.faces(), 3);
        assert!((w[0] - 0.5).abs() < 1e-12 && (w[1] - 0.5).abs() < 1e-12);
        assert_eq!(w[2], 0.0);
        assert!(slices.weights(-1.0).is_none());
    }

    /// V-shaped pools with beds at 0, 4 and 6 and dry ground at 10 between them.
    #[test]
    fn only_the_last_pool_of_the_section_is_a_subsection_of_its_own() {
        let bed = |x: f64, z: f64| [(x, 10.0), (x + 10.0, z), (x + 20.0, 10.0)];
        let ground: Vec<_> = [(0.0, 0.0), (30.0, 4.0), (60.0, 6.0)]
            .into_iter()
            .flat_map(|(x, z)| bed(x, z))
            .collect();
        // Area and wetted perimeter of a pool filled to 8.
        let pool = |z: f64| {
            let (depth, half) = (8.0 - z, 10.0 * (8.0 - z) / (10.0 - z));
            (depth * half, 2.0 * f64::hypot(depth, half))
        };
        let k = |pools: &[(f64, f64)]| {
            let (a, p) = pools.iter().fold((0.0, 0.0), |s, q| (s.0 + q.0, s.1 + q.1));
            a * (a / p).powf(2.0 / 3.0)
        };
        let (first, second, last) = (pool(0.0), pool(4.0), pool(6.0));
        // The faces' ranges: the first two pools and the last one, or the last two in one range.
        for (cut, expected) in [
            (55.0, [k(&[first, second]), k(&[last])]),
            (25.0, [k(&[first]), k(&[second]) + k(&[last])]),
        ] {
            let fractions = [0.0, cut / 80.0, 1.0];
            let slices = XsSlices::new(ground.clone(), vec![(0.0, 0.05)], &fractions).unwrap();
            let share = expected[0] / (expected[0] + expected[1]);
            let w = slices.weights(8.0).unwrap();
            assert!((w[0] - share).abs() < 1e-12, "{cut}: {w:?}, {share}");
        }
        let slices = XsSlices::new(ground, vec![(0.0, 0.05)], &[0.0, 0.5, 1.0]).unwrap();
        assert_eq!(slices.last_pool_start(8.0), 60.0);
        assert_eq!(slices.last_pool_start(11.0), f64::NEG_INFINITY);
    }
}
