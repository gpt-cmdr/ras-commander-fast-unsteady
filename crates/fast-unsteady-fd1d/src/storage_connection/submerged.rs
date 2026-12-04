//! Interpolation of the preprocessor's family of fixed-tailwater rating curves.

#[derive(Debug, Clone)]
pub(super) struct Family {
    curves: Vec<Vec<[f32; 2]>>,
    /// For each adjacent pair, a common discharge axis and its two headwater elevations.
    pairs: Vec<Vec<[f32; 3]>>,
}

impl Family {
    pub(super) fn read(info: &[[i32; 2]], values: &[[f32; 2]]) -> Option<Self> {
        if info.len() < 2 {
            return None;
        }
        let curves = info
            .iter()
            .map(|&[first, count]| {
                let first = usize::try_from(first).ok()?;
                let count = usize::try_from(count).ok()?;
                let points = values.get(first..first.checked_add(count)?)?;
                (count >= 2
                    && points[0][0] == 0.0
                    && points.iter().flatten().all(|v| v.is_finite())
                    && points
                        .windows(2)
                        .all(|w| w[0][0] < w[1][0] && w[0][1] < w[1][1]))
                .then(|| points.to_vec())
            })
            .collect::<Option<Vec<_>>>()?;
        if curves.windows(2).any(|w| w[0][0][1] >= w[1][0][1]) {
            return None;
        }
        let pairs = curves
            .windows(2)
            .map(|curves| {
                let [left, right] = [&curves[0], &curves[1]];
                let mut q_values: Vec<_> = left.iter().chain(right).map(|p| p[0]).collect();
                q_values.sort_unstable_by(f32::total_cmp);
                q_values.dedup();
                q_values
                    .into_iter()
                    .map(|q| [q, stage_at_flow(left, q), stage_at_flow(right, q)])
                    .collect()
            })
            .collect();
        Some(Self { curves, pairs })
    }

    pub(super) fn discharge(&self, high: f32, low: f32) -> Option<(f32, [f32; 2])> {
        if low < self.curves[0][0][1] || low > self.curves.last()?[0][1] {
            return None;
        }
        let i = self
            .curves
            .partition_point(|points| points[0][1] < low)
            .max(1);
        let curves = [&self.curves[i - 1], &self.curves[i]];
        let [tl, tr] = curves.map(|points| points[0][1]);
        // Below the upper curve's tailwater, evaluate each curve at the same head drop.
        if high <= tr {
            let gap = high - low;
            let [(q0, d0), (q1, d1)] = curves.map(|points| flow_at_drop(points, gap));
            let left_weight = (tr - low) / (tr - tl);
            let right_weight = (low - tl) / (tr - tl);
            let d = d0 * left_weight + d1 * right_weight;
            return Some((q0 * left_weight + q1 * right_weight, [d, -d]));
        }

        let [ql, qr] = curves.map(|points| flow_at_stage(points, high).0);
        let downstream = (qr - ql) / (tr - tl);

        // Blend the headwater stages at each common discharge. Invert the resulting curve.
        let pair = &self.pairs[i - 1];
        let stage = |[_, zl, zr]: [f32; 3]| ((zr - zl) / (tr - tl)) * (low - tr) + zr;
        if high > stage(*pair.last()?) {
            return None;
        }
        let upper = pair.partition_point(|&point| stage(point) < high).max(1);
        let [left, right] = [pair[upper - 1], pair[upper]];
        let [z0, z1] = [stage(left), stage(right)];
        if z1 <= z0 {
            return None;
        }
        let upstream = (right[0] - left[0]) / (z1 - z0);
        Some((upstream * (high - z0) + left[0], [upstream, downstream]))
    }
}

fn stage_at_flow(points: &[[f32; 2]], q: f32) -> f32 {
    let i = points
        .partition_point(|p| p[0] < q)
        .clamp(1, points.len() - 1);
    let [[q0, z0], [q1, z1]] = [points[i - 1], points[i]];
    ((z1 - z0) / (q1 - q0)) * (q - q1) + z1
}

fn flow_at_stage(points: &[[f32; 2]], stage: f32) -> (f32, f32) {
    let i = points
        .partition_point(|p| p[1] < stage)
        .clamp(1, points.len() - 1);
    let [[q0, z0], [q1, z1]] = [points[i - 1], points[i]];
    let slope = (q1 - q0) / (z1 - z0);
    ((slope * (stage - z0) + q0).max(0.0), slope)
}

fn flow_at_drop(points: &[[f32; 2]], gap: f32) -> (f32, f32) {
    let stage = points[0][1] + gap;
    let i = points
        .partition_point(|p| p[1] < stage)
        .clamp(1, points.len() - 1);
    let [[q0, z0], [q1, z1]] = [points[i - 1], points[i]];
    let flow = crate::steady::section_hydraulics::interp_linear(z0, z1, stage, q0, q1);
    (flow, (q1 - q0) / (z1 - z0))
}
