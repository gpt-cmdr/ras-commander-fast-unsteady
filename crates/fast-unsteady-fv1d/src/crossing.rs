//! Rating response for bridge and culvert face pairs.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::{
    Refusal,
    structure_rating::{RatingFamily, RatingPoint, read_families, read_river_boundaries},
};

use crate::grid::Grid;
use crate::momentum::FrictionZones;

pub struct Crossing {
    /// Cross-section faces in the direction of forward flow, zero based.
    pub faces: [usize; 2],
    /// Cells on either side of the upstream face, in rating argument order.
    pub stage_cells: [usize; 2],
    pub(crate) schematic_node: usize,
    family: RatingFamily,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RatingResponse {
    pub flow_cfs: f32,
    pub d_flow_d_headwater: f32,
    pub d_flow_d_tailwater: f32,
}

impl RatingResponse {
    /// Blend increasing discharges toward the original steady flow during warm-up.
    pub fn with_warmup_flow(mut self, initial_flow_cfs: f32, initial_weight: f32) -> Self {
        if initial_weight > 0.0 && self.flow_cfs > initial_flow_cfs {
            self.flow_cfs =
                initial_weight * initial_flow_cfs + (1.0 - initial_weight) * self.flow_cfs;
        }
        self
    }

    /// Resolves the rated face's attenuation using the trial stage gradient
    /// and the difference between departure and accepted velocities.
    pub fn momentum_multiplier(
        self,
        zones: FrictionZones,
        dual_lengths_ft: [f64; 3],
        trial_stages_ft: [f64; 2],
        [previous_velocity, departure_velocity]: [f64; 2],
        gravity_step_ft_s: f64,
        base_multiplier: f64,
    ) -> f64 {
        let [channel, left, right] = zones.area_ft2;
        let area = (channel + left) + right;
        let flow = f64::from(self.flow_cfs);
        let gradient = zones.gradient_volume(dual_lengths_ft, trial_stages_ft);
        let denominator =
            (gravity_step_ft_s * gradient + flow) + (departure_velocity - previous_velocity) * area;
        if denominator.abs() < 1e-10 {
            return base_multiplier;
        }
        let ratio = (flow / denominator) / base_multiplier.max(1e-10);
        let correction = if base_multiplier.abs() < 1e-10 || ratio < 0.0 {
            1.0
        } else {
            ratio.min(10.0)
        };
        correction * base_multiplier
    }

    /// The native solver checks the outer stage tolerance when a crossing flow remains out of balance.
    pub fn checks_outer_stage(self, upstream_face_flow_cfs: f32) -> bool {
        self.flow_cfs > 0.0001
            && (self.flow_cfs - upstream_face_flow_cfs).abs() / self.flow_cfs > 0.001
    }
}

/// Join the pre-solve rating curves to the existing FV face pairs.
pub fn read_crossings(bundle: &Bundle, grid: &Grid) -> Result<Vec<Crossing>, Refusal> {
    let boundaries = read_river_boundaries(bundle)?;
    if boundaries.is_empty() {
        return Ok(Vec::new());
    }
    let families = read_families(bundle)?;
    boundaries
        .into_iter()
        .map(|boundary| {
            let faces = [boundary.upstream, boundary.downstream];
            let upstream_face = grid.faces().get(faces[0]).ok_or_else(|| {
                Refusal::invalid("Q1D crossing upstream face is outside the grid")
            })?;
            let (headwater_cell, tailwater_cell) = upstream_face
                .upstream
                .zip(upstream_face.downstream)
                .ok_or_else(|| Refusal::invalid("Q1D crossing requires two real stage cells"))?;
            if grid.faces().get(faces[1]).and_then(|face| face.upstream) != Some(tailwater_cell) {
                return Err(Refusal::invalid("Q1D crossing faces do not share a cell"));
            }
            let family = families.get(&boundary.family_number).ok_or_else(|| {
                Refusal::invalid(format!("missing rating family {}", boundary.family_number))
            })?;
            if std::iter::once(family.free_flow())
                .chain(family.submerged().iter().map(Vec::as_slice))
                .any(|curve| curve.windows(2).any(|p| p[0].headwater > p[1].headwater))
            {
                return Err(Refusal::unsupported(
                    "geometry.internal_boundary",
                    "Q1D crossing curve headwater decreases along the flow axis",
                    "P3",
                ));
            }
            Ok(Crossing {
                faces,
                stage_cells: [headwater_cell, tailwater_cell],
                schematic_node: boundary.schematic_node,
                family: family.clone(),
            })
        })
        .collect()
}

impl Crossing {
    /// Cross-section node values that native's per-pass crossing routine leaves
    /// behind: the single-precision headwater and tailwater cell stages and the
    /// upstream face discharge entering the pass.
    ///
    /// Native writes them only when either stage cell is above its bed, so dry
    /// crossings keep the previous node values.
    pub(crate) fn pass_node_values(
        &self,
        grid: &Grid,
        cell_stage_ft: &[f64],
        face_discharge_cfs: &[f64],
    ) -> Option<[f32; 3]> {
        let wet = self.stage_cells.iter().any(|&cell| {
            grid.cells()
                .get(cell)
                .and_then(|table| table.rows().first())
                .is_some_and(|bed| bed.elevation < cell_stage_ft[cell])
        });
        wet.then(|| {
            let [head, tail] = self.stage_cells;
            [
                cell_stage_ft[head] as f32,
                cell_stage_ft[tail] as f32,
                face_discharge_cfs[self.faces[0]] as f32,
            ]
        })
    }

    /// Evaluate the rating using the two trial cell stages.
    pub fn response_at_cells(&self, trial_stage_ft: &[f64]) -> Option<RatingResponse> {
        let [head, tail] = self.stage_cells;
        self.response(
            *trial_stage_ft.get(head)? as f32,
            *trial_stage_ft.get(tail)? as f32,
        )
    }

    /// Evaluate the magnitude and stage derivatives in high-to-low stage order.
    pub fn response(&self, first_stage: f32, second_stage: f32) -> Option<RatingResponse> {
        if !first_stage.is_finite() || !second_stage.is_finite() {
            return None;
        }
        let headwater = first_stage.max(second_stage);
        let tailwater = first_stage.min(second_stage);
        let free = self.family.free_flow();
        if headwater <= free.first()?.headwater {
            return Some(RatingResponse::default());
        }
        let (flow, slope) = invert(free, headwater, Anchor::Lower)?;
        Some(
            self.submerged_response(headwater, tailwater)
                .unwrap_or(RatingResponse {
                    flow_cfs: flow,
                    d_flow_d_headwater: slope,
                    d_flow_d_tailwater: 0.0,
                }),
        )
    }

    pub fn submerged_response_at_cells(&self, trial_stage_ft: &[f64]) -> Option<RatingResponse> {
        let [head, tail] = self.stage_cells;
        self.submerged_response(
            *trial_stage_ft.get(head)? as f32,
            *trial_stage_ft.get(tail)? as f32,
        )
    }

    /// Evaluate the transient submerged branch. Other flow regimes return `None`.
    pub fn submerged_response(&self, headwater: f32, tailwater: f32) -> Option<RatingResponse> {
        if !headwater.is_finite() || !tailwater.is_finite() || headwater < tailwater {
            return None;
        }
        let curves = self.family.submerged();
        let first = curves.first()?[0].headwater;
        let last = curves.last()?[0].headwater;
        if curves.len() < 2 || tailwater < first || tailwater > last {
            return None;
        }
        let upper = curves
            .partition_point(|curve| curve[0].headwater < tailwater)
            .clamp(1, curves.len() - 1);
        let [left, right] = [&curves[upper - 1][..], &curves[upper][..]];
        if headwater > right.last()?.headwater {
            return None;
        }
        let [lo, hi] = [left[0].headwater, right[0].headwater];
        let width = hi - lo;
        let w0 = (hi - tailwater) / width;
        let w1 = (tailwater - lo) / width;
        let blend = |a, b| w0 * a + w1 * b;

        let response = if hi >= headwater || left.last()?.headwater <= headwater {
            // The two curves are sampled at the same drop above their own tailwater.
            let drop = headwater - tailwater;
            let (q0, slope0) = invert(left, drop + lo, Anchor::Upper)?;
            let (q1, slope1) = invert(right, drop + hi, Anchor::Upper)?;
            let slope = blend(slope0, slope1);
            RatingResponse {
                flow_cfs: blend(q0, q1),
                d_flow_d_headwater: slope,
                d_flow_d_tailwater: -slope,
            }
        } else {
            // Blend headwater at the shared discharge knots before inverting the result.
            let mut knots: Vec<f32> = left.iter().chain(right).map(|point| point.flow).collect();
            knots.sort_unstable_by(f32::total_cmp);
            knots.dedup();
            let curve: Vec<_> = knots
                .into_iter()
                .map(|flow| {
                    Some(RatingPoint {
                        flow,
                        headwater: blend(head_at_flow(left, flow)?, head_at_flow(right, flow)?),
                    })
                })
                .collect::<Option<_>>()?;
            if curve.windows(2).any(|p| p[0].headwater > p[1].headwater) {
                return None;
            }
            // Native walks the common discharge knots downward and interpolates
            // from the lower discharge. It multiplies the differences before dividing.
            let (flow, slope) = invert(&curve, headwater, Anchor::LowerProduct)?;
            let (q0, _) = invert(left, headwater, Anchor::Upper)?;
            let (q1, _) = invert(right, headwater, Anchor::Upper)?;
            RatingResponse {
                flow_cfs: flow,
                d_flow_d_headwater: slope,
                d_flow_d_tailwater: (q1 - q0) / width,
            }
        };
        let (free_flow, _) = invert(self.family.free_flow(), headwater, Anchor::Lower)?;
        (response.flow_cfs < free_flow
            && response.d_flow_d_headwater.is_finite()
            && response.d_flow_d_tailwater.is_finite())
        .then_some(response)
    }
}

#[derive(Clone, Copy)]
enum Anchor {
    Lower,
    LowerProduct,
    Upper,
}

fn invert(curve: &[RatingPoint], headwater: f32, anchor: Anchor) -> Option<(f32, f32)> {
    interpolate(curve, headwater, |p| (p.headwater, p.flow), anchor)
}

fn head_at_flow(curve: &[RatingPoint], flow: f32) -> Option<f32> {
    interpolate(curve, flow, |p| (p.flow, p.headwater), Anchor::Lower).map(|(head, _)| head)
}

fn interpolate(
    curve: &[RatingPoint],
    query: f32,
    coordinates: impl Fn(RatingPoint) -> (f32, f32),
    anchor: Anchor,
) -> Option<(f32, f32)> {
    if curve.len() < 2 {
        return None;
    }
    let upper = curve
        .partition_point(|&point| coordinates(point).0 < query)
        .clamp(1, curve.len() - 1);
    let (x0, y0) = coordinates(curve[upper - 1]);
    let (x1, y1) = coordinates(curve[upper]);
    if x0 >= x1 {
        return None;
    }
    let slope = (y1 - y0) / (x1 - x0);
    let value = match anchor {
        Anchor::Lower => (query - x0) * slope + y0,
        Anchor::LowerProduct => ((query - x0) * (y1 - y0)) / (x1 - x0) + y0,
        Anchor::Upper => ((x1 - query) * (y1 - y0)) / (x0 - x1) + y1,
    };
    (value.is_finite() && slope.is_finite()).then_some((value, slope))
}
