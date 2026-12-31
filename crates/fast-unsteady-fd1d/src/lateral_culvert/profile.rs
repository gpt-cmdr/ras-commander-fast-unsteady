//! Barrel geometry and direct-step energy profiles.

use super::{Barrel, CIRCLE_PI, Control, Shape};
use crate::{
    libm::{asinf, cosf, powf},
    structure_path::interpolate,
};

#[derive(Clone, Copy)]
pub(super) struct Grade {
    pub(super) stage: f32,
    pub(super) area: [f32; 2],
    pub(super) inlet_control: bool,
    pub(super) full: bool,
    /// Depth at the barrel inlet on the outlet-control profile.
    pub(super) inlet_depth: f32,
}

#[derive(Clone, Copy)]
struct Section {
    area: f32,
    radius: f32,
    width: f32,
}

enum InletProfile {
    Open(f32),
    Pressurized { open_length: f32 },
}

fn area_cube(area: f32) -> f32 {
    let a = f64::from(area);
    (a * a * a) as f32
}

impl Barrel {
    fn circular_section(&self, depth: f32) -> Section {
        let diameter = self.diameter;
        let radius = diameter * 0.5;
        let ordinate = depth.min(diameter) - radius;
        let angle = asinf(ordinate / radius);
        let arc = (angle + angle) + CIRCLE_PI;
        let width = diameter * cosf(angle, self.lateral_6_6);
        let area = (arc * 0.5) * (radius * radius) + (width * 0.5) * ordinate;
        Section {
            area,
            radius: area / (radius * arc),
            width,
        }
    }

    fn section(&self, depth: f32) -> Section {
        match self.shape {
            Shape::Circular | Shape::CircularCmp => self.circular_section(depth),
            Shape::Rectangular { width } => {
                let y = depth.min(self.diameter);
                let area = width * y;
                let mut perimeter = width + y + y;
                if depth >= self.diameter {
                    perimeter += width;
                }
                Section {
                    area,
                    radius: area / perimeter,
                    width,
                }
            }
        }
    }

    fn inlet_coefficients(&self) -> [f32; 4] {
        self.inlet
    }

    fn critical_depth(&self, flow: f32) -> f32 {
        if let Shape::Rectangular { width } = self.shape {
            return self.diameter.min(powf(
                (flow * flow) / ((width * width) * self.gravity),
                1.0 / 3.0,
            ));
        }
        let critical_flow = (flow * flow) / self.gravity;
        let upper = self.diameter * 0.938;
        let limit = self.circular_section(upper);
        if 1.01 * critical_flow > area_cube(limit.area) / limit.width {
            return self.diameter;
        }
        let mut depth = (1.01 / powf(self.diameter, 0.26)) * powf(critical_flow, 0.25);
        let mut reaches_upper = 0;
        if depth < self.diameter {
            for _ in 0..10 {
                let shifted = self.circular_section(depth + 0.001);
                let current = self.circular_section(depth);
                let area_slope = (shifted.area - current.area) / 0.001;
                let width_slope = (shifted.width - current.width) / 0.001;
                let residual = area_cube(current.area) - current.width * critical_flow;
                let derivative =
                    (current.area * current.area) * 3.0 * area_slope - width_slope * critical_flow;
                let next = depth - residual / derivative;
                if next < 0.01 {
                    break;
                }
                if next <= upper {
                    if (next - depth).abs() <= 0.01 {
                        return next;
                    }
                    depth = next;
                } else {
                    reaches_upper += 1;
                    if reaches_upper > 2 {
                        break;
                    }
                    depth = upper;
                }
            }
        }
        let mut increment = self.diameter * 0.5;
        depth = increment;
        for _ in 0..29 {
            if increment <= 0.01 {
                return if increment < 0.01 {
                    depth
                } else {
                    self.diameter
                };
            }
            let section = self.circular_section(depth);
            let residual = critical_flow - area_cube(section.area) / section.width;
            increment *= 0.5;
            if residual >= 0.0 {
                depth += increment;
            } else {
                depth -= increment;
            }
        }
        self.diameter
    }

    fn velocity_head(&self, velocity: f32) -> f32 {
        (velocity * velocity) / self.double_gravity
    }

    fn direct_step(
        &self,
        flow: f32,
        outlet_depth: f32,
        bed_slope: f32,
        critical: f32,
        full_distance: Option<f32>,
    ) -> InletProfile {
        let properties = |depth| {
            let section = self.section(depth);
            let velocity = flow / section.area;
            let nv = self.roughness * velocity;
            let friction = (nv * nv) / (2.207_955 * powf(section.radius, 4.0 / 3.0));
            (depth + self.velocity_head(velocity), friction)
        };
        let (mut prev_energy, mut prev_friction) = properties(outlet_depth);
        let mut depth = outlet_depth;
        let mut distance = full_distance.unwrap_or(0.0);
        let mut step =
            (((self.invert - self.outlet_invert).abs() + self.diameter) / 400.0).max(0.02);
        if bed_slope > prev_friction {
            step = -step;
        }
        let first_step = if full_distance.is_some() {
            -(self.diameter - self.diameter * 0.938)
        } else {
            step
        };
        for i in 0..503 {
            let next = depth + if i == 0 { first_step } else { step };
            if next >= self.diameter {
                return InletProfile::Pressurized {
                    open_length: distance,
                };
            }
            if next <= critical {
                return InletProfile::Open(critical);
            }
            let (energy, friction) = properties(next);
            let average_friction = (friction + prev_friction) * 0.5;
            let dx = (prev_energy - energy) / (bed_slope - average_friction);
            if !(dx.is_finite() && dx > 0.0) {
                return InletProfile::Open(critical);
            }
            distance += dx;
            if distance >= self.length {
                return InletProfile::Open(
                    depth + (next - depth) * ((self.length + dx) - distance) / dx,
                );
            }
            (prev_energy, prev_friction) = (energy, friction);
            depth = next;
        }
        InletProfile::Open(critical)
    }

    pub(super) fn seed_flows(&self, headwater: f32, tailwater: f32, barrels: f32) -> [f32; 2] {
        let depth = headwater - self.invert;
        let area = self.section(depth).area;
        let [k, m, c, y] = self.inlet_coefficients();
        let root_d = powf(self.diameter, 0.5);
        let free = (0.7 * 8.02) * area * powf(headwater - tailwater, 0.5);
        let unsubmerged = (root_d * area) * powf(depth / (k * self.diameter), 1.0 / m);
        let submerged = powf(
            (((depth / self.diameter - y) - 0.5 * self.bed_slope) / c).abs() * self.diameter,
            0.5,
        ) * area;
        let score = submerged / (root_d * area);
        let (first, upper, score) = if score >= 4.0 {
            (submerged, submerged, score)
        } else {
            let score = unsubmerged / (root_d * area);
            if score > 3.5 {
                (
                    (unsubmerged + submerged) * 0.5,
                    unsubmerged.max(submerged),
                    score,
                )
            } else {
                (unsubmerged, unsubmerged, score)
            }
        };
        let free = free * barrels;
        let lower = if score < 3.5
            || self.tail_surface.unwrap_or(tailwater) < self.outlet_invert + self.diameter
        {
            (first * barrels).min(free)
        } else {
            free
        };
        [lower, free.max(upper * barrels)]
    }

    /// Depth plus velocity head for one barrel carrying `flow`.
    pub(super) fn energy_at(&self, flow: f32, depth: f32) -> f32 {
        let velocity = flow / self.section(depth).area;
        depth + (velocity * velocity) / self.double_gravity
    }

    pub(super) fn required_grade(&self, flow: f32, tailwater: f32) -> Grade {
        if flow <= 0.0 {
            return Grade {
                stage: tailwater.max(self.outlet_invert),
                area: [0.0; 2],
                inlet_control: false,
                full: false,
                inlet_depth: 0.0,
            };
        }
        let flow = flow.min(self.area * 500.0);
        let critical = self.critical_depth(flow);
        let critical_velocity = flow / self.section(critical).area;
        let inlet_grade = inlet_grade(self, flow, critical, critical_velocity);
        let outlet_depth = (tailwater - self.outlet_invert)
            .max(critical)
            .min(self.diameter);
        let full_velocity = flow / self.area;
        let (outlet_grade, area, full, inlet_depth) = if outlet_depth == self.diameter {
            let velocity_head = self.velocity_head(full_velocity);
            let entrance = self.entrance_loss * velocity_head;
            let mut exit = self.exit_loss * velocity_head;
            if critical >= self.diameter {
                let above_tail = (self.outlet_invert + self.diameter) - tailwater;
                if !self.head_above_crown {
                    exit = exit.max(above_tail);
                } else if above_tail > 0.0 {
                    exit = exit.max(above_tail + velocity_head);
                }
            }
            let friction = self.friction_coefficient * velocity_head;
            let full_grade = ((exit + friction) + entrance) + tailwater;
            let water_at_inlet = (full_grade - entrance) - velocity_head;
            let crown = self.outlet_invert + self.diameter;
            if (critical >= self.diameter && self.control != Control::OutletAfterJump)
                || (((exit + friction) + tailwater) - velocity_head - self.diameter) - self.invert
                    >= 0.0
            {
                (full_grade, [self.area; 2], true, self.diameter)
            } else {
                let start_water = self.tail_surface.unwrap_or(tailwater) - crown;
                let end_water = water_at_inlet - crown;
                let water_slope = (end_water - start_water) / self.length;
                let crown_slope = (self.invert - self.outlet_invert) / self.length;
                let full_distance = (start_water / (crown_slope - water_slope)).max(0.0);
                let inlet_depth = self.direct_step(
                    flow,
                    outlet_depth,
                    self.bed_slope,
                    critical,
                    Some(full_distance),
                );
                self.open_grade(flow, inlet_depth, outlet_depth)
            }
        } else {
            let inlet_depth = self.direct_step(flow, outlet_depth, self.bed_slope, critical, None);
            self.open_grade(flow, inlet_depth, outlet_depth)
        };
        let inlet_control = self.control == Control::Either && inlet_grade > outlet_grade;
        Grade {
            stage: if inlet_control {
                inlet_grade
            } else {
                outlet_grade
            },
            area,
            inlet_control,
            full,
            inlet_depth,
        }
    }

    fn open_grade(
        &self,
        flow: f32,
        inlet: InletProfile,
        outlet_depth: f32,
    ) -> (f32, [f32; 2], bool, f32) {
        let inlet_depth = match inlet {
            InletProfile::Open(depth) => depth,
            InletProfile::Pressurized { open_length } => {
                let v = flow / self.area;
                let velocity_head = self.velocity_head(v);
                let remaining_length = self.length - open_length;
                let crown = ((open_length / self.length) * (self.invert - self.outlet_invert)
                    + self.outlet_invert)
                    + self.diameter;
                let radius = self.section(self.diameter).radius;
                let friction = ((self.roughness * self.roughness)
                    * ((29.167_257 * remaining_length) / powf(radius, 4.0 / 3.0)))
                    * velocity_head;
                let entrance = self.entrance_loss * velocity_head;
                let grade = ((crown + friction) + entrance) + velocity_head;
                let area = [self.area, self.section(outlet_depth).area];
                return (grade, area, false, self.diameter);
            }
        };
        let area = [inlet_depth, outlet_depth].map(|depth| self.section(depth).area);
        let velocity_head = self.velocity_head(flow / area[0]);
        let entrance = self.entrance_loss * velocity_head;
        (
            ((self.invert + entrance) + inlet_depth) + velocity_head,
            area,
            false,
            inlet_depth,
        )
    }
}

fn inlet_grade(barrel: &Barrel, flow: f32, critical: f32, critical_velocity: f32) -> f32 {
    let flow_factor = flow / (barrel.diameter.sqrt() * barrel.area);
    let [k, m, c, y] = barrel.inlet_coefficients();
    let slope_correction = -0.5 * barrel.bed_slope;
    let free_grade = ((k * powf(flow_factor, m) + slope_correction) * barrel.diameter + critical)
        + barrel.velocity_head(critical_velocity);
    let submerged_grade = (c * flow_factor * flow_factor + y + slope_correction) * barrel.diameter;
    let head = if flow_factor <= 3.5 {
        free_grade
    } else if flow_factor >= 4.0 {
        submerged_grade
    } else {
        interpolate(3.5, 4.0, flow_factor, free_grade, submerged_grade)
    };
    head + barrel.invert
}
