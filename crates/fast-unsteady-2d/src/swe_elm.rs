//! SWE-ELM face arithmetic. Mesh tracing, hydraulic state selection and the
//! pressure iteration provide the inputs to these kernels.

pub mod advection;
pub mod boundary;
pub(crate) mod courant;
pub mod model;
pub mod partial;
pub mod pressure;
pub mod step;
pub mod terminal;
pub mod velocity;

// One-core Windows products use four terms per group and add the scalar tail
// in descending position order.
fn ordered_row_product(start: usize, end: usize, term: impl Fn(usize) -> f64) -> f64 {
    let tail = end - (end - start) % 4;
    let mut dot = 0.0;
    for i in (start..tail).step_by(4) {
        let even = term(i) + term(i + 2);
        let odd = term(i + 1) + term(i + 3);
        dot += even + odd;
    }
    for i in (tail..end).rev() {
        dot += term(i);
    }
    dot
}

/// Project a reconstructed Cartesian velocity onto the face normal and its
/// counterclockwise tangent. The normal points from face cell 0 to cell 1.
pub fn face_velocity_components(velocity: [f64; 2], normal: [f64; 2]) -> [f64; 2] {
    let [u, v] = velocity;
    let [nx, ny] = normal;
    [nx * u + ny * v, -(ny * u) + nx * v]
}

/// Face-normal velocity after the acceleration and Coriolis fractional step.
/// Velocities are in ft/s, the timestep is in seconds and Coriolis is in 1/s.
/// The tangent follows [face_velocity_components].
pub fn coriolis_normal_velocity(
    [normal_velocity, tangent_velocity]: [f64; 2],
    theta: f64,
    dt: f64,
    coriolis: f64,
) -> f64 {
    let explicit_weight = 1.0 - theta;
    let denominator = ((((theta * theta) * dt) * dt) * coriolis) * coriolis + 1.0;
    let normal_factor =
        (1.0 - ((((theta * explicit_weight) * dt) * dt) * coriolis) * coriolis) / denominator;
    let tangent_factor = (dt * coriolis) / denominator;
    normal_velocity * normal_factor + tangent_velocity * tangent_factor
}

/// Resolve longitudinal and transverse eddy viscosity onto the face normal.
/// Both viscosities are in ftÂ²/s. |velocity|Â² is floored in the working units.
pub fn face_normal_eddy_viscosity(
    longitudinal: f64,
    transverse: f64,
    velocity: [f64; 2],
    normal: [f64; 2],
) -> f64 {
    let normal_speed = face_velocity_components(velocity, normal)[0];
    let [u, v] = velocity;
    let speed_squared = (u * u + v * v).max(1e-20);
    transverse + ((longitudinal - transverse) * (normal_speed * normal_speed)) / speed_squared
}

/// Linearized interior-face momentum with the hydraulic properties held fixed
/// for a continuity iteration.
#[derive(Clone, Copy, Debug)]
pub struct InteriorFaceMomentum {
    /// Velocity from the fractional step and explicit forcing, after friction.
    pub forced_velocity: f64,
    /// Velocity response to a unit stage drop across the face.
    pub pressure_response: f64,
}

impl InteriorFaceMomentum {
    /// Eliminate an interior face's normal velocity. The caller supplies the
    /// lagged friction rate and the face-normal pressure gradient stencil's
    /// effective distance. Wet/dry and boundary rules belong to the caller.
    pub fn linearize(
        advected_normal_velocity: f64,
        explicit_acceleration: f64,
        friction_rate: f64,
        normal_distance: f64,
        gravity: f64,
        dt: f64,
    ) -> Self {
        let friction = 1.0 + dt * friction_rate;
        Self {
            forced_velocity: (advected_normal_velocity + dt * explicit_acceleration) / friction,
            pressure_response: (dt * gravity / friction) / normal_distance,
        }
    }

    /// Recover new face velocity. Stage drops are stage of cell 0 minus stage
    /// of cell 1, in feet.
    pub fn velocity(self, old_stage_drop: f64, new_stage_drop: f64, theta: f64) -> f64 {
        let stage_drop = (1.0 - theta) * old_stage_drop + theta * new_stage_drop;
        self.forced_velocity + self.pressure_response * stage_drop
    }

    /// Express time-weighted transport as a known volume plus a coefficient
    /// times the new stage drop. The same face contribution enters the two
    /// neighboring continuity rows with opposite outward signs.
    pub fn continuity_flux(
        self,
        area: f64,
        old_velocity: f64,
        old_stage_drop: f64,
        theta: f64,
        dt: f64,
    ) -> FaceContinuityFlux {
        let explicit_weight = 1.0 - theta;
        let swept_area = dt * area;
        let explicit_velocity =
            self.forced_velocity + (self.pressure_response * explicit_weight) * old_stage_drop;
        FaceContinuityFlux {
            known_volume: swept_area * (theta * explicit_velocity + explicit_weight * old_velocity),
            pressure_weight: (swept_area * theta) * (self.pressure_response * theta),
        }
    }
}

/// Interior-face contribution to continuity over one timestep.
#[derive(Clone, Copy, Debug)]
pub struct FaceContinuityFlux {
    /// Known transport from cell 0 toward cell 1, in ftÂ³.
    pub known_volume: f64,
    /// Positive coefficient for the diagonal and negative for the neighbor.
    pub pressure_weight: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_viscosity_is_directional_and_finite_at_rest() {
        let normal = [0.0, 1.0];
        assert_eq!(face_velocity_components([3.0, 4.0], normal), [4.0, -3.0]);
        assert_eq!(
            face_normal_eddy_viscosity(5.0, 2.0, [0.0, 4.0], normal),
            5.0
        );
        assert_eq!(
            face_normal_eddy_viscosity(5.0, 2.0, [3.0, 0.0], normal),
            2.0
        );
        assert_eq!(
            face_normal_eddy_viscosity(5.0, 2.0, [0.0, 0.0], normal),
            2.0
        );
        assert!((face_normal_eddy_viscosity(5.0, 2.0, [3.0, 4.0], normal) - 3.92).abs() < 1e-14);
    }

    #[test]
    fn coriolis_matches_the_fractional_step() {
        assert_eq!(coriolis_normal_velocity([4.0, -3.0], 0.6, 10.0, 0.0), 4.0);
        assert_eq!(coriolis_normal_velocity([4.0, -3.0], 1.0, 8.0, 0.125), 0.5);
        assert!(coriolis_normal_velocity([4.0, -3.0], 0.5, 8.0, 0.125).abs() < 1e-15);
    }

    #[test]
    fn theta_continuity_flux_recovers_time_weighted_momentum() {
        let dt = 5.0;
        let area = 37.5;
        let theta = 0.6;
        let old_velocity = 2.0;
        let old_stage_drop = 0.7;
        let new_stage_drop = 0.4;
        let momentum = InteriorFaceMomentum::linearize(1.2, -0.03, 0.14, 120.0, 32.2, dt);
        let flux = momentum.continuity_flux(area, old_velocity, old_stage_drop, theta, dt);
        let new_velocity = momentum.velocity(old_stage_drop, new_stage_drop, theta);
        let expected_volume = dt * area * (theta * new_velocity + (1.0 - theta) * old_velocity);
        let assembled_volume = flux.known_volume + flux.pressure_weight * new_stage_drop;
        assert!(flux.pressure_weight > 0.0);
        assert!((assembled_volume - expected_volume).abs() < 1e-12);
    }
}
