//! SWE-ELM face arithmetic. Mesh tracing, hydraulic state selection and the
//! pressure iteration provide the inputs to these kernels.
//!
//! The same engine runs SWE-LIA ([`local_inertia`]): each face's momentum step starts from that
//! face's own velocity instead of the traced departure velocity.

pub mod advection;
pub mod boundary;
pub(crate) mod courant;
mod internal_lines;
pub mod model;
pub mod partial;
pub mod pressure;
#[cfg(feature = "gpu-amg")]
mod resident;
pub mod step;
pub mod terminal;
#[cfg(all(test, feature = "faer"))]
pub(crate) mod test_strip;
pub mod velocity;
pub mod warmup_fork;
mod weir;

// One-core Windows products use four terms per group and add the scalar tail
// in descending position order.
#[inline(always)]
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
#[inline(always)]
pub fn face_velocity_components(velocity: [f64; 2], normal: [f64; 2]) -> [f64; 2] {
    let [u, v] = velocity;
    let [nx, ny] = normal;
    [nx * u + ny * v, -(ny * u) + nx * v]
}

/// Plan text of the advecting equation set (Eulerian-Lagrangian shallow water).
pub const SWE_ELM: &str = "SWE-ELM";

/// On by default: a SWE-ELM storage-area ogee crest under tail water (submerged flow and flow
/// back into the storage area) is computed by the crest law of the diffusion-wave route, with
/// its tail-water face points at the section stages of the last accepted sweep. `0` restores the
/// run-time stop where the tail water rises above the crest.
pub const SUBMERGED_CREST_ENV: &str = "FAST_UNSTEADY_SWE_SUBMERGED_CREST";

/// Whether [`SUBMERGED_CREST_ENV`] leaves the submerged crest on (the default).
pub fn submerged_crest_from_env() -> Result<bool, String> {
    crate::env_switch_default_on(SUBMERGED_CREST_ENV)
}

/// On by default: a storage-area crest face's velocity is its flow over the wetted crest area,
/// the section the crest flow passes through. `0` divides by the larger of it and the face's
/// own section at the tail cell's stage instead.
pub const CREST_WETTED_AREA_ENV: &str = "FAST_UNSTEADY_SWE_CREST_WETTED_AREA";

/// Whether [`CREST_WETTED_AREA_ENV`] leaves the wetted crest area on (the default).
pub fn crest_wetted_area_from_env() -> Result<bool, String> {
    crate::env_switch_default_on(CREST_WETTED_AREA_ENV)
}

/// Plan text of the local inertia approximation.
pub const SWE_LIA: &str = "SWE-LIA";

/// Whether `Plan Data/Plan Parameters` selects the local inertia approximation for every area.
/// It keeps the local acceleration, the water-surface gradient, bed friction and Coriolis, and
/// drops the advection and eddy-viscosity terms.
pub fn local_inertia(
    parameters: &std::collections::BTreeMap<String, fast_unsteady_bundle::hdf::Value>,
) -> bool {
    use fast_unsteady_bundle::hdf::Value;
    match parameters.get("2D Equation Set") {
        Some(Value::Text(set)) => set == SWE_LIA,
        Some(Value::Texts(sets)) => !sets.is_empty() && sets.iter().all(|set| set == SWE_LIA),
        _ => false,
    }
}

/// Angular speed of the Earth's rotation, rad/s.
pub const EARTH_ROTATION: f64 = 7.2921e-5;

/// Latitudes at or above this magnitude are the float32 maximum HEC-RAS 7.0.2 stores when
/// `2D Latitude for Coriolis` is unset.
const LATITUDE_UNSET: f64 = 3.0e38;

/// How the plan sets the SWE-ELM Coriolis term.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CoriolisSetting {
    /// `2D Coriolis` absent or `False`.
    Off,
    /// `2D Coriolis` on with a latitude in degrees for every area.
    On { latitude: f64 },
    /// `2D Coriolis` on without a usable latitude, or a value that cannot be read.
    Unusable(&'static str),
}

/// Read `2D Coriolis` and `2D Latitude for Coriolis` from `Plan Data/Plan Parameters`.
/// A missing `2D Coriolis` means off. When it is on, every area must carry the same latitude
/// within [-90, 90] degrees.
pub fn coriolis_setting(
    parameters: &std::collections::BTreeMap<String, fast_unsteady_bundle::hdf::Value>,
) -> CoriolisSetting {
    use fast_unsteady_bundle::hdf::Value;
    match parameters.get("2D Coriolis") {
        None => return CoriolisSetting::Off,
        Some(Value::Text(s)) if s.trim().eq_ignore_ascii_case("False") => {
            return CoriolisSetting::Off;
        }
        Some(Value::Text(s)) if s.trim().eq_ignore_ascii_case("True") => {}
        Some(_) => return CoriolisSetting::Unusable("2D Coriolis has an unreadable value"),
    }
    let latitudes = match parameters.get("2D Latitude for Coriolis") {
        Some(Value::Float(v)) => vec![*v],
        Some(Value::Floats(v)) => v.clone(),
        None => return CoriolisSetting::Unusable("2D Latitude for Coriolis is absent"),
        Some(_) => return CoriolisSetting::Unusable("2D Latitude for Coriolis is unreadable"),
    };
    let Some(&latitude) = latitudes.first() else {
        return CoriolisSetting::Unusable("2D Latitude for Coriolis is empty");
    };
    if latitudes.iter().any(|v| v.abs() >= LATITUDE_UNSET) {
        return CoriolisSetting::Unusable("2D Latitude for Coriolis is unset");
    }
    if latitudes.iter().any(|v| !v.is_finite() || v.abs() > 90.0) {
        return CoriolisSetting::Unusable("2D Latitude for Coriolis is outside -90 to 90 degrees");
    }
    if latitudes.iter().any(|&v| v != latitude) {
        return CoriolisSetting::Unusable("2D Latitude for Coriolis differs between areas");
    }
    CoriolisSetting::On { latitude }
}

/// Coriolis parameter `f = 2 Omega sin(latitude)`, 1/s, of a latitude in degrees.
pub fn coriolis_parameter(latitude: f64) -> f64 {
    2.0 * EARTH_ROTATION * latitude.to_radians().sin()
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
    fn only_a_plan_wholly_on_swe_lia_selects_local_inertia() {
        use fast_unsteady_bundle::hdf::Value;
        let set = |value: Option<Value>| {
            local_inertia(
                &value
                    .into_iter()
                    .map(|v| ("2D Equation Set".to_owned(), v))
                    .collect(),
            )
        };
        let texts = |names: &[&str]| Value::Texts(names.iter().map(|s| (*s).to_owned()).collect());
        assert!(set(Some(Value::Text("SWE-LIA".into()))));
        assert!(set(Some(texts(&["SWE-LIA", "SWE-LIA"]))));
        for other in [
            None,
            Some(Value::Text("SWE-ELM".into())),
            Some(texts(&[])),
            Some(texts(&["SWE-LIA", "SWE-ELM"])),
            Some(texts(&["SWE-EM"])),
            Some(Value::Int(3)),
        ] {
            assert!(!set(other.clone()), "{other:?}");
        }
    }

    #[test]
    fn coriolis_setting_reads_the_plan_parameters() {
        use fast_unsteady_bundle::hdf::Value;
        use std::collections::BTreeMap;
        let params = |entries: &[(&str, Value)]| -> BTreeMap<String, Value> {
            entries
                .iter()
                .map(|(k, v)| ((*k).to_owned(), v.clone()))
                .collect()
        };
        let text = |s: &str| Value::Text(s.to_owned());
        assert_eq!(coriolis_setting(&params(&[])), CoriolisSetting::Off);
        assert_eq!(
            coriolis_setting(&params(&[
                ("2D Coriolis", text("False")),
                ("2D Latitude for Coriolis", Value::Floats(vec![30.0])),
            ])),
            CoriolisSetting::Off
        );
        assert_eq!(
            coriolis_setting(&params(&[
                ("2D Coriolis", text("True")),
                ("2D Latitude for Coriolis", Value::Floats(vec![45.0])),
            ])),
            CoriolisSetting::On { latitude: 45.0 }
        );
        for unusable in [
            vec![
                ("2D Coriolis", text("True")),
                (
                    "2D Latitude for Coriolis",
                    Value::Floats(vec![f64::from(f32::MAX)]),
                ),
            ],
            vec![("2D Coriolis", text("True"))],
            vec![
                ("2D Coriolis", text("True")),
                ("2D Latitude for Coriolis", Value::Floats(vec![91.0])),
            ],
            vec![
                ("2D Coriolis", text("True")),
                ("2D Latitude for Coriolis", Value::Floats(vec![30.0, 45.0])),
            ],
            vec![("2D Coriolis", Value::Int(1))],
            vec![("2D Coriolis", text("-1"))],
        ] {
            assert!(
                matches!(
                    coriolis_setting(&params(&unusable)),
                    CoriolisSetting::Unusable(_)
                ),
                "{unusable:?}"
            );
        }
        let f = coriolis_parameter(30.0);
        assert!((f - EARTH_ROTATION).abs() < 1e-18, "{f}");
        assert_eq!(coriolis_parameter(0.0), 0.0);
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
