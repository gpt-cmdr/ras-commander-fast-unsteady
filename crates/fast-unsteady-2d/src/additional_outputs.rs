//! Optional 2D result variables a plan names in `HDF Additional Output Variables`.
//!
//! The engine writes none of them by default. [`WRITE_ADDITIONAL_OUTPUTS`] is the switch, and it
//! is off: a plan that names `Face Flow` still gets the omitted-outputs record and exit code 4.
//! Opening the switch needs its own native comparison (the BE-p18v native carries the reference
//! datasets). The writers behind it are ready so the comparison can run inside the engine.

use fast_unsteady_bundle::hdf::Value;
use fast_unsteady_bundle::omitted_outputs::requested_additional_outputs;
use std::collections::BTreeMap;

/// INTEGRATION switch for writing the additional 2D outputs below. Off.
pub const WRITE_ADDITIONAL_OUTPUTS: bool = false;

/// Which additional outputs the engine writes for this run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdditionalOutputs {
    /// `Face Flow` (cfs): the solver's face discharge, in the table the solver used.
    pub face_flow: bool,
    /// `Face Water Surface` (ft): the stage the solver took the face area at.
    pub face_water_surface: bool,
    /// `Face Eddy Viscosity` and `Cell Eddy Viscosity - X/Y`: zeros, written only for a plan
    /// whose turbulence formulation is `None` (see `Model::read`).
    pub face_eddy_viscosity: bool,
    /// Summary `Maximum Face Shear Stress`: HEC-RAS 7.0.2 writes zeros for every face; the
    /// engine reproduces that. The `Face Shear Stress` time series is not written.
    pub summary_face_shear: bool,
    /// `Cell Velocity - Velocity X` / `- Y` (ft/s): the weighted least-squares fit of the face
    /// velocities, only where [`crate::cell_velocity::refusal`] finds none.
    pub cell_velocity: bool,
}

impl AdditionalOutputs {
    /// What a list of requested names asks for, whatever the switch says.
    pub fn from_names<S: AsRef<str>>(names: &[S]) -> Self {
        let has = |label: &str| names.iter().any(|n| n.as_ref().eq_ignore_ascii_case(label));
        Self {
            face_flow: has("Face Flow"),
            face_water_surface: has("Face Water Surface"),
            face_eddy_viscosity: has("Face Eddy Viscosity"),
            summary_face_shear: has("Face Shear Stress"),
            cell_velocity: has("Cell Velocity"),
        }
    }

    /// What the engine writes for a plan: the requested outputs, only while the switch is on.
    pub fn from_plan_parameters(params: &BTreeMap<String, Value>) -> Self {
        Self::gated(Self::requested(params))
    }

    /// What the plan names, whatever the switch says.
    pub fn requested(params: &BTreeMap<String, Value>) -> Self {
        Self::from_names(&requested_additional_outputs(params))
    }

    pub(crate) fn gated(requested: Self) -> Self {
        if WRITE_ADDITIONAL_OUTPUTS {
            requested
        } else {
            Self::default()
        }
    }

    pub fn any(self) -> bool {
        self.face_flow
            || self.face_water_surface
            || self.face_eddy_viscosity
            || self.summary_face_shear
            || self.cell_velocity
    }
}

/// Water density in US units, slug/ft³.
const WATER_DENSITY: f64 = 1.94;
/// Hydraulic radius at or below which a face has no shear, ft.
const SHEAR_DRY_RADIUS: f64 = 1e-6;

/// `Face Shear Stress` of one diffusion-wave face, lb/ft². Opt-in: no writer calls it, so no run
/// writes the series. `gravity` is the plan's float32 `Gravity` attribute, widened here, not the
/// double of the same decimal. `radius`, `conveyance` (R^(2/3) / (n / 1.486)) and `speed` belong
/// to the stage that entered the step's last outer iteration; `velocity` is the solved face
/// velocity. Static-confirmed, ungraded.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn face_shear(
    gravity: f32,
    radius: f64,
    conveyance: f64,
    speed: f64,
    velocity: f64,
) -> f32 {
    if radius <= SHEAR_DRY_RADIUS {
        return 0.0;
    }
    let slope_factor = (radius * f64::from(gravity)) / (conveyance * conveyance);
    (WATER_DENSITY * slope_factor * speed * velocity) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_shear_takes_the_float32_gravity() {
        // Radius, conveyance and speed of 1 leave density times gravity times velocity.
        let widened = f64::from(32.17405_f32);
        assert!(widened < 32.17405);
        assert_eq!(
            face_shear(32.17405, 1.0, 1.0, 1.0, 1.0),
            (1.94 * widened) as f32
        );
        assert_eq!(face_shear(32.17405, 1e-6, 1.0, 1.0, 1.0), 0.0);
    }

    #[test]
    fn the_switch_is_off() {
        const { assert!(!WRITE_ADDITIONAL_OUTPUTS) };
    }

    #[test]
    fn names_select_outputs_whatever_their_case() {
        assert!(AdditionalOutputs::from_names(&["face flow"]).face_flow);
        assert!(!AdditionalOutputs::from_names(&["Face Velocity"]).face_flow);
        let both = AdditionalOutputs::from_names(&["Face Water Surface", "Face Flow"]);
        assert!(both.face_flow && both.face_water_surface);
        assert!(!both.face_eddy_viscosity && !both.summary_face_shear);
        let rest = AdditionalOutputs::from_names(&["Face Eddy Viscosity", "Face Shear Stress"]);
        assert!(rest.face_eddy_viscosity && rest.summary_face_shear && !rest.face_flow);
        assert!(AdditionalOutputs::from_names(&["Cell Velocity"]).cell_velocity);
        assert!(!AdditionalOutputs::from_names::<&str>(&[]).any());
    }

    #[test]
    fn a_plan_that_names_face_flow_writes_nothing_while_the_switch_is_off() {
        let mut params = BTreeMap::new();
        params.insert(
            "HDF Additional Output Variables".to_owned(),
            Value::Texts(vec![
                "Face Flow".to_owned(),
                "Face Water Surface".to_owned(),
                "Face Eddy Viscosity".to_owned(),
                "Face Shear Stress".to_owned(),
            ]),
        );
        assert_eq!(
            AdditionalOutputs::from_plan_parameters(&params),
            AdditionalOutputs::default()
        );
    }
}
