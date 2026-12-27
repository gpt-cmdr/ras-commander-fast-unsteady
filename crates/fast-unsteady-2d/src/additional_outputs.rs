//! Optional 2D result variables a plan names in `HDF Additional Output Variables`.
//!
//! The fixed-step and Courant routes of a standalone diffusion-wave or SWE-ELM area write the
//! seven named below; they were graded against HEC-RAS 7.0.2 natives of both solvers. A route
//! that does not write a name (a SWE-ELM area laterally coupled to a 1D river) leaves it in the
//! omitted-outputs record, as does a name without a writer: the CLI drops a name from that record
//! only once the results tree holds its datasets in every 2D area.

use fast_unsteady_bundle::hdf::Value;
use fast_unsteady_bundle::omitted_outputs::requested_additional_outputs;
use std::collections::BTreeMap;

/// Switch for writing the additional 2D outputs below. On.
pub const WRITE_ADDITIONAL_OUTPUTS: bool = true;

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
    /// `Face Shear Stress` (lb/ft², see [`face_shear`]) and the summary `Maximum Face Shear
    /// Stress`, which HEC-RAS 7.0.2 writes as zeros for every face.
    pub summary_face_shear: bool,
    /// `Cell Velocity - Velocity X` / `- Y` (ft/s): the weighted least-squares fit of the face
    /// velocities, only where [`crate::cell_velocity::refusal`] finds none.
    pub cell_velocity: bool,
    /// `Cell Water Surface Error` (ft): signed final outer-iteration stage correction per cell
    /// (`stage - outer_reference_stage`, ghost cells zero, initial row zero).
    pub cell_water_surface_error: bool,
    /// `Face Courant` (dimensionless): per-face Courant number `|V_f| * dt / dx_f` at each
    /// output step (initial row zero).
    pub face_courant: bool,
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
            cell_water_surface_error: has("Cell Water Surface Error"),
            face_courant: has("Face Courant"),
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
            || self.cell_water_surface_error
            || self.face_courant
    }

    /// Whether any requested additional output requires host per-step DW state rather than
    /// output-interval readback on the VRAM-resident diffusion-wave path.
    #[cfg(any(feature = "gpu-amg", test))]
    pub(crate) fn needs_host_dw(self) -> bool {
        self.face_flow
            || self.face_water_surface
            || self.face_eddy_viscosity
            || self.summary_face_shear
            || self.cell_velocity
    }

    /// Whether any requested additional output needs SWE-ELM accepted face section / friction
    /// tracking (`SweElm::track_face_outputs`).
    pub(crate) fn needs_swe_face_tracking(self) -> bool {
        self.face_flow || self.face_water_surface || self.summary_face_shear || self.cell_velocity
    }
}

/// Water density in US units, slug/ft³.
const WATER_DENSITY: f64 = 1.94;
/// Hydraulic radius at or below which a face has no shear, ft.
const SHEAR_DRY_RADIUS: f64 = 1e-6;

/// `Face Shear Stress` of one face, lb/ft²: water density times the friction slope
/// `R g / K^2` times `speed` times the signed face `velocity`. `gravity` is the plan's float32
/// `Gravity` attribute, widened here, not the double of the same decimal. `radius`, `conveyance`
/// `K` (R^(2/3) / (n / 1.486)) and `speed` are the solver's friction terms of the step (diffusion
/// wave: the face section and water-surface gradient the step's face terms were formed from;
/// SWE-ELM: those of the accepted sweep). Graded against HEC-RAS 7.0.2 on both solvers.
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
    fn the_switch_is_on() {
        const { assert!(WRITE_ADDITIONAL_OUTPUTS) };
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
        let ras_agent =
            AdditionalOutputs::from_names(&["cell water surface error", "FACE COURANT"]);
        assert!(ras_agent.cell_water_surface_error && ras_agent.face_courant);
        assert!(ras_agent.any());
        assert!(!ras_agent.needs_host_dw());
        assert!(!ras_agent.needs_swe_face_tracking());
        assert!(both.needs_host_dw() && both.needs_swe_face_tracking());
        assert!(!AdditionalOutputs::from_names::<&str>(&[]).any());
    }

    #[test]
    fn a_plan_writes_the_outputs_it_names() {
        let mut params = BTreeMap::new();
        params.insert(
            "HDF Additional Output Variables".to_owned(),
            Value::Texts(vec![
                "Face Flow".to_owned(),
                "Face Water Surface".to_owned(),
                "Face Eddy Viscosity".to_owned(),
                "Face Shear Stress".to_owned(),
                "Cell Water Surface Error".to_owned(),
                "Face Courant".to_owned(),
            ]),
        );
        let written = AdditionalOutputs::from_plan_parameters(&params);
        assert!(written.face_flow && written.face_water_surface);
        assert!(written.face_eddy_viscosity && written.summary_face_shear);
        assert!(written.cell_water_surface_error && written.face_courant);
        assert!(!written.cell_velocity);
    }
}
