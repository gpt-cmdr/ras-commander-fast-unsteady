//! Classic 1D finite-difference unsteady engine (HEC-RAS 7.0.2 "UNET" path, skyline solver).
//!
//! Layout:
//! - [`params`]: plan keys and tolerances, with the post-read defaults.
//! - [`htab`]: property tables and interpolation.
//! - [`network`]: nodes, reaches, junction ends, row numbering.
//! - [`boundary`], [`initial`]: external boundaries and initial conditions.
//! - [`steady`]: the steady standard step on exact geometry (computed initial conditions and the
//!   energy-option junction).
//! - [`assemble`]: per-iteration matrix and right-hand side.
//! - [`engine`]: time loop, Newton iteration, relaxation and convergence.
//! - Linear solve: [`fast_unsteady_linalg::hec_skyline`].

pub mod assemble;
pub mod boundary;
pub mod engine;
pub mod htab;
pub mod initial;
mod lateral_culvert;
mod lateral_gate;
mod lateral_inflow;
pub mod lateral_mesh;
mod lateral_weir;
pub mod libm;
mod lpi;
pub mod model;
pub mod network;
pub mod outputs;
pub mod params;
pub mod placeholder;
pub mod report;
mod sparse;
pub use sparse::{SparseBackend, set_sparse_backend, sparse_backend};
pub mod steady;
mod storage;
mod storage_connection;
mod structure_bridge;
pub mod structure_gate;
mod structure_initial;
pub mod structure_inline;
mod structure_input;
mod structure_navigation;
mod structure_observed;
mod structure_output;
mod structure_path;
mod structure_pump;
mod structure_radial;
pub mod structure_rating;
mod structure_rules;
mod structure_user_gate;
#[cfg(test)]
mod test_support;
mod time_slice;
mod weir_submergence;

use serde::Serialize;

/// Why a plan cannot be solved: either the input is malformed (`invalid`) or it uses a feature
/// this engine does not implement (`unsupported`, with the phase that plans it).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Refusal {
    pub feature: String,
    pub detail: String,
    pub planned_phase: String,
    pub invalid: bool,
}

impl Refusal {
    pub fn unsupported(feature: &str, detail: impl Into<String>, phase: &str) -> Self {
        Self {
            feature: feature.into(),
            detail: detail.into(),
            planned_phase: phase.into(),
            invalid: false,
        }
    }

    pub fn invalid(detail: impl Into<String>) -> Self {
        Self {
            feature: "bundle.invalid".into(),
            detail: detail.into(),
            planned_phase: String::new(),
            invalid: true,
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.invalid {
            write!(f, "invalid input: {}", self.detail)
        } else {
            write!(
                f,
                "refused {} ({}; planned {})",
                self.feature, self.detail, self.planned_phase
            )
        }
    }
}

impl std::error::Error for Refusal {}

impl From<String> for Refusal {
    fn from(s: String) -> Self {
        Self::invalid(s)
    }
}
