//! Common geometry for the 2D finite-volume engines.

pub mod adaptive;
pub mod boundary;
mod coupling;
pub mod dw;
mod dw_active;
mod dw_gradient;
mod dw_partial;
pub mod forcing;
pub mod geometry;
pub mod htab;
pub mod infiltration;
pub mod mesh;
pub mod mesh_connection;
pub mod model;
mod native_pow;
pub mod par;
pub mod precipitation;
pub mod prof;
mod regime;
pub mod route;
pub mod soa;
mod structure_velocity;
pub mod swe_elm;
pub mod telemetry;
pub mod tuning;

pub use tuning::FloatingPointMode;

#[cfg(test)]
mod c6_tests;
