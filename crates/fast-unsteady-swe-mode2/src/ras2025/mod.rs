//! Mode 2b, `ras2025-explicit`: the explicit shallow-water scheme of HEC-RAS 2025
//! 0.1.0.5048-dev, on the CPU, on one thread or several with the same bits.
//!
//! It reads a prepared HEC-RAS 2025 file, refuses what it does not model and writes its own
//! output file. HEC-RAS 2025 is a development release, and a result of this mode is not a
//! regulatory result. `docs/ras2025-explicit.md` describes the scheme and how close it comes.
//!
//! The engine is private: [`run`] and [`run_on`] are the only ways to step the scheme, and both
//! ask for the opt-in to this physics.
//!
//! ```compile_fail,E0603
//! use fast_unsteady_swe_mode2::ras2025::engine::Engine;
//! ```

pub mod culverts;
pub mod diffusion;
mod engine;
pub mod gpu;
pub mod infiltration;
pub mod inflow;
pub mod lines;
pub mod load;
pub mod multi_area;
pub mod output;
mod par;
pub mod problem;
pub mod run;
mod stage_bc;
pub mod tables;
#[cfg(test)]
mod tests;
pub mod weather;

pub use engine::Ledger;
pub use gpu::run_gpu;
pub use load::load;
pub use multi_area::{MultiProblem, MultiReport};
pub use problem::Problem;
pub use run::{Report, Rows, run, run_on};
