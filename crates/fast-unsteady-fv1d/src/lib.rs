//! Components for the staggered-grid 1D finite-volume engine (Q1D).

pub mod advection;
mod arithmetic;
pub mod boundary;
pub mod clock;
pub mod continuity;
pub mod crossing;
mod crossing_output;
pub mod grid;
pub mod initial;
pub mod momentum;
mod node_envelope;
pub mod plan;
pub mod pool;
mod pool_output;
pub mod step;

#[cfg(feature = "faer")]
pub use fast_unsteady_linalg::faer_spd::FaerSpdSolver as DefaultSolver;

#[cfg(feature = "mkl")]
pub fn native_parity_solver() -> fast_unsteady_linalg::pardiso::PardisoSolver {
    fast_unsteady_linalg::pardiso::PardisoSolver::q1d_serial()
}
