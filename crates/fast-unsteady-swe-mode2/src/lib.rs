//! Mode 2 of the RAS Commander fast-unsteady solver: two conservative shallow-water engines that
//! are **not** HEC-RAS and are never graded against it.
//!
//! * `swe-hll-tsg`: shock-accurate and explicit. Thrust-form pressure on the face tables, HLL
//!   donor split, tilted-surface reconstruction where a cell has a bed slope.
//! * `swe-sx`: semi-explicit on the HEC-RAS face rule. Explicit almost everywhere; the few cells
//!   at wetting fronts that cannot be are solved implicitly as micro-islands by Kron reduction.
//!
//! Both carry cell volumes (conserved to rounding by a proved limiter that cannot leave a cell
//! below zero) and face-normal velocities with real two-dimensional, momentum-conserving upwind
//! advection.
//!
//! [`ras2025`] holds Mode 2b, which is graded against HEC-RAS 2025 and against nothing else.
//!
//! Mode 2 is quarantined from Mode 1 (`hecras-702`), the regulatory engine: this crate does not
//! depend on the Mode 1 solver crates, an engine cannot be built without an explicit opt-in
//! ([`UnqualifiedMode2Token`]), and every result says it is not parity qualified
//! ([`Mode2Provenance`]). See [`quarantine`].
//!
//! The arithmetic of the limiter, the stability checks, the face tables and the HLL split is a
//! transcription of Rattle-proved kernels ([`proved`]); the CUDA engine
//! (`swe_mode2_engine.cu`, C ABI `fu_gpu_m2_*`) embeds the same kernels and gives the same bits
//! as the CPU engine ([`gpu`]).

// `!(a > b)` is not `a <= b` when a number is not a number: these comparisons are written the way
// the proved kernels write them, so that a NaN takes the refusing branch.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod analytic;
pub mod backend;
pub mod breach;
pub mod config;
pub mod drd;
pub mod drive;
pub mod engine;
pub mod gpu;
pub mod hecras;
pub mod island;
pub mod kernels;
pub mod lockstep;
pub mod lts;
pub mod lts_cpu;
pub mod lts_gpu;
pub mod lts_problems;
pub mod lts_real;
pub mod mesh;
pub mod native_drive;
pub mod output;
pub mod problems;
pub mod proved;
pub mod quarantine;
pub mod ras2025;
pub mod real;
pub mod structures;

pub use backend::{Backend, BeginOut, CpuBackend, FinishOut};
pub use config::{Config, State};
pub use engine::{Engine, StepReport, Totals};
pub use island::IslandStats;
pub use lockstep::{Lockstep, Tally};
pub use lts::{LtsConfig, LtsDriver, Stepping};
pub use lts_cpu::LtsCpu;
pub use mesh::{Mesh, MeshInput, TiltInput, WALL};
pub use quarantine::{
    FEATURE_KEY, HDF_GROUP, HLL_PROOF_PACKS, LTS_PROOF_PACKS, Mode2Error, Mode2Provenance,
    NATIVE_702_PARITY_TIER, PercolationGuard, PhysicsMode, REFUSAL_EXIT_CODE, SX_PROOF_PACKS,
    UnqualifiedMode2Token,
};
