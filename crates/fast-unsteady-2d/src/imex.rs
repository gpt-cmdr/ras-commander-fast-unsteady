//! Unified Spatial IMEX (Implicit-Explicit) Fast 2D Subgrid Solver (`P05-A`).
//!
//! Eliminates the $O(N^{1.5})$ global sparse Cholesky bottleneck of HEC-RAS 7.0.2 on large
//! floodplains while avoiding both the parabolic explicit DW stability cliff ($\Delta t \propto
//! \Delta x^2$) and global explicit sliver CFL collapse:
//!
//! 1. **Unified Physics Across $\mathcal{F}_{EI}$ (No Hyperbolic-to-Parabolic Seam)**:
//!    Both the explicit bulk $\Omega_E$ and the implicit stiff pocket $\Omega_I$ solve the
//!    *same* unstructured-safe Bates (2010) Local-Inertial momentum law over HEC-RAS 7.0.2's
//!    exact subgrid tables ([`MeshSoa`] / [`HtabSoa`]), using an exact closed-form quadratic
//!    point-implicit Manning friction factor $\gamma_k \in (0, 1]$:
//!    $$u_k^{n+1} = \gamma_k \left( u_k^n + \frac{g \Delta t}{\Delta x_k}
//!    \bigl[\theta (z_a^{n+1} - z_b^{n+1}) + (1-\theta)(\hat{z}_a^n - \hat{z}_b^n)\bigr] \right)$$
//!    with $\theta = 0$ on $\mathcal{F}_{EE}$ and $\theta = \theta_{\text{imp}} \in [0.5, 1.0]$ on
//!    $\mathcal{F}_{II} \cup \mathcal{F}_{EI}$.
//!
//! 2. **Static Partition $\Omega = \Omega_E \sqcup \Omega_I$ (Zero Symbolic Cholesky Churn)**:
//!    Stiff cells (geometric slivers $\Delta x_i < \Delta x_{\text{sliver}}$, high Courant risk,
//!    or pinned structure cells) plus a configurable 1–2 ring buffer are classified *once* at
//!    initialization. `faer` symbolic Cholesky analysis runs once per simulation (or zero times
//!    when $\Omega_I = \emptyset$).
//!
//! 3. **Exact FP64 Conservation & Positivity-Preserving Limiting**:
//!    Atomic-free two-pass execution (Pass 1: parallel face fluxes on $\mathcal{F}_{EE}$;
//!    implicit Casulli SPD Newton solve on $\Omega_I$; Pass 2: parallel cell-face volume gather
//!    and exact piecewise-linear $V_i^{-1}(V_i^{n+1})$ inversion with `u8` segment hints). Every
//!    interior face discharge cancels pairwise to FP64 machine precision, and a sparse conservative
//!    outflow limiter enforces $V_i^{n+1} \ge 0$ without breaking mass balance or triggering
//!    symbolic re-analysis.

use crate::forcing::{MANNING_ENGLISH_SCALE, interior_face_stage};
use crate::geometry::FlowArea;
use crate::soa::{FlowAreaSoa, MeshSoa, unpack_oriented_face};
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use rayon::ThreadPool;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Standard US-customary gravitational acceleration (ft/s²), matching `swe_elm` and `structure_velocity`.
pub const DEFAULT_GRAVITY_FT_S2: f64 = 32.17405;

const MINIMUM_FACE_RADIUS_FT: f64 = 1e-6;
const MINIMUM_NORMAL_SLOPE: f64 = 1e-10;
const RESIDUAL_AREA_FRACTION: f64 = 0.1;
const PARALLEL_CHUNK_SIZE: usize = 2048;

const FACE_KIND_EE: u8 = 0;
const FACE_KIND_EI: u8 = 1;
const FACE_KIND_II: u8 = 2;
const FACE_KIND_BOUNDARY: u8 = 3;

const NO_LOCAL_CELL: u32 = u32::MAX;

/// How the static spatial IMEX partition ($\Omega_E, \Omega_I$) is constructed at initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PartitionMode {
    /// Classify stiff cells from local face separation (`sliver_dx_ft`), optional Courant risk
    /// (`reference_depth_ft` / `target_dt_seconds`), and `pinned_implicit_cells`, dilated by
    /// `ring_buffer` face-adjacency rings. Falls back to 100% explicit when $\Omega_I = \emptyset$,
    /// or 100% implicit when $|\Omega_I| / N > \text{max\_implicit\_fraction}$.
    #[default]
    AutoGeometric,
    /// Force 100% explicit Local-Inertial bulk ($\Omega_I = \emptyset$, zero linear solves).
    AllExplicit,
    /// Force 100% implicit Local-Inertial Casulli SPD solve ($\Omega_I = \Omega$).
    AllImplicit,
}

/// Configuration for [`SpatialImexSolver`].
#[derive(Clone)]
pub struct ImexConfig {
    /// Geometric sliver threshold (ft): physical cells with any incident interior face separation
    /// $\Delta x_k < \text{sliver\_dx\_ft}$ are seeded into $\Omega_I$.
    pub sliver_dx_ft: f64,
    /// Explicit gravity-wave CFL target $\alpha \in (0, 1]$ used for CFL risk classification and
    /// [`SpatialImexSolver::suggested_explicit_dt`].
    pub cfl_alpha: f64,
    /// Optional reference depth (ft) for Courant-risk seeding ($\alpha \Delta x_i / \sqrt{g h_{\text{ref}}}
    /// < \text{target\_dt\_seconds}$). Disabled when $\le 0$.
    pub reference_depth_ft: f64,
    /// Optional target macro-step (s) paired with `reference_depth_ft`. Disabled when $\le 0$.
    pub target_dt_seconds: f64,
    /// Face-adjacency buffer rings added around stiff seed cells (`1` or `2` recommended).
    pub ring_buffer: usize,
    /// Promote the entire mesh to 100% implicit if $|\Omega_I| / N$ exceeds this threshold.
    pub max_implicit_fraction: f64,
    /// Optional uniform Manning's $n$ override (SI value, e.g., `0.035`); when `None`, uses each
    /// face's tabulated Manning's $n$ from [`crate::soa::HtabSoa`].
    pub manning_n_override: Option<f64>,
    /// Implicit pressure weight $\theta_{\text{imp}} \in [0.5, 1.0]$ on $\mathcal{F}_{II}$ and
    /// $\mathcal{F}_{EI}$.
    pub theta_imp: f64,
    /// Gravitational acceleration in ft/s² (default [`DEFAULT_GRAVITY_FT_S2`]).
    pub gravity: f64,
    /// Casulli inner Newton depth-residual tolerance on $\Omega_I$ (ft).
    pub implicit_volume_tol_ft: f64,
    /// Maximum Casulli inner Newton iterations per step on $\Omega_I$.
    pub implicit_max_iterations: usize,
    /// Minimum entity count before dispatching Rayon parallel chunks.
    pub parallel_threshold: usize,
    /// Optional Rayon thread pool for parallel explicit face-flux and cell-update passes.
    pub workers: Option<Arc<ThreadPool>>,
    /// Static partition strategy.
    pub partition_mode: PartitionMode,
    /// Physical cell indices unconditionally pinned to $\Omega_I$ (e.g., hydraulic structures).
    pub pinned_implicit_cells: Vec<usize>,
}

impl std::fmt::Debug for ImexConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImexConfig")
            .field("sliver_dx_ft", &self.sliver_dx_ft)
            .field("cfl_alpha", &self.cfl_alpha)
            .field("reference_depth_ft", &self.reference_depth_ft)
            .field("target_dt_seconds", &self.target_dt_seconds)
            .field("ring_buffer", &self.ring_buffer)
            .field("max_implicit_fraction", &self.max_implicit_fraction)
            .field("manning_n_override", &self.manning_n_override)
            .field("theta_imp", &self.theta_imp)
            .field("gravity", &self.gravity)
            .field("implicit_volume_tol_ft", &self.implicit_volume_tol_ft)
            .field("implicit_max_iterations", &self.implicit_max_iterations)
            .field("parallel_threshold", &self.parallel_threshold)
            .field(
                "workers_threads",
                &self.workers.as_ref().map(|p| p.current_num_threads()),
            )
            .field("partition_mode", &self.partition_mode)
            .field("pinned_implicit_cells_len", &self.pinned_implicit_cells.len())
            .finish()
    }
}

impl Default for ImexConfig {
    fn default() -> Self {
        Self {
            sliver_dx_ft: 20.0,
            cfl_alpha: 0.5,
            reference_depth_ft: 0.0,
            target_dt_seconds: 0.0,
            ring_buffer: 1,
            max_implicit_fraction: 0.50,
            manning_n_override: None,
            theta_imp: 1.0,
            gravity: DEFAULT_GRAVITY_FT_S2,
            implicit_volume_tol_ft: 1e-9,
            implicit_max_iterations: 25,
            parallel_threshold: 10_000,
            workers: None,
            partition_mode: PartitionMode::AutoGeometric,
            pinned_implicit_cells: Vec::new(),
        }
    }
}

impl ImexConfig {
    fn validate(&self) -> Result<(), String> {
        if !(self.sliver_dx_ft.is_finite() && self.sliver_dx_ft >= 0.0) {
            return Err("ImexConfig::sliver_dx_ft must be finite and >= 0".into());
        }
        if !(self.cfl_alpha.is_finite() && self.cfl_alpha > 0.0 && self.cfl_alpha <= 1.0) {
            return Err("ImexConfig::cfl_alpha must be in (0, 1]".into());
        }
        if !(self.reference_depth_ft.is_finite() && self.reference_depth_ft >= 0.0) {
            return Err("ImexConfig::reference_depth_ft must be finite and >= 0".into());
        }
        if !(self.target_dt_seconds.is_finite() && self.target_dt_seconds >= 0.0) {
            return Err("ImexConfig::target_dt_seconds must be finite and >= 0".into());
        }
        if !(self.max_implicit_fraction.is_finite()
            && (0.0..=1.0).contains(&self.max_implicit_fraction))
        {
            return Err("ImexConfig::max_implicit_fraction must be in [0, 1]".into());
        }
        if let Some(n) = self.manning_n_override
            && !(n.is_finite() && n > 0.0)
        {
            return Err("ImexConfig::manning_n_override must be finite and > 0".into());
        }
        if !(self.theta_imp.is_finite() && (0.5..=1.0).contains(&self.theta_imp)) {
            return Err("ImexConfig::theta_imp must be in [0.5, 1.0]".into());
        }
        if !(self.gravity.is_finite() && self.gravity > 0.0) {
            return Err("ImexConfig::gravity must be finite and > 0".into());
        }
        if !(self.implicit_volume_tol_ft.is_finite() && self.implicit_volume_tol_ft > 0.0) {
            return Err("ImexConfig::implicit_volume_tol_ft must be finite and > 0".into());
        }
        if self.implicit_max_iterations == 0 {
            return Err("ImexConfig::implicit_max_iterations must be > 0".into());
        }
        Ok(())
    }
}

/// External boundary face condition for [`SpatialImexSolver::step`].
#[derive(Debug, Clone, Copy, Default)]
pub enum ImexBoundaryTerm {
    /// Zero-flux wall.
    #[default]
    Closed,
    /// Prescribed signed discharge (cfs) in the stored face-normal direction (`cells[0] -> cells[1]`),
    /// matching [`crate::dw::FaceTerm::Flux`].
    Flux { discharge: f64 },
    /// Prescribed external ghost stage (ft), coupled via the unified Local-Inertial momentum law.
    Stage { elevation: f64 },
    /// Manning normal-depth outflow boundary ($Q = \text{sign} \cdot K(z_{\text{cell}}) \sqrt{S_0}$),
    /// matching [`crate::boundary::BoundaryKind::NormalDepth`].
    NormalDepth { energy_slope: f64 },
}

/// Static partition statistics for a constructed [`SpatialImexSolver`].
#[derive(Debug, Clone, Copy)]
pub struct PartitionSummary {
    pub physical_cells: usize,
    pub explicit_cells: usize,
    pub implicit_cells: usize,
    pub ee_faces: usize,
    pub ei_faces: usize,
    pub ii_faces: usize,
    pub boundary_faces: usize,
    /// Total number of symbolic Cholesky analyses performed (`0` if explicit-only, `1` if implicit
    /// pocket is non-empty; never increases during stepping).
    pub symbolic_analyses: usize,
    pub min_explicit_dx_ft: f64,
    pub min_implicit_dx_ft: f64,
}

/// Per-step diagnostics returned by [`SpatialImexSolver::step`].
#[derive(Debug, Clone, Copy)]
pub struct ImexStepReport {
    pub dt: f64,
    pub implicit_iterations: usize,
    pub max_implicit_depth_residual_ft: f64,
    pub limited_cells: usize,
    pub max_explicit_cfl: f64,
    pub total_volume: f64,
    /// Exact net volume added to the domain during this step from `source_rates` and external
    /// boundaries ($\Delta t \sum_i S_i - \Delta t \sum_{f \in \partial\Omega} s_f Q_f$).
    pub net_boundary_inflow_volume: f64,
}

#[derive(Debug, Clone, Copy)]
struct IiFace {
    face: usize,
    local_a: usize,
    local_b: usize,
    csr_slot: usize,
}

#[derive(Debug, Clone, Copy)]
struct EiFace {
    face: usize,
    local_imp: usize,
    cell_exp: usize,
    /// `+1` if implicit cell is `face_cell_a`, `-1` if implicit cell is `face_cell_b`.
    imp_orient: i32,
}

#[derive(Debug, Clone, Copy)]
struct BoundaryFaceInfo {
    face: usize,
    cell: usize,
    /// `+1` if physical cell is `face_cell_a` (normal outward), `-1` if `face_cell_b`.
    orient: i32,
    local_imp: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct IiCoeff {
    area: f64,
    w: f64,
    q_known: f64,
    active: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct EiCoeff {
    area: f64,
    w: f64,
    q_known: f64,
    z_exp_eff: f64,
    active: bool,
}

#[derive(Debug, Clone, Copy)]
struct BcStageCoeff {
    face: usize,
    local_imp: usize,
    orient: i32,
    area: f64,
    w: f64,
    q_known: f64,
    z_ghost_eff: f64,
}

/// Persistent implicit SPD Casulli subsystem on $\Omega_I$ (zero per-step allocations or symbolic
/// re-analysis).
struct ImplicitSystem {
    imp_cells: Vec<usize>,
    ii_faces: Vec<IiFace>,
    ei_faces: Vec<EiFace>,
    matrix: CsrMatrix,
    solver: Box<dyn LinearSolver>,
    base_target: Vec<f64>,
    target: Vec<f64>,
    diag_weight: Vec<f64>,
    z_imp: Vec<f64>,
    rhs: Vec<f64>,
    delta: Vec<f64>,
    pressure: Vec<f64>,
    ii_coeffs: Vec<IiCoeff>,
    ei_coeffs: Vec<EiCoeff>,
    bc_stage_coeffs: Vec<BcStageCoeff>,
}

/// Unified Spatial IMEX 2D Subgrid Solver (`P05-A`).
pub struct SpatialImexSolver {
    soa: FlowAreaSoa,
    config: ImexConfig,
    partition: PartitionSummary,

    // Precomputed per-face geometry and static classification.
    face_inv_dx: Vec<f64>,
    face_kind: Vec<u8>,
    boundary_faces: Vec<BoundaryFaceInfo>,

    // Per-cell static classification and min incident interior separation.
    cell_is_implicit: Vec<bool>,
    cell_min_dx: Vec<f64>,

    // Persistent FP64 state and u8 HTAB segment hints.
    stage: Vec<f64>,
    volume: Vec<f64>,
    face_q: Vec<f64>,
    face_u: Vec<f64>,
    cell_hints: Vec<u8>,
    face_hints: Vec<u8>,

    // Optional implicit subsystem on $\Omega_I$ (`None` when 100% explicit).
    implicit: Option<ImplicitSystem>,

    // Persistent scratch for rare conservative positivity limiting.
    limit_queue: VecDeque<usize>,
    limit_in_queue: Vec<bool>,
    limit_touched: Vec<usize>,
    limit_is_touched: Vec<bool>,
    /// Trims applied to each cell in this limiter call; [`LIMITER_DONE`] once donor limited.
    limit_visits: Vec<u8>,
    /// Sink volume still requested from each cell the limiter is trimming, in ft^3.
    limit_sink: Vec<f64>,
}

impl SpatialImexSolver {
    /// Construct a `SpatialImexSolver` from a [`FlowArea`] using `faer` SPD Cholesky on $\Omega_I$
    /// (automatically selecting Nested Dissection for larger $\Omega_I$ and AMD for small pockets).
    #[cfg(feature = "faer")]
    pub fn new(
        area: &FlowArea,
        initial_stage: &[f64],
        config: ImexConfig,
    ) -> Result<Self, String> {
        let soa = FlowAreaSoa::from_flow_area(area)?;
        Self::from_soa(soa, initial_stage, config)
    }

    /// Construct a `SpatialImexSolver` directly from an owned [`FlowAreaSoa`].
    #[cfg(feature = "faer")]
    pub fn from_soa(
        soa: FlowAreaSoa,
        initial_stage: &[f64],
        config: ImexConfig,
    ) -> Result<Self, String> {
        Self::from_soa_with_solver_factory(soa, initial_stage, config, |n_imp| {
            use fast_unsteady_linalg::faer_spd::{FaerOptions, FaerSpdSolver, Ordering};
            let ordering = if n_imp >= 4_000 {
                Ordering::NestedDissection
            } else {
                Ordering::Amd
            };
            let opts = FaerOptions {
                ordering,
                threads: 1,
                ..FaerOptions::default()
            };
            Ok(Box::new(FaerSpdSolver::with_options(opts)))
        })
    }

    /// Construct a `SpatialImexSolver` from [`FlowAreaSoa`] with a custom [`LinearSolver`] factory
    /// (invoked only if the static implicit subset $\Omega_I$ is non-empty).
    pub fn from_soa_with_solver_factory<F>(
        soa: FlowAreaSoa,
        initial_stage: &[f64],
        config: ImexConfig,
        make_solver: F,
    ) -> Result<Self, String>
    where
        F: FnOnce(usize) -> Result<Box<dyn LinearSolver>, String>,
    {
        config.validate()?;
        let mesh = &soa.mesh;
        let n = mesh.physical_cell_count;
        let f_count = mesh.face_count;
        if initial_stage.len() != n {
            return Err(format!(
                "initial_stage length {} disagrees with physical cell count {n}",
                initial_stage.len()
            ));
        }

        let mut stage = vec![0.0_f64; n];
        let mut volume = vec![0.0_f64; n];
        let mut cell_hints = vec![0u8; n];
        for i in 0..n {
            let z = initial_stage[i];
            let z_min = f64::from(mesh.cell_min_elev[i]);
            if !z.is_finite() || z < z_min {
                return Err(format!(
                    "cell {i}: invalid initial stage {z} below cell invert {z_min}"
                ));
            }
            stage[i] = z;
            let sa = f64::from(mesh.cell_surface_area[i]);
            let (vol, _) =
                soa.tables
                    .cell_storage_with_hint(i, sa, z, &mut cell_hints[i]);
            volume[i] = vol;
        }

        let (face_dx, face_inv_dx) = compute_face_distances(mesh)?;

        // Effective finite-volume length scale per physical cell:
        // min of incident interior face separations, polygon hydraulic diameter (4A/P),
        // and minimum altitude proxy (A / L_max), catching single isolated slivers as well as
        // multi-cell breakline corridors on arbitrary 3-8-sided unstructured polygons.
        let mut cell_min_dx = vec![f64::INFINITY; n];
        for (f, &dx) in face_dx.iter().enumerate() {
            let a = mesh.face_cell_a[f] as usize;
            let b = mesh.face_cell_b[f] as usize;
            if a < n && b < n {
                if dx < cell_min_dx[a] {
                    cell_min_dx[a] = dx;
                }
                if dx < cell_min_dx[b] {
                    cell_min_dx[b] = dx;
                }
            }
        }
        for (i, min_dx) in cell_min_dx.iter_mut().enumerate() {
            let area = f64::from(mesh.cell_surface_area[i]);
            let mut perim = 0.0_f64;
            let mut max_len = 0.0_f64;
            for &packed in mesh.cell_faces_packed(i) {
                let (f, _) = unpack_oriented_face(packed);
                let len = f64::from(mesh.face_length[f]);
                perim += len;
                if len > max_len {
                    max_len = len;
                }
            }
            if area > 0.0 && perim > 0.0 {
                let hyd_diam = 4.0 * area / perim;
                if hyd_diam < *min_dx {
                    *min_dx = hyd_diam;
                }
            }
            if area > 0.0 && max_len > 0.0 {
                let min_width = area / max_len;
                if min_width < *min_dx {
                    *min_dx = min_width;
                }
            }
            if !min_dx.is_finite() {
                *min_dx = area.sqrt().max(1.0);
            }
        }

        // Static classification of $\Omega_I$.
        let cell_is_implicit = classify_implicit_cells(mesh, &cell_min_dx, &config);

        let mut imp_cells = Vec::new();
        let mut global_to_local = vec![NO_LOCAL_CELL; n];
        for (c, &is_imp) in cell_is_implicit.iter().enumerate() {
            if is_imp {
                global_to_local[c] = imp_cells.len() as u32;
                imp_cells.push(c);
            }
        }
        let n_imp = imp_cells.len();
        let n_exp = n - n_imp;

        // Classify faces into $\mathcal{F}_{EE}, \mathcal{F}_{EI}, \mathcal{F}_{II}$, and boundary.
        let mut face_kind = vec![FACE_KIND_EE; f_count];
        let mut ee_count = 0usize;
        let mut ei_faces = Vec::new();
        let mut ii_face_indices = Vec::new();
        let mut boundary_faces = Vec::new();
        for (f, kind) in face_kind.iter_mut().enumerate() {
            let a = mesh.face_cell_a[f] as usize;
            let b = mesh.face_cell_b[f] as usize;
            if a >= n || b >= n {
                *kind = FACE_KIND_BOUNDARY;
                if let Some((cell, orient)) = mesh.boundary_cell(f) {
                    boundary_faces.push(BoundaryFaceInfo {
                        face: f,
                        cell,
                        orient,
                        local_imp: global_to_local[cell],
                    });
                }
            } else {
                let imp_a = cell_is_implicit[a];
                let imp_b = cell_is_implicit[b];
                match (imp_a, imp_b) {
                    (false, false) => {
                        *kind = FACE_KIND_EE;
                        ee_count += 1;
                    }
                    (true, true) => {
                        *kind = FACE_KIND_II;
                        ii_face_indices.push(f);
                    }
                    (true, false) => {
                        *kind = FACE_KIND_EI;
                        ei_faces.push(EiFace {
                            face: f,
                            local_imp: global_to_local[a] as usize,
                            cell_exp: b,
                            imp_orient: 1,
                        });
                    }
                    (false, true) => {
                        *kind = FACE_KIND_EI;
                        ei_faces.push(EiFace {
                            face: f,
                            local_imp: global_to_local[b] as usize,
                            cell_exp: a,
                            imp_orient: -1,
                        });
                    }
                }
            }
        }

        let mut min_explicit_dx_ft = f64::INFINITY;
        let mut min_implicit_dx_ft = f64::INFINITY;
        for c in 0..n {
            if cell_is_implicit[c] {
                min_implicit_dx_ft = min_implicit_dx_ft.min(cell_min_dx[c]);
            } else {
                min_explicit_dx_ft = min_explicit_dx_ft.min(cell_min_dx[c]);
            }
        }
        if !min_explicit_dx_ft.is_finite() {
            min_explicit_dx_ft = 0.0;
        }
        if !min_implicit_dx_ft.is_finite() {
            min_implicit_dx_ft = 0.0;
        }

        let (implicit, symbolic_analyses) = if n_imp > 0 {
            let sys = build_implicit_system(
                mesh,
                imp_cells,
                &global_to_local,
                &ii_face_indices,
                ei_faces,
                make_solver,
            )?;
            (Some(sys), 1)
        } else {
            (None, 0)
        };

        let ii_count = ii_face_indices.len();
        let ei_count = implicit.as_ref().map_or(0, |s| s.ei_faces.len());
        let partition = PartitionSummary {
            physical_cells: n,
            explicit_cells: n_exp,
            implicit_cells: n_imp,
            ee_faces: ee_count,
            ei_faces: ei_count,
            ii_faces: ii_count,
            boundary_faces: boundary_faces.len(),
            symbolic_analyses,
            min_explicit_dx_ft,
            min_implicit_dx_ft,
        };

        Ok(Self {
            soa,
            config,
            partition,
            face_inv_dx,
            face_kind,
            boundary_faces,
            cell_is_implicit,
            cell_min_dx,
            stage,
            volume,
            face_q: vec![0.0; f_count],
            face_u: vec![0.0; f_count],
            cell_hints,
            face_hints: vec![0u8; f_count],
            implicit,
            limit_queue: VecDeque::new(),
            limit_in_queue: vec![false; n],
            limit_touched: Vec::new(),
            limit_is_touched: vec![false; n],
            limit_visits: vec![0; n],
            limit_sink: vec![0.0; n],
        })
    }

    pub fn stage(&self) -> &[f64] {
        &self.stage
    }

    pub fn volume(&self) -> &[f64] {
        &self.volume
    }

    pub fn discharge(&self) -> &[f64] {
        &self.face_q
    }

    pub fn velocity(&self) -> &[f64] {
        &self.face_u
    }

    pub fn total_volume(&self) -> f64 {
        kahan_sum(&self.volume)
    }

    pub fn partition(&self) -> PartitionSummary {
        self.partition
    }

    pub fn soa(&self) -> &FlowAreaSoa {
        &self.soa
    }

    /// Initialize interior face velocities to local Manning equilibrium
    /// ($u_k = \operatorname{sign}(\Delta z)\frac{R_k^{2/3}}{n_{\text{eng},k}}\sqrt{|\Delta z / \Delta x_k|}$)
    /// for models that start with a non-horizontal sloping baseflow water surface (eliminating
    /// artificial $u=0$ startup transients against zero-inertia Diffusion Wave). Identically zero
    /// on flat pools and dry faces.
    pub fn initialize_manning_equilibrium_velocity(&mut self) {
        let mesh = &self.soa.mesh;
        let tables = &self.soa.tables;
        let n = mesh.physical_cell_count;
        let manning_override_eng = self
            .config
            .manning_n_override
            .map(|n_si| n_si * MANNING_ENGLISH_SCALE);

        for f in 0..mesh.face_count {
            let a = mesh.face_cell_a[f] as usize;
            let b = mesh.face_cell_b[f] as usize;
            if a >= n || b >= n {
                continue;
            }
            let za = self.stage[a];
            let zb = self.stage[b];
            let z_min_f = f64::from(mesh.face_min_elev[f]);
            let z_min_a = f64::from(mesh.cell_min_elev[a]);
            let z_min_b = f64::from(mesh.cell_min_elev[b]);
            if (za <= z_min_f && zb <= z_min_f)
                || !wet_interior_face(za, zb, z_min_a, z_min_b, z_min_f)
            {
                self.face_u[f] = 0.0;
                self.face_q[f] = 0.0;
                continue;
            }
            let dz = za.max(z_min_f) - zb.max(z_min_f);
            if dz == 0.0 {
                self.face_u[f] = 0.0;
                self.face_q[f] = 0.0;
                continue;
            }
            let face_stage = interior_face_stage([za, zb], [z_min_a, z_min_b], z_min_f);
            let (sec, radius) = tables.face_section_with_hint(
                f,
                f64::from(mesh.face_length[f]),
                face_stage,
                MANNING_ENGLISH_SCALE,
                &mut self.face_hints[f],
            );
            let n_eng = manning_override_eng.unwrap_or(sec.manning_n);
            if sec.area <= 0.0 || radius <= MINIMUM_FACE_RADIUS_FT || n_eng <= 0.0 {
                self.face_u[f] = 0.0;
                self.face_q[f] = 0.0;
                continue;
            }
            let slope = (dz.abs() * self.face_inv_dx[f]).max(0.0);
            let r23 = fast_cbrt(radius * radius);
            let speed = (r23 / n_eng) * slope.sqrt();
            let u = dz.signum() * speed;
            self.face_u[f] = u;
            self.face_q[f] = sec.area * u;
        }
    }

    /// Estimate the maximum stable explicit step on $\Omega_E$ from current depths:
    /// $\min_{i \in \Omega_E} \alpha \Delta x_i / \sqrt{g h_i}$ (returns `f64::INFINITY` if
    /// $\Omega_E$ is empty or completely dry).
    pub fn suggested_explicit_dt(&self) -> f64 {
        let g = self.config.gravity;
        let alpha = self.config.cfl_alpha;
        let mut dt_min = f64::INFINITY;
        for c in 0..self.soa.mesh.physical_cell_count {
            if self.cell_is_implicit[c] {
                continue;
            }
            let depth = self.stage[c] - f64::from(self.soa.mesh.cell_min_elev[c]);
            if depth > 1e-6 {
                let celerity = (g * depth).sqrt();
                let dt_c = alpha * self.cell_min_dx[c] / celerity;
                if dt_c < dt_min {
                    dt_min = dt_c;
                }
            }
        }
        dt_min
    }

    /// Advance the 2D state by `dt` seconds.
    ///
    /// - `source_rates`: per-physical-cell volumetric source rate in cfs (positive into cell).
    /// - `boundary_terms`: either empty (`&[]`, treating all external faces as closed walls) or
    ///   length `face_count`.
    pub fn step(
        &mut self,
        dt: f64,
        source_rates: &[f64],
        boundary_terms: &[ImexBoundaryTerm],
    ) -> Result<ImexStepReport, String> {
        let mesh = &self.soa.mesh;
        let tables = &self.soa.tables;
        let n = mesh.physical_cell_count;
        let f_count = mesh.face_count;

        if !(dt.is_finite() && dt > 0.0) {
            return Err(format!("invalid IMEX timestep dt={dt}"));
        }
        if source_rates.len() != n {
            return Err(format!(
                "source_rates length {} disagrees with physical cell count {n}",
                source_rates.len()
            ));
        }
        if !boundary_terms.is_empty() && boundary_terms.len() != f_count {
            return Err(format!(
                "boundary_terms length {} disagrees with face count {f_count}",
                boundary_terms.len()
            ));
        }

        let g = self.config.gravity;
        let g_dt = g * dt;
        let theta = self.config.theta_imp;
        let manning_override_eng = self
            .config
            .manning_n_override
            .map(|n_si| n_si * MANNING_ENGLISH_SCALE);

        // ------------------------------------------------------------------
        // Step A: External boundary faces (prescribed Flux / NormalDepth / explicit Stage).
        // Implicit Stage boundary faces are collected for Step C.
        // ------------------------------------------------------------------
        if let Some(sys) = self.implicit.as_mut() {
            sys.bc_stage_coeffs.clear();
            for (r, &c) in sys.imp_cells.iter().enumerate() {
                sys.base_target[r] = self.volume[c] + dt * source_rates[c];
            }
        }

        for bc in &self.boundary_faces {
            let f = bc.face;
            let term = boundary_terms
                .get(f)
                .copied()
                .unwrap_or(ImexBoundaryTerm::Closed);
            match term {
                ImexBoundaryTerm::Closed => {
                    self.face_q[f] = 0.0;
                    self.face_u[f] = 0.0;
                }
                ImexBoundaryTerm::Flux { discharge } => {
                    self.face_q[f] = discharge;
                    let z_c = self.stage[bc.cell];
                    let (sec, _) = tables.face_section_with_hint(
                        f,
                        f64::from(mesh.face_length[f]),
                        z_c,
                        MANNING_ENGLISH_SCALE,
                        &mut self.face_hints[f],
                    );
                    self.face_u[f] = if sec.area > 0.0 {
                        discharge / sec.area
                    } else {
                        0.0
                    };
                    if bc.local_imp != NO_LOCAL_CELL
                        && let Some(sys) = self.implicit.as_mut()
                    {
                        sys.base_target[bc.local_imp as usize] -=
                            dt * f64::from(bc.orient) * discharge;
                    }
                }
                ImexBoundaryTerm::NormalDepth { energy_slope } => {
                    let z_c = self.stage[bc.cell];
                    let z_min_f = f64::from(mesh.face_min_elev[f]);
                    let z_min_c = f64::from(mesh.cell_min_elev[bc.cell]);
                    let q = if energy_slope > MINIMUM_NORMAL_SLOPE
                        && z_c > z_min_c
                        && z_c > z_min_f
                    {
                        let (sec, radius) = tables.face_section_with_hint(
                            f,
                            f64::from(mesh.face_length[f]),
                            z_c,
                            MANNING_ENGLISH_SCALE,
                            &mut self.face_hints[f],
                        );
                        let n_eng = manning_override_eng.unwrap_or(sec.manning_n);
                        if sec.area > 0.0 && radius > MINIMUM_FACE_RADIUS_FT && n_eng > 0.0 {
                            let r23 = fast_cbrt(radius * radius);
                            let conveyance = (r23 / n_eng) * sec.area;
                            let q_out = conveyance * energy_slope.sqrt();
                            let q_signed = f64::from(bc.orient) * q_out;
                            self.face_u[f] = q_signed / sec.area;
                            q_signed
                        } else {
                            self.face_u[f] = 0.0;
                            0.0
                        }
                    } else {
                        self.face_u[f] = 0.0;
                        0.0
                    };
                    self.face_q[f] = q;
                    if bc.local_imp != NO_LOCAL_CELL
                        && let Some(sys) = self.implicit.as_mut()
                    {
                        sys.base_target[bc.local_imp as usize] -= dt * f64::from(bc.orient) * q;
                    }
                }
                ImexBoundaryTerm::Stage { elevation } => {
                    let z_c = self.stage[bc.cell];
                    let z_min_c = f64::from(mesh.cell_min_elev[bc.cell]);
                    let z_min_f = f64::from(mesh.face_min_elev[f]);
                    let face_stage = z_c.max(elevation);
                    if face_stage <= z_min_f
                        || (z_c <= z_min_c && (elevation <= z_min_f || elevation <= z_c))
                    {
                        self.face_q[f] = 0.0;
                        self.face_u[f] = 0.0;
                    } else {
                        let (sec, radius) = tables.face_section_with_hint(
                            f,
                            f64::from(mesh.face_length[f]),
                            face_stage,
                            MANNING_ENGLISH_SCALE,
                            &mut self.face_hints[f],
                        );
                        let n_eng = manning_override_eng.unwrap_or(sec.manning_n);
                        if sec.area <= 0.0 || radius <= MINIMUM_FACE_RADIUS_FT || n_eng <= 0.0 {
                            self.face_q[f] = 0.0;
                            self.face_u[f] = 0.0;
                        } else {
                            let z_c_eff = z_c.max(z_min_f);
                            let z_g_eff = elevation.max(z_min_f);
                            let inv_dx = self.face_inv_dx[f];
                            let dz_dir = f64::from(bc.orient) * (z_c_eff - z_g_eff);
                            let u_old = self.face_u[f];
                            let u_star = u_old + g_dt * inv_dx * dz_dir;
                            let gamma = unified_manning_gamma(radius, n_eng, u_star.abs(), g_dt);
                            if bc.local_imp == NO_LOCAL_CELL {
                                // Explicit boundary cell: evaluate unified LIA directly.
                                let u_new = gamma * u_star;
                                self.face_u[f] = u_new;
                                self.face_q[f] = sec.area * u_new;
                            } else if let Some(sys) = self.implicit.as_mut() {
                                let w = g * theta * dt * gamma * sec.area * inv_dx;
                                let q_known = gamma
                                    * sec.area
                                    * (u_old + g * (1.0 - theta) * dt * inv_dx * dz_dir);
                                sys.bc_stage_coeffs.push(BcStageCoeff {
                                    face: f,
                                    local_imp: bc.local_imp as usize,
                                    orient: bc.orient,
                                    area: sec.area,
                                    w,
                                    q_known,
                                    z_ghost_eff: z_g_eff,
                                });
                            }
                        }
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Step B (Pass 1): Atomic-free explicit bulk face fluxes on $\mathcal{F}_{EE}$.
        // ------------------------------------------------------------------
        let max_explicit_cfl = self.compute_explicit_ee_fluxes(dt, g, g_dt, manning_override_eng);

        // ------------------------------------------------------------------
        // Step C: Unified Local-Inertial Casulli SPD solve on $\Omega_I$ ($\mathcal{F}_{II} \cup \mathcal{F}_{EI}$).
        // ------------------------------------------------------------------
        let (implicit_iterations, max_implicit_depth_residual_ft) =
            self.solve_implicit_pocket(dt, g, g_dt, theta, manning_override_eng)?;

        // ------------------------------------------------------------------
        // Step D (Pass 2): Atomic-free cell volume gather & exact $V_i^{-1}(V)$ inversion.
        // ------------------------------------------------------------------
        let (any_underflow, mut total_volume, total_source_rate) =
            self.update_cell_volumes_and_stages(dt, source_rates);

        // ------------------------------------------------------------------
        // Step E: Sparse conservative positivity-preserving outflow limiter (cold path).
        // ------------------------------------------------------------------
        let (limited_cells, unrealized_sink_volume) = if any_underflow {
            let limited = self.apply_conservative_positivity_limiter(dt, source_rates);
            total_volume = kahan_sum(&self.volume);
            limited
        } else {
            (0, 0.0)
        };

        // Compute exact net volume entering the domain over this step (for conservation audits).
        let source_vol = total_source_rate * dt + unrealized_sink_volume;
        let mut bc_outflow_vol = 0.0_f64;
        for bc in &self.boundary_faces {
            bc_outflow_vol += f64::from(bc.orient) * self.face_q[bc.face];
        }
        let net_boundary_inflow_volume = source_vol - dt * bc_outflow_vol;

        Ok(ImexStepReport {
            dt,
            implicit_iterations,
            max_implicit_depth_residual_ft,
            limited_cells,
            max_explicit_cfl,
            total_volume,
            net_boundary_inflow_volume,
        })
    }

    fn compute_explicit_ee_fluxes(
        &mut self,
        dt: f64,
        g: f64,
        g_dt: f64,
        manning_override_eng: Option<f64>,
    ) -> f64 {
        if self.partition.ee_faces == 0 {
            return 0.0;
        }
        let mesh = &self.soa.mesh;
        let tables = &self.soa.tables;
        let stage = &self.stage;
        let face_kind = &self.face_kind;
        let face_inv_dx = &self.face_inv_dx;
        let face_q = &mut self.face_q;
        let face_u = &mut self.face_u;
        let face_hints = &mut self.face_hints;

        let eval_chunk =
            |start: usize, q_chunk: &mut [f64], u_chunk: &mut [f64], hint_chunk: &mut [u8]| -> f64 {
                let mut local_max_r_inv_dx2 = 0.0_f64;
                for offset in 0..q_chunk.len() {
                    let f = start + offset;
                    if face_kind[f] != FACE_KIND_EE {
                        continue;
                    }
                    let a = mesh.face_cell_a[f] as usize;
                    let b = mesh.face_cell_b[f] as usize;
                    let za = stage[a];
                    let zb = stage[b];
                    let z_min_f = f64::from(mesh.face_min_elev[f]);
                    if za <= z_min_f && zb <= z_min_f {
                        q_chunk[offset] = 0.0;
                        u_chunk[offset] = 0.0;
                        continue;
                    }
                    let z_min_a = f64::from(mesh.cell_min_elev[a]);
                    let z_min_b = f64::from(mesh.cell_min_elev[b]);
                    if !wet_interior_face(za, zb, z_min_a, z_min_b, z_min_f) {
                        q_chunk[offset] = 0.0;
                        u_chunk[offset] = 0.0;
                        continue;
                    }
                    let face_stage = interior_face_stage([za, zb], [z_min_a, z_min_b], z_min_f);
                    let (sec, radius) = tables.face_section_with_hint(
                        f,
                        f64::from(mesh.face_length[f]),
                        face_stage,
                        MANNING_ENGLISH_SCALE,
                        &mut hint_chunk[offset],
                    );
                    let n_eng = manning_override_eng.unwrap_or(sec.manning_n);
                    if sec.area <= 0.0 || radius <= MINIMUM_FACE_RADIUS_FT || n_eng <= 0.0 {
                        q_chunk[offset] = 0.0;
                        u_chunk[offset] = 0.0;
                        continue;
                    }
                    let inv_dx = face_inv_dx[f];
                    let za_eff = za.max(z_min_f);
                    let zb_eff = zb.max(z_min_f);
                    let u_old = u_chunk[offset];
                    let u_star = u_old + g_dt * inv_dx * (za_eff - zb_eff);
                    let u_new = if u_star == 0.0 {
                        0.0
                    } else {
                        let gamma = unified_manning_gamma(radius, n_eng, u_star.abs(), g_dt);
                        gamma * u_star
                    };
                    u_chunk[offset] = u_new;
                    q_chunk[offset] = sec.area * u_new;

                    let r_inv_dx2 = radius * inv_dx * inv_dx;
                    if r_inv_dx2 > local_max_r_inv_dx2 {
                        local_max_r_inv_dx2 = r_inv_dx2;
                    }
                }
                local_max_r_inv_dx2
            };

        let max_r_inv_dx2 = if let Some(pool) = self
            .config
            .workers
            .as_deref()
            .filter(|_| mesh.face_count >= self.config.parallel_threshold)
        {
            pool.install(|| {
                face_q
                    .par_chunks_mut(PARALLEL_CHUNK_SIZE)
                    .zip(face_u.par_chunks_mut(PARALLEL_CHUNK_SIZE))
                    .zip(face_hints.par_chunks_mut(PARALLEL_CHUNK_SIZE))
                    .enumerate()
                    .map(|(chunk_idx, ((qc, uc), hc))| {
                        eval_chunk(chunk_idx * PARALLEL_CHUNK_SIZE, qc, uc, hc)
                    })
                    .reduce(|| 0.0_f64, f64::max)
            })
        } else {
            eval_chunk(0, face_q, face_u, face_hints)
        };
        dt * (g * max_r_inv_dx2).sqrt()
    }

    fn solve_implicit_pocket(
        &mut self,
        dt: f64,
        g: f64,
        g_dt: f64,
        theta: f64,
        manning_override_eng: Option<f64>,
    ) -> Result<(usize, f64), String> {
        let Some(sys) = self.implicit.as_mut() else {
            return Ok((0, 0.0));
        };
        let mesh = &self.soa.mesh;
        let tables = &self.soa.tables;
        let stage = &self.stage;
        let face_inv_dx = &self.face_inv_dx;
        let n_imp = sys.imp_cells.len();

        sys.matrix.values.fill(0.0);
        sys.diag_weight.fill(0.0);
        sys.target.copy_from_slice(&sys.base_target);

        // 1. Assemble $\mathcal{F}_{II}$ faces (both cells in $\Omega_I$).
        for (idx, ii) in sys.ii_faces.iter().enumerate() {
            let f = ii.face;
            let a = mesh.face_cell_a[f] as usize;
            let b = mesh.face_cell_b[f] as usize;
            let za = stage[a];
            let zb = stage[b];
            let z_min_f = f64::from(mesh.face_min_elev[f]);
            let z_min_a = f64::from(mesh.cell_min_elev[a]);
            let z_min_b = f64::from(mesh.cell_min_elev[b]);

            if (za <= z_min_f && zb <= z_min_f)
                || !wet_interior_face(za, zb, z_min_a, z_min_b, z_min_f)
            {
                sys.ii_coeffs[idx] = IiCoeff::default();
                self.face_q[f] = 0.0;
                self.face_u[f] = 0.0;
                continue;
            }
            let face_stage = interior_face_stage([za, zb], [z_min_a, z_min_b], z_min_f);
            let (sec, radius) = tables.face_section_with_hint(
                f,
                f64::from(mesh.face_length[f]),
                face_stage,
                MANNING_ENGLISH_SCALE,
                &mut self.face_hints[f],
            );
            let n_eng = manning_override_eng.unwrap_or(sec.manning_n);
            if sec.area <= 0.0 || radius <= MINIMUM_FACE_RADIUS_FT || n_eng <= 0.0 {
                sys.ii_coeffs[idx] = IiCoeff::default();
                self.face_q[f] = 0.0;
                self.face_u[f] = 0.0;
                continue;
            }
            let inv_dx = face_inv_dx[f];
            let za_eff = za.max(z_min_f);
            let zb_eff = zb.max(z_min_f);
            let u_old = self.face_u[f];
            let u_star = u_old + g_dt * inv_dx * (za_eff - zb_eff);
            let gamma = unified_manning_gamma(radius, n_eng, u_star.abs(), g_dt);

            let w = g * theta * dt * gamma * sec.area * inv_dx;
            let vol_w = dt * w;
            let q_known =
                gamma * sec.area * (u_old + g * (1.0 - theta) * dt * inv_dx * (za_eff - zb_eff));

            sys.ii_coeffs[idx] = IiCoeff {
                area: sec.area,
                w,
                q_known,
                active: true,
            };

            sys.matrix.values[ii.csr_slot] -= vol_w;
            sys.diag_weight[ii.local_a] += vol_w;
            sys.diag_weight[ii.local_b] += vol_w;
            sys.target[ii.local_a] -= dt * q_known;
            sys.target[ii.local_b] += dt * q_known;
        }

        // 2. Assemble $\mathcal{F}_{EI}$ interface faces (explicit neighbor held at sill-clamped $z^n$).
        for (idx, ei) in sys.ei_faces.iter().enumerate() {
            let f = ei.face;
            let a = mesh.face_cell_a[f] as usize;
            let b = mesh.face_cell_b[f] as usize;
            let za = stage[a];
            let zb = stage[b];
            let z_min_f = f64::from(mesh.face_min_elev[f]);
            let z_min_a = f64::from(mesh.cell_min_elev[a]);
            let z_min_b = f64::from(mesh.cell_min_elev[b]);

            if (za <= z_min_f && zb <= z_min_f)
                || !wet_interior_face(za, zb, z_min_a, z_min_b, z_min_f)
            {
                sys.ei_coeffs[idx] = EiCoeff::default();
                self.face_q[f] = 0.0;
                self.face_u[f] = 0.0;
                continue;
            }
            let face_stage = interior_face_stage([za, zb], [z_min_a, z_min_b], z_min_f);
            let (sec, radius) = tables.face_section_with_hint(
                f,
                f64::from(mesh.face_length[f]),
                face_stage,
                MANNING_ENGLISH_SCALE,
                &mut self.face_hints[f],
            );
            let n_eng = manning_override_eng.unwrap_or(sec.manning_n);
            if sec.area <= 0.0 || radius <= MINIMUM_FACE_RADIUS_FT || n_eng <= 0.0 {
                sys.ei_coeffs[idx] = EiCoeff::default();
                self.face_q[f] = 0.0;
                self.face_u[f] = 0.0;
                continue;
            }
            let inv_dx = face_inv_dx[f];
            let za_eff = za.max(z_min_f);
            let zb_eff = zb.max(z_min_f);
            let u_old = self.face_u[f];
            let u_star = u_old + g_dt * inv_dx * (za_eff - zb_eff);
            let gamma = unified_manning_gamma(radius, n_eng, u_star.abs(), g_dt);

            let w = g * theta * dt * gamma * sec.area * inv_dx;
            let vol_w = dt * w;
            let q_known =
                gamma * sec.area * (u_old + g * (1.0 - theta) * dt * inv_dx * (za_eff - zb_eff));
            let z_exp_eff = stage[ei.cell_exp].max(z_min_f);

            sys.ei_coeffs[idx] = EiCoeff {
                area: sec.area,
                w,
                q_known,
                z_exp_eff,
                active: true,
            };

            sys.diag_weight[ei.local_imp] += vol_w;
            sys.target[ei.local_imp] +=
                vol_w * z_exp_eff - dt * f64::from(ei.imp_orient) * q_known;
        }

        // 3. Assemble implicit Stage boundary faces.
        for bc in &sys.bc_stage_coeffs {
            let vol_w = dt * bc.w;
            sys.diag_weight[bc.local_imp] += vol_w;
            sys.target[bc.local_imp] +=
                vol_w * bc.z_ghost_eff - dt * f64::from(bc.orient) * bc.q_known;
        }

        // 4. Casulli SPD Newton loop on $\Omega_I$ (monotone, globally convergent M-matrix).
        for (r, &c) in sys.imp_cells.iter().enumerate() {
            sys.z_imp[r] = stage[c];
        }

        let tol = self.config.implicit_volume_tol_ft;
        let max_iters = self.config.implicit_max_iterations;
        let mut iterations = 0usize;
        let mut max_depth_res = 0.0_f64;

        for _ in 0..max_iters {
            for r in 0..n_imp {
                let c = sys.imp_cells[r];
                let sa = f64::from(mesh.cell_surface_area[c]);
                let (vol, surf) = tables.cell_storage_with_hint(
                    c,
                    sa,
                    sys.z_imp[r],
                    &mut self.cell_hints[c],
                );
                sys.rhs[r] = sys.target[r] - vol;
                let diag_val = surf + sys.diag_weight[r];
                let diag_slot = sys.matrix.pattern.row_ptr[r];
                sys.matrix.values[diag_slot] = if diag_val > 0.0 {
                    diag_val
                } else {
                    sa.max(1.0)
                };
            }

            sym_pressure_product(
                &sys.matrix,
                &sys.diag_weight,
                &sys.z_imp,
                &mut sys.pressure,
            );

            max_depth_res = 0.0;
            for r in 0..n_imp {
                sys.rhs[r] -= sys.pressure[r];
                let c = sys.imp_cells[r];
                let sa = f64::from(mesh.cell_surface_area[c]);
                let diag_slot = sys.matrix.pattern.row_ptr[r];
                let surf = (sys.matrix.values[diag_slot] - sys.diag_weight[r]).max(0.0);
                let res_area = surf.max(RESIDUAL_AREA_FRACTION * sa).max(1e-12);
                let depth_res = sys.rhs[r].abs() / res_area;
                if depth_res > max_depth_res {
                    max_depth_res = depth_res;
                }
            }

            if max_depth_res <= tol {
                break;
            }

            sys.solver
                .factor_solve(&sys.matrix, &sys.rhs, &mut sys.delta)
                .map_err(|e| format!("IMEX implicit SPD solve failed: {e}"))?;

            let mut max_dz = 0.0_f64;
            for r in 0..n_imp {
                let dz = sys.delta[r];
                if !dz.is_finite() {
                    return Err(format!(
                        "IMEX implicit cell {} produced non-finite stage increment",
                        sys.imp_cells[r]
                    ));
                }
                sys.z_imp[r] += dz;
                let abs_dz = dz.abs();
                if abs_dz > max_dz {
                    max_dz = abs_dz;
                }
            }
            iterations += 1;
            if max_dz <= tol {
                break;
            }
        }

        // 5. Recover exact face discharges on $\mathcal{F}_{II}$, $\mathcal{F}_{EI}$, and implicit Stage BCs.
        for (ii, coeff) in sys.ii_faces.iter().zip(&sys.ii_coeffs) {
            if coeff.active {
                let q = coeff.q_known + coeff.w * (sys.z_imp[ii.local_a] - sys.z_imp[ii.local_b]);
                self.face_q[ii.face] = q;
                self.face_u[ii.face] = q / coeff.area;
            }
        }
        for (ei, coeff) in sys.ei_faces.iter().zip(&sys.ei_coeffs) {
            if coeff.active {
                let dz_ab = if ei.imp_orient > 0 {
                    sys.z_imp[ei.local_imp] - coeff.z_exp_eff
                } else {
                    coeff.z_exp_eff - sys.z_imp[ei.local_imp]
                };
                let q = coeff.q_known + coeff.w * dz_ab;
                self.face_q[ei.face] = q;
                self.face_u[ei.face] = q / coeff.area;
            }
        }
        for bc in &sys.bc_stage_coeffs {
            let dz_dir = f64::from(bc.orient) * (sys.z_imp[bc.local_imp] - bc.z_ghost_eff);
            let q = bc.q_known + bc.w * dz_dir;
            self.face_q[bc.face] = q;
            self.face_u[bc.face] = q / bc.area;
        }

        Ok((iterations, max_depth_res))
    }

    fn update_cell_volumes_and_stages(
        &mut self,
        dt: f64,
        source_rates: &[f64],
    ) -> (bool, f64, f64) {
        let mesh = &self.soa.mesh;
        let tables = &self.soa.tables;
        let n = mesh.physical_cell_count;
        let face_q = &self.face_q;
        let stage = &mut self.stage;
        let volume = &mut self.volume;
        let cell_hints = &mut self.cell_hints;
        let underflow = AtomicBool::new(false);

        let update_chunk = |start: usize,
                            vol_chunk: &mut [f64],
                            stage_chunk: &mut [f64],
                            hint_chunk: &mut [u8]|
         -> (f64, f64) {
            let mut local_underflow = false;
            let mut vol_sum = 0.0_f64;
            let mut vol_comp = 0.0_f64;
            let mut src_sum = 0.0_f64;
            let mut src_comp = 0.0_f64;
            for offset in 0..vol_chunk.len() {
                let c = start + offset;
                let src = source_rates[c];
                let sy = src - src_comp;
                let st = src_sum + sy;
                src_comp = (st - src_sum) - sy;
                src_sum = st;

                let mut net_outflow = 0.0_f64;
                for &packed in mesh.cell_faces_packed(c) {
                    let (f, orient) = unpack_oriented_face(packed);
                    net_outflow += f64::from(orient) * face_q[f];
                }
                let dv = dt * (src - net_outflow);
                let v_final = if dv == 0.0 {
                    vol_chunk[offset]
                } else {
                    let v_new = vol_chunk[offset] + dv;
                    vol_chunk[offset] = v_new;
                    if v_new < 0.0 {
                        local_underflow = true;
                    } else {
                        stage_chunk[offset] = tables.invert_cell_volume_with_hint(
                            c,
                            f64::from(mesh.cell_surface_area[c]),
                            v_new,
                            &mut hint_chunk[offset],
                        );
                    }
                    v_new
                };
                let vy = v_final - vol_comp;
                let vt = vol_sum + vy;
                vol_comp = (vt - vol_sum) - vy;
                vol_sum = vt;
            }
            if local_underflow {
                underflow.store(true, Ordering::Relaxed);
            }
            (vol_sum, src_sum)
        };

        let (total_volume, total_source_rate) = if let Some(pool) = self
            .config
            .workers
            .as_deref()
            .filter(|_| n >= self.config.parallel_threshold)
        {
            let chunk_sums: Vec<(f64, f64)> = pool.install(|| {
                volume
                    .par_chunks_mut(PARALLEL_CHUNK_SIZE)
                    .zip(stage.par_chunks_mut(PARALLEL_CHUNK_SIZE))
                    .zip(cell_hints.par_chunks_mut(PARALLEL_CHUNK_SIZE))
                    .enumerate()
                    .map(|(chunk_idx, ((vc, sc), hc))| {
                        update_chunk(chunk_idx * PARALLEL_CHUNK_SIZE, vc, sc, hc)
                    })
                    .collect()
            });
            let mut v_sum = 0.0_f64;
            let mut v_c = 0.0_f64;
            let mut s_sum = 0.0_f64;
            let mut s_c = 0.0_f64;
            for (v, s) in chunk_sums {
                let vy = v - v_c;
                let vt = v_sum + vy;
                v_c = (vt - v_sum) - vy;
                v_sum = vt;
                let sy = s - s_c;
                let st = s_sum + sy;
                s_c = (st - s_sum) - sy;
                s_sum = st;
            }
            (v_sum, s_sum)
        } else {
            update_chunk(0, volume, stage, cell_hints)
        };

        (
            underflow.load(Ordering::Relaxed),
            total_volume,
            total_source_rate,
        )
    }

    /// Sparse, mass-conserving outflow limiter leaving $V_i^{n+1} \ge 0$ in every cell, for any
    /// face discharges and any sink rates, provided $V_i^n \ge 0$. Returns the number of cells
    /// trimmed and the sink volume that could not be taken.
    ///
    /// A cell in deficit has all of its outflows (faces and sink) scaled by one factor, and each
    /// face keeps a single discharge shared by both sides, so no water is made or lost. The first
    /// [`LIMITER_INFLOW_CREDIT_VISITS`] trims remove only the deficit, which lets a cell pass on
    /// the water it is still receiving. Trimming a neighbour can reopen that deficit, and around a
    /// circulation it can do so indefinitely, so the next trim is the donor limit
    /// $\min(1, A_i / O_i)$ with $A_i = V_i^n + \Delta t\,\max(s_i, 0)$ and $O_i$ the outflow
    /// volume. That limit counts on no inflow, so the cell cannot go negative again. Each cell is
    /// therefore trimmed a bounded number of times and the queue always empties.
    fn apply_conservative_positivity_limiter(
        &mut self,
        dt: f64,
        source_rates: &[f64],
    ) -> (usize, f64) {
        let mesh = &self.soa.mesh;
        let tables = &self.soa.tables;
        let n = mesh.physical_cell_count;

        self.limit_queue.clear();
        self.limit_touched.clear();
        for c in 0..n {
            if self.volume[c] < 0.0 {
                self.limit_queue.push_back(c);
                self.limit_in_queue[c] = true;
                self.limit_touched.push(c);
                self.limit_is_touched[c] = true;
            }
        }

        let mut limited_cells = 0usize;
        let mut unrealized_sink = 0.0_f64;

        while let Some(c) = self.limit_queue.pop_front() {
            self.limit_in_queue[c] = false;
            let visits = self.limit_visits[c];
            if self.volume[c] >= 0.0 || visits == LIMITER_DONE {
                continue;
            }
            let deficit = -self.volume[c];
            if visits == 0 {
                self.limit_sink[c] = dt * (-source_rates[c]).max(0.0);
            }
            let mut out_vol = self.limit_sink[c];
            let mut in_vol = 0.0_f64;
            for &packed in mesh.cell_faces_packed(c) {
                let (f, orient) = unpack_oriented_face(packed);
                let out_q = f64::from(orient) * self.face_q[f];
                if out_q > 0.0 {
                    out_vol += dt * out_q;
                } else {
                    in_vol -= dt * out_q;
                }
            }
            if out_vol <= 0.0 || deficit <= LIMITER_ROUNDING * (out_vol + in_vol) {
                continue;
            }
            if visits == 0 {
                limited_cells += 1;
            }
            let scale = if visits < LIMITER_INFLOW_CREDIT_VISITS {
                self.limit_visits[c] = visits + 1;
                (out_vol - deficit) / out_vol
            } else {
                self.limit_visits[c] = LIMITER_DONE;
                // `volume + outflow - inflow` is unchanged by trimming and equals A_i.
                (self.volume[c] + out_vol - in_vol) / out_vol
            }
            .clamp(0.0, 1.0);

            let sink = self.limit_sink[c];
            if sink > 0.0 {
                let kept = sink * scale;
                self.limit_sink[c] = kept;
                self.volume[c] += sink - kept;
                unrealized_sink += sink - kept;
            }

            for &packed in mesh.cell_faces_packed(c) {
                let (f, orient) = unpack_oriented_face(packed);
                let out_q = f64::from(orient) * self.face_q[f];
                if out_q <= 0.0 {
                    continue;
                }
                let q_prev = self.face_q[f];
                let q_new = q_prev * scale;
                let dq = q_new - q_prev;
                self.face_q[f] = q_new;
                self.face_u[f] *= scale;
                let dv_face = dt * dq;

                let a = mesh.face_cell_a[f] as usize;
                let b = mesh.face_cell_b[f] as usize;
                if a < n {
                    self.volume[a] -= dv_face;
                    if !self.limit_is_touched[a] {
                        self.limit_is_touched[a] = true;
                        self.limit_touched.push(a);
                    }
                    if self.volume[a] < 0.0 && !self.limit_in_queue[a] {
                        self.limit_in_queue[a] = true;
                        self.limit_queue.push_back(a);
                    }
                }
                if b < n {
                    self.volume[b] += dv_face;
                    if !self.limit_is_touched[b] {
                        self.limit_is_touched[b] = true;
                        self.limit_touched.push(b);
                    }
                    if self.volume[b] < 0.0 && !self.limit_in_queue[b] {
                        self.limit_in_queue[b] = true;
                        self.limit_queue.push_back(b);
                    }
                }
            }
        }

        // Re-invert stages for all touched cells and clear scratch state.
        for &c in &self.limit_touched {
            // Only rounding residue can still be below zero here.
            if self.volume[c] < 0.0 {
                self.volume[c] = 0.0;
            }
            let sa = f64::from(mesh.cell_surface_area[c]);
            self.stage[c] =
                tables.invert_cell_volume_with_hint(c, sa, self.volume[c], &mut self.cell_hints[c]);
            self.limit_is_touched[c] = false;
            self.limit_in_queue[c] = false;
            self.limit_visits[c] = 0;
        }
        self.limit_touched.clear();
        self.limit_queue.clear();

        (limited_cells, unrealized_sink)
    }
}

/// Deficit-only trims a cell gets before the limiter applies the donor limit.
const LIMITER_INFLOW_CREDIT_VISITS: u8 = 8;
/// `limit_visits` value of a donor-limited cell.
const LIMITER_DONE: u8 = u8::MAX;
/// Deficit, relative to a cell's through-volume, treated as floating-point residue.
const LIMITER_ROUNDING: f64 = 64.0 * f64::EPSILON;

/// Well-balanced wet-face check: prevents dry banks with high bed elevation from pushing water
/// downhill into adjacent lower wet cells (guaranteeing exact machine-precision lake-at-rest).
#[inline]
fn wet_interior_face(za: f64, zb: f64, z_min_a: f64, z_min_b: f64, z_min_f: f64) -> bool {
    let a_wet = za > z_min_a && za > z_min_f;
    let b_wet = zb > z_min_b && zb > z_min_f;
    if !a_wet && !b_wet {
        return false;
    }
    if a_wet && !b_wet && za <= zb {
        return false;
    }
    if !a_wet && b_wet && zb <= za {
        return false;
    }
    true
}

/// Inline IEEE-754 full-FP64 cube root for positive finite `x`, avoiding CRT `cbrt()` call
/// overhead in the 1M-face explicit hot loop (2 Halley steps + 1 Newton step -> `< 1e-15` rel err).
#[inline]
fn fast_cbrt(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return x.cbrt();
    }
    let mut y = f64::from_bits(x.to_bits() / 3 + 0x2a9f_7893_e000_0000);
    // Two Halley steps (cubic convergence: ~5 -> ~15 -> ~45 bits).
    let y3 = y * y * y;
    y *= (y3 + 2.0 * x) / (2.0 * y3 + x);
    let y3 = y * y * y;
    y *= (y3 + 2.0 * x) / (2.0 * y3 + x);
    // Final Newton polish to full 53-bit FP64 precision.
    (2.0 * y + x / (y * y)) * (1.0 / 3.0)
}

/// Kahan-compensated FP64 summation for exact global volume conservation audits on large meshes.
#[inline]
fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &v in values {
        let y = v - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Exact closed-form quadratic point-implicit Manning friction multiplier $\gamma \in (0, 1]$
/// solving $u + \frac{g\Delta t n_{\text{eng}}^2}{R^{4/3}} |u| u = u^*$ without division by
/// small $R^{4/3}$ or iteration.
#[inline]
fn unified_manning_gamma(radius: f64, manning_n_eng: f64, u_star_abs: f64, g_dt: f64) -> f64 {
    let r43 = radius * fast_cbrt(radius);
    let drag = g_dt * manning_n_eng * manning_n_eng * u_star_abs;
    let denom = r43 + (r43 * (r43 + 4.0 * drag)).sqrt();
    if denom > 0.0 {
        (2.0 * r43) / denom
    } else {
        0.0
    }
}

/// Symmetric matrix-vector product `out = P * x` where `P` has diagonal `diag_weight` and
/// off-diagonals stored in the strict upper triangle of `matrix`.
#[inline]
fn sym_pressure_product(
    matrix: &CsrMatrix,
    diag_weight: &[f64],
    x: &[f64],
    out: &mut [f64],
) {
    let pattern = &matrix.pattern;
    for r in 0..pattern.n {
        out[r] = diag_weight[r] * x[r];
    }
    for r in 0..pattern.n {
        let xr = x[r];
        let start = pattern.row_ptr[r] + 1;
        let end = pattern.row_ptr[r + 1];
        let mut row_acc = 0.0_f64;
        for slot in start..end {
            let col = pattern.col_idx[slot];
            let val = matrix.values[slot];
            row_acc += val * x[col];
            out[col] += val * xr;
        }
        out[r] += row_acc;
    }
}

/// Compute cell centroids and projected normal face separations directly from [`MeshSoa`].
fn compute_face_distances(mesh: &MeshSoa) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = mesh.physical_cell_count;
    let mut centers = Vec::with_capacity(n);
    for c in 0..n {
        let cx = mesh.cell_center_x[c];
        let cy = mesh.cell_center_y[c];
        let mut double_area = 0.0_f64;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        for &packed in mesh.cell_faces_packed(c) {
            let (f, orient) = unpack_oriented_face(packed);
            let pa = mesh.face_point_a[f] as usize;
            let pb = mesh.face_point_b[f] as usize;
            let ax = mesh.node_x[pa] - cx;
            let ay = mesh.node_y[pa] - cy;
            let bx = mesh.node_x[pb] - cx;
            let by = mesh.node_y[pb] - cy;
            let wedge = (ax * by - bx * ay) * f64::from(orient);
            double_area += wedge;
            sum_x += (ax + bx) * wedge;
            sum_y += (ay + by) * wedge;
        }
        if double_area != 0.0 && double_area.is_finite() {
            let area_factor = 3.0 * double_area;
            centers.push([cx + sum_x / area_factor, cy + sum_y / area_factor]);
        } else {
            centers.push([cx, cy]);
        }
    }

    let f_count = mesh.face_count;
    let mut face_dx = Vec::with_capacity(f_count);
    let mut face_inv_dx = Vec::with_capacity(f_count);
    for f in 0..f_count {
        let pa = mesh.face_point_a[f] as usize;
        let pb = mesh.face_point_b[f] as usize;
        let x0 = mesh.node_x[pa];
        let y0 = mesh.node_y[pa];
        let x1 = mesh.node_x[pb];
        let y1 = mesh.node_y[pb];
        let mid = [0.5 * (x0 + x1), 0.5 * (y0 + y1)];

        let ca = mesh.face_cell_a[f] as usize;
        let cb = mesh.face_cell_b[f] as usize;
        let [ax, ay] = if ca < n { centers[ca] } else { mid };
        let [bx, by] = if cb < n { centers[cb] } else { mid };

        let nx = mesh.face_solver_normal_x[f];
        let ny = mesh.face_solver_normal_y[f];
        let dx = bx - ax;
        let dy = by - ay;
        let ex = x1 - x0;
        let ey = y1 - y0;
        let denom = ex * dy - dx * ey;

        let distance = if denom.abs() > 1e-15 {
            let frac = ((y0 - ay) * dx - (x0 - ax) * dy) / denom;
            let ix = x0 + frac * ex;
            let iy = y0 + frac * ey;
            let left = (ix - ax) * nx + (iy - ay) * ny;
            let right = (bx - ix) * nx + (by - iy) * ny;
            (left + right).abs()
        } else {
            (dx * nx + dy * ny).abs()
        };

        let distance = if distance.is_finite() && distance > 0.0 {
            distance
        } else {
            let fallback = (dx * nx + dy * ny).abs().max(dx.hypot(dy));
            if !fallback.is_finite() || fallback <= 0.0 {
                return Err(format!("face {f}: zero or non-finite separation"));
            }
            fallback
        };

        face_dx.push(distance);
        face_inv_dx.push(1.0 / distance);
    }

    Ok((face_dx, face_inv_dx))
}

fn classify_implicit_cells(
    mesh: &MeshSoa,
    cell_min_dx: &[f64],
    config: &ImexConfig,
) -> Vec<bool> {
    let n = mesh.physical_cell_count;
    match config.partition_mode {
        PartitionMode::AllExplicit => return vec![false; n],
        PartitionMode::AllImplicit => return vec![true; n],
        PartitionMode::AutoGeometric => {}
    }

    let mut is_imp = vec![false; n];
    let cfl_dx_threshold = if config.reference_depth_ft > 0.0 && config.target_dt_seconds > 0.0 {
        let c_ref = (config.gravity * config.reference_depth_ft).sqrt();
        (config.target_dt_seconds * c_ref) / config.cfl_alpha
    } else {
        0.0
    };
    let dx_thresh = config.sliver_dx_ft.max(cfl_dx_threshold);

    for i in 0..n {
        if cell_min_dx[i] < dx_thresh {
            is_imp[i] = true;
        }
    }
    for &pinned in &config.pinned_implicit_cells {
        if pinned < n {
            is_imp[pinned] = true;
        }
    }

    // Dilate seed set by `ring_buffer` face-adjacency rings.
    if config.ring_buffer > 0 && is_imp.iter().any(|&v| v) {
        let mut next = is_imp.clone();
        for _ in 0..config.ring_buffer {
            next.copy_from_slice(&is_imp);
            for f in 0..mesh.face_count {
                let a = mesh.face_cell_a[f] as usize;
                let b = mesh.face_cell_b[f] as usize;
                if a < n && b < n {
                    if is_imp[a] {
                        next[b] = true;
                    }
                    if is_imp[b] {
                        next[a] = true;
                    }
                }
            }
            std::mem::swap(&mut is_imp, &mut next);
        }
    }

    let imp_count = is_imp.iter().filter(|&&v| v).count();
    if imp_count > 0 && n > 0 && (imp_count as f64 / n as f64) > config.max_implicit_fraction {
        is_imp.fill(true);
    }

    is_imp
}

fn build_implicit_system<F>(
    mesh: &MeshSoa,
    imp_cells: Vec<usize>,
    global_to_local: &[u32],
    ii_face_indices: &[usize],
    ei_faces: Vec<EiFace>,
    make_solver: F,
) -> Result<ImplicitSystem, String>
where
    F: FnOnce(usize) -> Result<Box<dyn LinearSolver>, String>,
{
    let n_imp = imp_cells.len();
    let n_phys = mesh.physical_cell_count;

    // Build upper-triangular CSR pattern over local indices `0..n_imp`.
    let mut row_ptr = Vec::with_capacity(n_imp + 1);
    row_ptr.push(0);
    let mut col_idx = Vec::with_capacity(n_imp + ii_face_indices.len());
    let mut face_to_slot = vec![usize::MAX; mesh.face_count];
    let mut cols: Vec<(usize, usize)> = Vec::new();

    for (local_row, &cell) in imp_cells.iter().enumerate() {
        col_idx.push(local_row);
        cols.clear();
        for &packed in mesh.cell_faces_packed(cell) {
            let (f, _) = unpack_oriented_face(packed);
            let a = mesh.face_cell_a[f] as usize;
            let b = mesh.face_cell_b[f] as usize;
            let other = if a == cell { b } else { a };
            if other < n_phys {
                let other_local = global_to_local[other];
                if other_local != NO_LOCAL_CELL && (other_local as usize) > local_row {
                    cols.push((other_local as usize, f));
                }
            }
        }
        cols.sort_unstable();
        for &(other_local, f) in &cols {
            if col_idx.last() != Some(&other_local) {
                col_idx.push(other_local);
            }
            face_to_slot[f] = col_idx.len() - 1;
        }
        row_ptr.push(col_idx.len());
    }

    let pattern = CsrPattern {
        n: n_imp,
        row_ptr,
        col_idx,
    };
    let mut solver = make_solver(n_imp)?;
    solver
        .analyze(&pattern)
        .map_err(|e| format!("IMEX implicit symbolic analysis failed: {e}"))?;

    let mut ii_faces = Vec::with_capacity(ii_face_indices.len());
    for &f in ii_face_indices {
        let a = mesh.face_cell_a[f] as usize;
        let b = mesh.face_cell_b[f] as usize;
        let local_a = global_to_local[a] as usize;
        let local_b = global_to_local[b] as usize;
        let csr_slot = face_to_slot[f];
        if csr_slot == usize::MAX {
            return Err(format!("IMEX face {f} missing from implicit CSR pattern"));
        }
        ii_faces.push(IiFace {
            face: f,
            local_a,
            local_b,
            csr_slot,
        });
    }

    let nnz = pattern.nnz();
    let ei_len = ei_faces.len();
    let ii_len = ii_faces.len();

    Ok(ImplicitSystem {
        imp_cells,
        ii_faces,
        ei_faces,
        matrix: CsrMatrix {
            pattern,
            values: vec![0.0; nnz],
        },
        solver,
        base_target: vec![0.0; n_imp],
        target: vec![0.0; n_imp],
        diag_weight: vec![0.0; n_imp],
        z_imp: vec![0.0; n_imp],
        rhs: vec![0.0; n_imp],
        delta: vec![0.0; n_imp],
        pressure: vec![0.0; n_imp],
        ii_coeffs: vec![IiCoeff::default(); ii_len],
        ei_coeffs: vec![EiCoeff::default(); ei_len],
        bc_stage_coeffs: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::{BoundaryFace, BoundaryKind, BoundaryLine};
    use crate::dw::{DiffusionWave, StepControls};
    use crate::forcing::FaceForcing;
    use crate::htab::{HydraulicTables, Tables};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};

    /// Build a structured-topology 2D subgrid [`FlowArea`] with variable column widths (supporting
    /// embedded 2.5 ft breakline sliver corridors inside a 100 ft floodplain), gentle bed slope,
    /// optional subgrid terrain relief, and multi-knot volume/face HTAB curves.
    fn build_synthetic_corridor_area(
        col_widths: &[f64],
        row_height: f64,
        ny: usize,
        bed_slope_x: f64,
        manning_n: f32,
        knots: usize,
        irregular_relief: bool,
    ) -> (FlowArea, Vec<usize>, Vec<usize>) {
        let nx = col_widths.len();
        let n_phys = nx * ny;
        let mut x_nodes = Vec::with_capacity(nx + 1);
        x_nodes.push(0.0_f64);
        for &w in col_widths {
            x_nodes.push(x_nodes.last().unwrap() + w);
        }
        let y_nodes: Vec<f64> = (0..=ny).map(|j| j as f64 * row_height).collect();
        let total_x = *x_nodes.last().unwrap();

        let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
        for &y in &y_nodes {
            for &x in &x_nodes {
                face_points.push([x, y]);
            }
        }
        let pt_id = |i: usize, j: usize| j * (nx + 1) + i;
        let cell_id = |i: usize, j: usize| j * nx + i;

        // Cell minimum elevations (gentle downstream slope in +x, optional wavy relief).
        let mut cell_z_min = vec![0.0_f32; n_phys];
        let mut cell_area = vec![0.0_f32; n_phys];
        let mut cell_center = vec![[0.0_f64; 2]; n_phys];
        for j in 0..ny {
            for i in 0..nx {
                let c = cell_id(i, j);
                let cx = 0.5 * (x_nodes[i] + x_nodes[i + 1]);
                let cy = 0.5 * (y_nodes[j] + y_nodes[j + 1]);
                cell_center[c] = [cx, cy];
                cell_area[c] = (col_widths[i] * row_height) as f32;
                let base_z = 100.0 + bed_slope_x * (total_x - cx);
                let relief = if irregular_relief {
                    let ridge = if j == ny - 1 { 6.0 } else { 0.0 };
                    0.8 * (cx * 0.013).sin() * (cy * 0.017).cos() + ridge
                } else {
                    0.0
                };
                cell_z_min[c] = (base_z + relief) as f32;
            }
        }

        // Assemble faces: interior vertical, interior horizontal, then outer boundary faces
        // (each outer boundary face gets its own ghost cell).
        let mut faces = Vec::new();
        let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); n_phys];
        let mut upstream_faces = Vec::new();
        let mut downstream_faces = Vec::new();

        // Interior vertical faces: between (i-1, j) and (i, j), normal +x.
        for j in 0..ny {
            for i in 1..nx {
                let ca = cell_id(i - 1, j);
                let cb = cell_id(i, j);
                let f = faces.len();
                let f_min = cell_z_min[ca].max(cell_z_min[cb]);
                faces.push(Face {
                    cells: [ca, cb],
                    points: [pt_id(i, j), pt_id(i, j + 1)],
                    unit_normal: [1.0, 0.0],
                    length: row_height as f32,
                    minimum_elevation: f_min,
                });
                cell_face_lists[ca].push(OrientedFace {
                    face: f,
                    orientation: 1,
                });
                cell_face_lists[cb].push(OrientedFace {
                    face: f,
                    orientation: -1,
                });
            }
        }

        // Interior horizontal faces: between (i, j-1) and (i, j), normal +y.
        for j in 1..ny {
            for (i, &width) in col_widths.iter().enumerate() {
                let ca = cell_id(i, j - 1);
                let cb = cell_id(i, j);
                let f = faces.len();
                let f_min = cell_z_min[ca].max(cell_z_min[cb]);
                faces.push(Face {
                    cells: [ca, cb],
                    points: [pt_id(i + 1, j), pt_id(i, j)],
                    unit_normal: [0.0, 1.0],
                    length: width as f32,
                    minimum_elevation: f_min,
                });
                cell_face_lists[ca].push(OrientedFace {
                    face: f,
                    orientation: 1,
                });
                cell_face_lists[cb].push(OrientedFace {
                    face: f,
                    orientation: -1,
                });
            }
        }

        // Boundary faces with ghost cells.
        let mut ghost_centers = Vec::new();
        let mut ghost_z = Vec::new();
        let mut ghost_face_lists: Vec<Vec<OrientedFace>> = Vec::new();
        let mut add_boundary_face = |phys: usize,
                                     pts: [usize; 2],
                                     normal: [f32; 2],
                                     len: f32,
                                     mid: [f64; 2]|
         -> usize {
            let ghost = n_phys + ghost_centers.len();
            let f = faces.len();
            let f_min = cell_z_min[phys];
            faces.push(Face {
                cells: [phys, ghost],
                points: pts,
                unit_normal: normal,
                length: len,
                minimum_elevation: f_min,
            });
            cell_face_lists[phys].push(OrientedFace {
                face: f,
                orientation: 1,
            });
            ghost_centers.push(mid);
            ghost_z.push(f_min);
            ghost_face_lists.push(vec![OrientedFace {
                face: f,
                orientation: -1,
            }]);
            f
        };

        // Left boundary (x = 0, normal -x).
        for j in 0..ny {
            let c = cell_id(0, j);
            let f = add_boundary_face(
                c,
                [pt_id(0, j + 1), pt_id(0, j)],
                [-1.0, 0.0],
                row_height as f32,
                [0.0, 0.5 * (y_nodes[j] + y_nodes[j + 1])],
            );
            upstream_faces.push(f);
        }
        // Right boundary (x = total_x, normal +x).
        for j in 0..ny {
            let c = cell_id(nx - 1, j);
            let f = add_boundary_face(
                c,
                [pt_id(nx, j), pt_id(nx, j + 1)],
                [1.0, 0.0],
                row_height as f32,
                [total_x, 0.5 * (y_nodes[j] + y_nodes[j + 1])],
            );
            downstream_faces.push(f);
        }
        // Bottom boundary (y = 0, normal -y).
        for i in 0..nx {
            let c = cell_id(i, 0);
            add_boundary_face(
                c,
                [pt_id(i, 0), pt_id(i + 1, 0)],
                [0.0, -1.0],
                col_widths[i] as f32,
                [0.5 * (x_nodes[i] + x_nodes[i + 1]), 0.0],
            );
        }
        // Top boundary (y = ny * row_height, normal +y).
        for i in 0..nx {
            let c = cell_id(i, ny - 1);
            add_boundary_face(
                c,
                [pt_id(i + 1, ny), pt_id(i, ny)],
                [0.0, 1.0],
                col_widths[i] as f32,
                [0.5 * (x_nodes[i] + x_nodes[i + 1]), y_nodes[ny]],
            );
        }

        // Order physical cell faces CCW around cell center so `cell_centroid` has positive area.
        let mut cells = Vec::with_capacity(n_phys + ghost_centers.len());
        let mut flat_cell_faces = Vec::new();
        for c in 0..n_phys {
            let [cx, cy] = cell_center[c];
            cell_face_lists[c].sort_by(|a, b| {
                let mid_angle = |of: &OrientedFace| {
                    let [p0, p1] = faces[of.face].points;
                    let mx = 0.5 * (face_points[p0][0] + face_points[p1][0]) - cx;
                    let my = 0.5 * (face_points[p0][1] + face_points[p1][1]) - cy;
                    my.atan2(mx)
                };
                mid_angle(a).total_cmp(&mid_angle(b))
            });
            let start = flat_cell_faces.len();
            flat_cell_faces.extend_from_slice(&cell_face_lists[c]);
            let end = flat_cell_faces.len();
            cells.push(Cell::new(
                cell_center[c],
                cell_z_min[c],
                cell_area[c],
                start..end,
            ));
        }
        for (g_idx, list) in ghost_face_lists.into_iter().enumerate() {
            let start = flat_cell_faces.len();
            flat_cell_faces.extend_from_slice(&list);
            let end = flat_cell_faces.len();
            cells.push(Cell::new(
                ghost_centers[g_idx],
                ghost_z[g_idx],
                0.0,
                start..end,
            ));
        }

        let mesh = Mesh::new(cells, faces, face_points, n_phys, flat_cell_faces);

        // Multi-knot subgrid cell volume-elevation and face area-perimeter-roughness curves.
        let n_total = mesh.cells.len();
        let mut cv_ranges = Vec::with_capacity(n_total);
        let mut cv_values = Vec::with_capacity(n_phys * knots);
        let max_depth = 20.0_f32;
        for c in 0..n_total {
            let start = cv_values.len();
            if c < n_phys {
                let z0 = mesh.cells[c].minimum_elevation;
                let area = mesh.cells[c].surface_area;
                for k in 0..knots {
                    let frac = k as f32 / (knots - 1) as f32;
                    let depth = frac * max_depth;
                    // Mild subgrid concavity below 1.0 ft depth when irregular_relief is enabled.
                    let vol = if irregular_relief && depth < 1.0 {
                        area * depth * (0.5 + 0.5 * depth)
                    } else {
                        area * depth
                    };
                    cv_values.push([z0 + depth, vol]);
                }
            }
            cv_ranges.push(start..cv_values.len());
        }

        let f_count = mesh.faces.len();
        let mut fa_ranges = Vec::with_capacity(f_count);
        let mut fa_values = Vec::with_capacity(f_count * knots);
        for f in 0..f_count {
            let start = fa_values.len();
            let z0 = mesh.faces[f].minimum_elevation;
            let len = mesh.faces[f].length;
            for k in 0..knots {
                let frac = k as f32 / (knots - 1) as f32;
                let depth = frac * max_depth;
                let flow_area = len * depth;
                let perim = if depth > 0.0 { len } else { 0.0 };
                fa_values.push([z0 + depth, flow_area, perim, manning_n]);
            }
            fa_ranges.push(start..fa_values.len());
        }

        let area = FlowArea {
            name: "SyntheticCorridor".into(),
            mesh,
            tables: HydraulicTables::new(
                Tables::new(cv_ranges, cv_values),
                Tables::new(fa_ranges, fa_values),
            ),
        };
        (area, upstream_faces, downstream_faces)
    }

    #[cfg(feature = "faer")]
    #[test]
    fn still_water_lake_at_rest_over_irregular_subgrid_terrain() {
        // 100 ft floodplain with a 2.5 ft breakline sliver corridor in the middle,
        // irregular terrain relief, and dry high banks along row j = ny - 1.
        let mut widths = vec![100.0; 16];
        widths[7] = 2.5;
        widths[8] = 2.5;
        let (area, _, _) =
            build_synthetic_corridor_area(&widths, 100.0, 8, 0.001, 0.035, 16, true);
        let n = area.mesh.physical_cell_count;

        let lake_z = 103.5_f64;
        let init_stage: Vec<f64> = (0..n)
            .map(|c| lake_z.max(f64::from(area.mesh.cells[c].minimum_elevation)))
            .collect();
        // Verify we have both wet cells and dry bank cells.
        assert!(init_stage.contains(&lake_z));
        assert!(init_stage.iter().any(|&z| z > lake_z));

        let config = ImexConfig {
            sliver_dx_ft: 20.0,
            ring_buffer: 1,
            ..ImexConfig::default()
        };
        let mut solver = SpatialImexSolver::new(&area, &init_stage, config).unwrap();
        let part = solver.partition();
        assert!(part.explicit_cells > 0);
        assert!(part.implicit_cells > 0);
        assert!(part.ee_faces > 0);
        assert!(part.ei_faces > 0);
        assert!(part.ii_faces > 0);
        assert_eq!(part.symbolic_analyses, 1);

        let zeros = vec![0.0; n];
        for step in 0..20 {
            let report = solver.step(4.0, &zeros, &[]).unwrap();
            assert_eq!(
                report.implicit_iterations, 0,
                "step {step}: still water should require 0 implicit solves"
            );
            assert_eq!(report.limited_cells, 0);
            let max_q = solver
                .discharge()
                .iter()
                .map(|q| q.abs())
                .fold(0.0_f64, f64::max);
            assert_eq!(max_q, 0.0, "step {step}: expected exact zero discharge");
            for (c, &expected) in init_stage.iter().enumerate() {
                assert_eq!(
                    solver.stage()[c].to_bits(),
                    expected.to_bits(),
                    "step {step} cell {c}: lake-at-rest stage drifted"
                );
            }
        }
    }

    #[cfg(feature = "faer")]
    #[test]
    fn exact_global_mass_conservation_across_ei_interface_and_wetting_drying() {
        // Sliver corridor cuts vertically across the floodplain; flood wave wets across
        // $\mathcal{F}_{EE} \to \mathcal{F}_{EI} \to \mathcal{F}_{II} \to \mathcal{F}_{EI} \to \mathcal{F}_{EE}$.
        let mut widths = vec![100.0; 20];
        widths[9] = 2.5;
        widths[10] = 2.5;
        let (area, upstream_faces, downstream_faces) =
            build_synthetic_corridor_area(&widths, 100.0, 6, 0.001, 0.04, 20, true);
        let n = area.mesh.physical_cell_count;
        let f_count = area.mesh.faces.len();

        // Start completely dry so wetting fronts cross every partition interface.
        let init_stage: Vec<f64> = (0..n)
            .map(|c| f64::from(area.mesh.cells[c].minimum_elevation))
            .collect();

        let config = ImexConfig {
            sliver_dx_ft: 20.0,
            ring_buffer: 1,
            ..ImexConfig::default()
        };
        let mut solver = SpatialImexSolver::new(&area, &init_stage, config).unwrap();
        let part = solver.partition();
        assert!(part.explicit_cells > 0 && part.implicit_cells > 0);
        assert!(part.ei_faces > 0 && part.ii_faces > 0 && part.ee_faces > 0);
        assert_eq!(part.symbolic_analyses, 1);

        let initial_vol = solver.total_volume();
        let mut cumulative_net_inflow = 0.0_f64;
        let mut sources = vec![0.0_f64; n];
        let mut bcs = vec![ImexBoundaryTerm::Closed; f_count];

        let dt = 2.0;
        for step in 0..120 {
            // Pulse inflow for first 60 steps, then drain/redistribute for 60 steps.
            let q_face = if step < 60 { 250.0 } else { 0.0 };
            for &f in &upstream_faces {
                // Normal points -x (outward), so negative discharge flows into domain.
                bcs[f] = ImexBoundaryTerm::Flux { discharge: -q_face };
            }
            for &f in &downstream_faces {
                bcs[f] = ImexBoundaryTerm::NormalDepth {
                    energy_slope: 0.001,
                };
            }
            // Add light rain-on-grid on some cells in steps 10..40.
            let rain_cfs = if (10..40).contains(&step) { 1.5 } else { 0.0 };
            sources.fill(rain_cfs);

            let report = solver.step(dt, &sources, &bcs).unwrap();
            cumulative_net_inflow += report.net_boundary_inflow_volume;

            for c in 0..n {
                assert!(
                    solver.volume()[c] >= 0.0,
                    "step {step} cell {c}: negative volume {}",
                    solver.volume()[c]
                );
                assert!(
                    solver.stage()[c] >= f64::from(area.mesh.cells[c].minimum_elevation),
                    "step {step} cell {c}: stage below invert"
                );
            }
        }

        // Verify water actually crossed the $\mathcal{F}_{EI}$ corridor to the downstream explicit half.
        let downstream_wet = (0..6)
            .map(|j| j * 20 + 15)
            .any(|c| solver.volume()[c] > 1.0);
        assert!(
            downstream_wet,
            "flood wave should have crossed the implicit sliver corridor into downstream explicit cells"
        );

        let expected_vol = initial_vol + cumulative_net_inflow;
        let actual_vol = solver.total_volume();
        let rel_err = (actual_vol - expected_vol).abs() / expected_vol.abs().max(1.0);
        assert!(
            rel_err < 1e-12,
            "global mass error {rel_err:.3e} exceeds 1e-12 (actual={actual_vol}, expected={expected_vol})"
        );
        // Symbolic analysis count must remain strictly 1 (zero churn).
        assert_eq!(solver.partition().symbolic_analyses, 1);
    }

    #[cfg(feature = "faer")]
    #[test]
    fn accuracy_vs_diffusion_wave_on_mild_slope_sliver_corridor() {
        // Mild-slope 2D floodplain (100 ft cells, S0 = 0.0005, n = 0.04) with a 2.5 ft
        // breakline sliver corridor embedded across the middle of the domain.
        let mut widths = vec![100.0; 22];
        widths[10] = 2.5;
        widths[11] = 2.5;
        let slope = 0.0005_f64;
        let manning_n = 0.04_f32;
        let (area, upstream_faces, downstream_faces) =
            build_synthetic_corridor_area(&widths, 100.0, 5, slope, manning_n, 30, false);
        let n = area.mesh.physical_cell_count;
        let f_count = area.mesh.faces.len();

        // Start with uniform 2.0 ft initial baseflow depth across the sloping floodplain.
        let init_stage: Vec<f64> = (0..n)
            .map(|c| f64::from(area.mesh.cells[c].minimum_elevation) + 2.0)
            .collect();

        // Set up HEC-RAS 7.0.2 DiffusionWave reference solver.
        let dw_bcs = vec![BoundaryLine {
            name: "DS_NormalDepth".into(),
            kind: BoundaryKind::NormalDepth {
                energy_slope: slope,
            },
            faces: downstream_faces
                .iter()
                .map(|&index| BoundaryFace {
                    index,
                    fraction: 1.0 / downstream_faces.len() as f64,
                })
                .collect(),
        }];
        let mut forcing = FaceForcing::new(&area, &dw_bcs).unwrap();
        let mut dw_solver = DiffusionWave::new(&area, crate::dw::faer_solver()).unwrap();
        let dw_controls = StepControls {
            seconds: 2.0,
            theta: 1.0,
            stage_tolerance: 1e-4,
            volume_tolerance: 1e-4,
            max_iterations: 20,
        };

        // Set up SpatialImexSolver on the exact same FlowArea.
        let imex_cfg = ImexConfig {
            sliver_dx_ft: 20.0,
            ring_buffer: 1,
            theta_imp: 1.0,
            ..ImexConfig::default()
        };
        let mut imex = SpatialImexSolver::new(&area, &init_stage, imex_cfg).unwrap();
        assert!(imex.partition().explicit_cells > 0);
        assert!(imex.partition().implicit_cells > 0);

        let mut imex_bcs = vec![ImexBoundaryTerm::Closed; f_count];
        for &f in &downstream_faces {
            imex_bcs[f] = ImexBoundaryTerm::NormalDepth {
                energy_slope: slope,
            };
        }

        // Smooth flood wave injected along the upstream column (via cell source_rates so both
        // DW and IMEX receive the exact same volumetric inflow hydrograph).
        let mut dw_stage = init_stage.clone();
        let mut sources = vec![0.0_f64; n];
        let mut cum_inflow = 0.0_f64;
        let init_vol = imex.total_volume();
        let dt = 2.0;
        let total_steps = 150; // 300 s flood wave

        for step in 0..total_steps {
            let t = step as f64 * dt;
            // Smooth rising-and-falling flood wave (peak +400 cfs per upstream cell).
            let wave = (std::f64::consts::PI * (t / (total_steps as f64 * dt))).sin().powi(2);
            let q_in = 150.0 + 350.0 * wave;
            sources.fill(0.0);
            for j in 0..5 {
                sources[j * widths.len()] = q_in;
            }
            let _ = &upstream_faces;

            let terms = forcing.update(&dw_stage, t + dt, 1.0).unwrap().to_vec();
            let dw_out = dw_solver
                .step(&dw_stage, &terms, &sources, dw_controls)
                .unwrap();
            dw_stage = dw_out.stage;

            let rep = imex.step(dt, &sources, &imex_bcs).unwrap();
            cum_inflow += rep.net_boundary_inflow_volume;
        }

        let max_dwse = imex
            .stage()
            .iter()
            .zip(&dw_stage)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let mass_err = (imex.total_volume() - (init_vol + cum_inflow)).abs()
            / (init_vol + cum_inflow).abs().max(1.0);

        assert!(
            max_dwse <= 0.10,
            "SpatialImexSolver vs DiffusionWave max |dWSE| = {max_dwse:.5} ft exceeds 0.10 ft"
        );
        assert!(
            mass_err < 1e-12,
            "SpatialImexSolver mass error {mass_err:.3e} exceeds 1e-12"
        );
    }

    #[cfg(feature = "faer")]
    #[test]
    fn parallel_matches_serial_bitwise_and_partition_fallbacks() {
        let mut widths = vec![100.0; 18];
        widths[8] = 2.5;
        let (area, _, downstream_faces) =
            build_synthetic_corridor_area(&widths, 100.0, 6, 0.0008, 0.035, 16, false);
        let n = area.mesh.physical_cell_count;
        let f_count = area.mesh.faces.len();
        let init_stage: Vec<f64> = (0..n)
            .map(|c| f64::from(area.mesh.cells[c].minimum_elevation) + 1.5)
            .collect();

        let mut sources = vec![0.0_f64; n];
        for j in 0..6 {
            sources[j * widths.len()] = 200.0;
        }
        let mut bcs = vec![ImexBoundaryTerm::Closed; f_count];
        for &f in &downstream_faces {
            bcs[f] = ImexBoundaryTerm::NormalDepth {
                energy_slope: 0.0008,
            };
        }

        // Serial solver.
        let mut serial = SpatialImexSolver::new(
            &area,
            &init_stage,
            ImexConfig {
                sliver_dx_ft: 20.0,
                parallel_threshold: 1,
                workers: None,
                ..ImexConfig::default()
            },
        )
        .unwrap();

        // Parallel 4-thread solver (forced parallel even on small test mesh).
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap(),
        );
        let mut parallel = SpatialImexSolver::new(
            &area,
            &init_stage,
            ImexConfig {
                sliver_dx_ft: 20.0,
                parallel_threshold: 1,
                workers: Some(pool),
                ..ImexConfig::default()
            },
        )
        .unwrap();

        for _ in 0..25 {
            serial.step(2.0, &sources, &bcs).unwrap();
            parallel.step(2.0, &sources, &bcs).unwrap();
        }
        for c in 0..n {
            assert_eq!(
                serial.stage()[c].to_bits(),
                parallel.stage()[c].to_bits(),
                "cell {c} stage differs between serial and parallel"
            );
        }
        for f in 0..f_count {
            assert_eq!(
                serial.discharge()[f].to_bits(),
                parallel.discharge()[f].to_bits(),
                "face {f} discharge differs between serial and parallel"
            );
        }

        // Verify 100% explicit fallback when $\Omega_I = \emptyset$.
        let all_exp = SpatialImexSolver::new(
            &area,
            &init_stage,
            ImexConfig {
                sliver_dx_ft: 0.0,
                partition_mode: PartitionMode::AutoGeometric,
                ..ImexConfig::default()
            },
        )
        .unwrap();
        assert_eq!(all_exp.partition().implicit_cells, 0);
        assert_eq!(all_exp.partition().symbolic_analyses, 0);

        // Verify 100% implicit fallback when implicit fraction exceeds `max_implicit_fraction`.
        let all_imp = SpatialImexSolver::new(
            &area,
            &init_stage,
            ImexConfig {
                sliver_dx_ft: 20.0,
                ring_buffer: 1,
                max_implicit_fraction: 0.05,
                ..ImexConfig::default()
            },
        )
        .unwrap();
        assert_eq!(all_imp.partition().explicit_cells, 0);
        assert_eq!(all_imp.partition().implicit_cells, n);
        assert_eq!(all_imp.partition().symbolic_analyses, 1);
    }

    /// Interior face joining `from` to `to`, and the sign of a discharge moving that way.
    fn face_towards(solver: &SpatialImexSolver, from: usize, to: usize) -> (usize, f64) {
        let mesh = &solver.soa.mesh;
        (0..mesh.face_count)
            .find_map(|f| {
                let a = mesh.face_cell_a[f] as usize;
                let b = mesh.face_cell_b[f] as usize;
                if (a, b) == (from, to) {
                    Some((f, 1.0))
                } else if (a, b) == (to, from) {
                    Some((f, -1.0))
                } else {
                    None
                }
            })
            .expect("cells share a face")
    }

    fn assert_non_negative_and_conserved(
        solver: &SpatialImexSolver,
        initial_volume: f64,
        net_inflow_volume: f64,
        throughput: f64,
    ) {
        for (c, &v) in solver.volume().iter().enumerate() {
            assert!(v >= 0.0, "cell {c} left with negative volume {v}");
        }
        let error = (solver.total_volume() - (initial_volume + net_inflow_volume)).abs();
        assert!(
            error <= 1e-12 * throughput.max(1.0),
            "mass error {error:.3e} ft^3 over a throughput of {throughput:.3e} ft^3"
        );
    }

    fn all_explicit() -> ImexConfig {
        ImexConfig {
            partition_mode: PartitionMode::AllExplicit,
            ..ImexConfig::default()
        }
    }

    /// Thin flat pool on a 2 x 2 block carrying a strong circulation, with one cell also leaking
    /// through an outer face. The deficit shrinks only by a factor per lap, so a limiter that stops
    /// after a fixed number of passes leaves a negative volume.
    #[test]
    fn limiter_leaves_no_negative_volume_in_a_leaking_circulation() {
        let (area, upstream_faces, _) =
            build_synthetic_corridor_area(&[100.0, 100.0], 100.0, 2, 0.0, 1e-6, 16, false);
        let mut solver = SpatialImexSolver::new(&area, &[100.1; 4], all_explicit()).unwrap();
        for (from, to) in [(0, 1), (1, 3), (3, 2), (2, 0)] {
            let (f, sign) = face_towards(&solver, from, to);
            solver.face_u[f] = sign * 100.0;
        }
        let mut bcs = vec![ImexBoundaryTerm::Closed; area.mesh.faces.len()];
        bcs[upstream_faces[0]] = ImexBoundaryTerm::Flux { discharge: 50.0 };

        let initial = solver.total_volume();
        let dt = 100.0;
        let report = solver.step(dt, &[0.0; 4], &bcs).unwrap();

        assert!(report.limited_cells > 0);
        assert_non_negative_and_conserved(
            &solver,
            initial,
            report.net_boundary_inflow_volume,
            4.0 * dt * 1000.0,
        );
    }

    /// A sink that asks for more water than the cell holds may only take what is there, and the
    /// step report must book the realised volume rather than the requested one.
    #[test]
    fn limiter_caps_a_sink_at_the_available_volume() {
        let (area, _, _) =
            build_synthetic_corridor_area(&[100.0, 100.0], 100.0, 1, 0.0, 0.04, 16, false);
        let mut solver = SpatialImexSolver::new(&area, &[100.1; 2], all_explicit()).unwrap();
        let initial = solver.total_volume();
        let report = solver.step(10.0, &[-1000.0, 0.0], &[]).unwrap();
        assert_non_negative_and_conserved(
            &solver,
            initial,
            report.net_boundary_inflow_volume,
            initial,
        );
    }

    /// A nearly dry cell passing a large flow straight through is not short of water, so the
    /// limiter must leave it alone even though one step's outflow is far above its storage.
    #[test]
    fn limiter_does_not_throttle_balanced_through_flow() {
        let (area, upstream_faces, downstream_faces) =
            build_synthetic_corridor_area(&[100.0, 100.0, 100.0], 100.0, 1, 0.0, 1e-6, 16, false);
        let mut solver = SpatialImexSolver::new(&area, &[100.1; 3], all_explicit()).unwrap();
        for (from, to) in [(0, 1), (1, 2)] {
            let (f, sign) = face_towards(&solver, from, to);
            solver.face_u[f] = sign * 100.0;
        }
        let (f01, _) = face_towards(&solver, 0, 1);
        let mut bcs = vec![ImexBoundaryTerm::Closed; area.mesh.faces.len()];
        // Feed and drain at the discharge the interior faces will carry.
        let q = {
            let mut probe = SpatialImexSolver::new(&area, &[100.1; 3], all_explicit()).unwrap();
            probe.face_u[f01] = 100.0;
            probe.step(1e-3, &[0.0; 3], &[]).unwrap();
            probe.face_q[f01].abs()
        };
        bcs[upstream_faces[0]] = ImexBoundaryTerm::Flux { discharge: -q };
        bcs[downstream_faces[0]] = ImexBoundaryTerm::Flux { discharge: q };

        let report = solver.step(10.0, &[0.0; 3], &bcs).unwrap();

        // 10 s of through-flow is about ten times the storage of a cell.
        assert!(10.0 * q > 5.0 * 1000.0);
        assert_eq!(report.limited_cells, 0);
        let (f12, _) = face_towards(&solver, 1, 2);
        assert!(solver.face_q[f12].abs() > 0.99 * q);
        assert!(solver.face_q[f01].abs() > 0.99 * q);
        assert!(solver.volume().iter().all(|&v| v >= 0.0));
        assert!(report.net_boundary_inflow_volume.abs() < 1e-9);
    }

    /// Random velocity fields, rain and sinks on thin water, far beyond any stable step: every
    /// cell must stay non-negative and the volume ledger must close.
    #[test]
    fn limiter_is_non_negative_and_conservative_for_arbitrary_fluxes() {
        let (area, upstream_faces, downstream_faces) =
            build_synthetic_corridor_area(&[100.0; 7], 100.0, 6, 0.002, 0.01, 16, true);
        let n = area.mesh.physical_cell_count;
        let f_count = area.mesh.faces.len();
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut unit = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let mut limited_steps = 0;
        for _ in 0..200 {
            let init_stage: Vec<f64> = (0..n)
                .map(|c| f64::from(area.mesh.cells[c].minimum_elevation) + 0.5 * unit())
                .collect();
            let mut solver = SpatialImexSolver::new(&area, &init_stage, all_explicit()).unwrap();
            for u in &mut solver.face_u {
                *u = 40.0 * (unit() - 0.5);
            }
            let sources: Vec<f64> = (0..n).map(|_| 40.0 * (unit() - 0.5)).collect();
            let mut bcs = vec![ImexBoundaryTerm::Closed; f_count];
            for &f in upstream_faces.iter().chain(&downstream_faces) {
                bcs[f] = ImexBoundaryTerm::Flux {
                    discharge: 200.0 * (unit() - 0.5),
                };
            }
            let initial = solver.total_volume();
            let dt = 5.0 + 200.0 * unit();
            let report = solver.step(dt, &sources, &bcs).unwrap();
            limited_steps += usize::from(report.limited_cells > 0);
            assert_non_negative_and_conserved(
                &solver,
                initial,
                report.net_boundary_inflow_volume,
                dt * f_count as f64 * 200.0,
            );
        }
        assert!(
            limited_steps > 100,
            "limiter exercised only {limited_steps} times"
        );
    }

    #[test]
    fn fast_cbrt_matches_libm_to_fp64_machine_precision() {
        for exp in -12..=12 {
            let base = 10.0_f64.powi(exp);
            for &mant in &[
                1.0,
                1.5,
                std::f64::consts::E,
                std::f64::consts::PI,
                7.77,
                9.999,
            ] {
                let x = base * mant;
                let exact = x.cbrt();
                let fast = fast_cbrt(x);
                let rel = (fast - exact).abs() / exact;
                assert!(
                    rel < 1e-14,
                    "fast_cbrt({x:e}) = {fast:e} vs exact {exact:e} (rel={rel:e})"
                );
            }
        }
        assert_eq!(fast_cbrt(0.0), 0.0);
    }
}
