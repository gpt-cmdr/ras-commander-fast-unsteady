//! Fixed-pattern diffusion-wave correction solve with frozen face properties.
//!
//! The caller supplies stages and the face conductances and source rates for a time step.
//! The cell solve follows the documented volume balance and piecewise storage law.

use crate::cell_beds::CellBeds;
use crate::dw_active::{ActiveCache, ActiveDomain};
use crate::dw_partial::{
    CurrentGrid, LocalTransfers, PartialStep, PartialWorkspace,
    imposed_ghosts_do_not_seed_from_env, replaced_fluxes,
};
use crate::forcing::VolumeLimit;
use crate::geometry::FlowArea;
use crate::htab::cell_storage_hinted;
use crate::par::{Cost, pool_for};
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use fast_unsteady_results::twod::AreaIteration;
use rayon::ThreadPool;
use std::sync::Arc;

mod aspin;
mod diag;
mod fused;
mod parallel;

pub(crate) const RESIDUAL_AREA_FRACTION: f64 = 0.1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TransferMode {
    ReplaceFace,
    /// Beside the flux of its face, between two cells: a positive face flow leaves the first.
    AddBetweenCells {
        cells: [usize; 2],
    },
}

/// One same-mesh structure transfer as evaluated at one stage.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Transfer {
    pub face: usize,
    /// The upstream cell at the evaluation stage.
    pub cell: usize,
    /// 1 when the flow out of the upstream cell goes from the face's first cell to its second,
    /// else -1.
    pub sign: f64,
    /// 1 when the face's first cell is the headwater cell, else -1.
    pub toward: f64,
    /// The structure the opening belongs to: flows are relaxed per structure.
    pub group: usize,
    /// Discharge out of the upstream cell. Negative when relaxation still carries the flow of
    /// an earlier evaluation the other way.
    pub discharge: f64,
    /// d discharge / d stage of the upstream cell; 0 or more.
    pub slope: f64,
    pub mode: TransferMode,
    /// The flow from head water to tail water as the law gave it, before relaxation.
    pub evaluated: f32,
    /// The open area of a gate opening, relaxed with its flow; 0 for any other outlet.
    pub open_area: f32,
    /// The submergence of a gate opening, relaxed with its flow; 0 for any other outlet.
    pub submergence: f32,
}

impl Transfer {
    /// The two cells the flow joins, in the direction of [`Self::sign`].
    pub(crate) fn cells(&self, mesh: &crate::mesh::Mesh) -> [usize; 2] {
        match self.mode {
            TransferMode::AddBetweenCells { cells } => cells,
            TransferMode::ReplaceFace => mesh.faces[self.face].cells,
        }
    }

    /// The flow from head water to tail water, negative when it runs the other way.
    pub(crate) fn headwater_flow(&self) -> f32 {
        (self.toward * self.sign * self.discharge) as f32
    }

    pub(crate) fn set_headwater_flow(&mut self, flow: f32) {
        self.discharge = self.toward * self.sign * f64::from(flow);
    }
}

/// The interior-face transfers of an area (same-mesh gates).
pub(crate) trait InteriorFlux {
    /// Every transfer at `stage`, in opening order.
    fn evaluate(&self, stage: &[f64]) -> Result<Vec<Transfer>, String>;

    /// Blend the evaluation that enters outer iteration `k` (0-based) with the transfers applied
    /// before it. True when the flows are still moving too far for that iteration to end the
    /// step.
    fn relax(
        &self,
        _fresh: &mut [Transfer],
        _applied: &[Transfer],
        _k: usize,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// The transfers the step applies from here on; the last call is the step's final one.
    fn applied(&self, _transfers: &[Transfer]) {}
}

/// Set each transfer face to the held evaluation taken to `stage`: the discharge at the
/// evaluation stage `entry` plus the upstream cell's tangent. Both cells of a face see it, so
/// no water is made or lost. Openings on one face add up in opening order.
#[allow(clippy::too_many_arguments)]
fn apply_transfers(
    mesh: &crate::mesh::Mesh,
    dt: f64,
    held: &[Transfer],
    entry: &[f64],
    stage: &[f64],
    terms: &mut std::borrow::Cow<'_, [FaceTerm]>,
    target: &mut [f64],
    added: &mut [f64],
) -> Result<(), String> {
    let mut faces: Vec<(usize, f64)> = Vec::with_capacity(held.len());
    for (index, t) in held.iter().enumerate() {
        let upstream_flow = t.discharge + t.slope * (stage[t.cell] - entry[t.cell]);
        if let TransferMode::AddBetweenCells { cells: [a, b] } = t.mode {
            let face_flow = t.sign * upstream_flow;
            let delta = dt * (face_flow - added[index]);
            target[a] -= delta;
            target[b] += delta;
            added[index] = face_flow;
            continue;
        }
        let discharge = t.sign * upstream_flow;
        match faces.iter_mut().find(|(face, _)| *face == t.face) {
            Some((_, total)) => *total += discharge,
            None => faces.push((t.face, discharge)),
        }
    }
    for (face, discharge) in faces {
        let FaceTerm::Flux { discharge: old } = terms[face] else {
            return Err(format!("face {face}: interior transfer without flux"));
        };
        let [a, b] = mesh.faces[face].cells;
        let change = dt * (discharge - old);
        target[a] -= change;
        target[b] += change;
        terms.to_mut()[face] = FaceTerm::Flux { discharge };
    }
    Ok(())
}

/// Face term in the outward direction of native connectivity column zero.
#[derive(Debug, Clone, Copy, Default)]
pub enum FaceTerm {
    #[default]
    Closed,
    /// Water exchanges between the two physical cells.
    Interior { conductance: f64 },
    /// A prescribed stage in the external ghost cell.
    Stage { conductance: f64, elevation: f64 },
    /// Signed flow in the stored face-normal direction.
    Flux { discharge: f64 },
}

#[derive(Clone, Copy)]
pub(crate) struct FacePressure {
    pub factor: f64,
    pub inverse_distance: f64,
}

impl FacePressure {
    pub(crate) fn cut_discharge(self, stage_a: f64, stage_b: f64) -> f64 {
        self.factor * (stage_a * self.inverse_distance - stage_b * self.inverse_distance)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PreparedFaces<'a> {
    pub weights: &'a [f64],
    pub outer_stage_weights: &'a [f64],
    pub pressure: &'a [FacePressure],
}

#[derive(Clone, Copy)]
pub(crate) struct StageFace {
    pub index: usize,
    pub cell: usize,
    pub elevation: f64,
}

/// Switch for a rule, on by default: each stage is floored at the cell minimum before the
/// reported face discharges are formed, not only after. `0` restores the earlier rule.
///
/// Graded against HEC-RAS 7.0.2 on a same-mesh rain plan. Between two dry cells whose face
/// section is wet at the bed-limited face stage, native reports the face conductance times the
/// difference of the two cell minimums (7,206 cfs on a 26-face connection face whose cells
/// stayed dry for six hours; 7,190 with the rule, -0.024 without it). Over the whole mesh the
/// largest face-velocity difference at one hour falls from 47.9 to 1.06 ft/s. The water surface
/// is unchanged on a fixed step, and a Courant-stepped rain plan keeps its result bit for bit.
pub const DISCHARGE_AFTER_FLOOR_ENV: &str = "FAST_UNSTEADY_DW_DISCHARGE_AFTER_FLOOR";

/// Whether [`DISCHARGE_AFTER_FLOOR_ENV`] leaves the rule on (the default).
pub fn discharge_after_floor_from_env() -> Result<bool, String> {
    crate::env_switch_default_on(DISCHARGE_AFTER_FLOOR_ENV)
}

/// Switch for a rule, on by default: a step that starts with every cell at its minimum
/// elevation, with no cell source and no face term that brings water into a cell, keeps its
/// stages and solves nothing. It reports the record of a step without a solve (no iteration,
/// no residual or correction cell, status 0, the full domain active) and a zero discharge on
/// every face but the prescribed fluxes. `0` restores the solve.
///
/// Graded against HEC-RAS 7.0.2 on a same-mesh rain plan whose rain starts after 30 minutes on
/// a dry mesh: native reports that record and a zero velocity on every face for each step
/// before the rain, and its cells stay dry. The solve instead moves water between dry cells
/// over connection faces whose crest lies below both cells, so one tail-water cell held
/// 0.149 ft before any rain fell (0.064 ft still at one hour), and the connection beside it
/// started from that water.
pub const DRY_STEP_SKIP_ENV: &str = "FAST_UNSTEADY_DW_SKIP_DRY_STEP";

/// Whether [`DRY_STEP_SKIP_ENV`] leaves the rule on (the default).
pub fn dry_step_skip_from_env() -> Result<bool, String> {
    crate::env_switch_default_on(DRY_STEP_SKIP_ENV)
}

/// Environment variable controlling the unmasked outer-iteration skip (`DD.6`).
/// - Unset, empty, `"0"`, or `"off"`: disabled (exact baseline outer-iteration control).
/// - `"1"`, `"on"`, or `"vol"`: skip redundant outer iteration 2 when outer iteration 1
///   already satisfies the unmasked `max_i |rhs[i]| / residual_area[i] < volume_tolerance`
///   gate across all physical cells (including dry and draining cells).
/// - Positive finite float (e.g. `"1e-6"`): skip using that unmasked residual-depth threshold.
pub const OUTER2_SKIP_ENV: &str = "FAST_UNSTEADY_DW_OUTER2_SKIP";

/// Mode for skipping a redundant second outer iteration once outer iteration 1 satisfies
/// the unmasked volume-balance convergence gate across all physical cells.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum Outer2Skip {
    #[default]
    Off,
    /// Use `controls.volume_tolerance` as the unmasked residual-depth threshold.
    VolumeTolerance,
    /// Use an explicit positive unmasked residual-depth threshold (ft).
    Threshold(f64),
}

/// Parse [`OUTER2_SKIP_ENV`] from the environment.
pub fn outer2_skip_from_env() -> Result<Outer2Skip, String> {
    match std::env::var(OUTER2_SKIP_ENV) {
        Err(std::env::VarError::NotPresent) => Ok(Outer2Skip::Off),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("{OUTER2_SKIP_ENV} is not valid UTF-8"))
        }
        Ok(raw) => {
            let v = raw.trim();
            if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off") {
                Ok(Outer2Skip::Off)
            } else if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("vol") {
                Ok(Outer2Skip::VolumeTolerance)
            } else if let Ok(tol) = v.parse::<f64>()
                && tol.is_finite()
                && tol > 0.0
            {
                Ok(Outer2Skip::Threshold(tol))
            } else {
                Err(format!(
                    "{OUTER2_SKIP_ENV} must be 0, 1, off, on, vol, or a positive float, not {raw:?}"
                ))
            }
        }
    }
}

/// Switch for the opt-in Fenchel–Rockafellar dual gate (`0` or `1`, off by default).
///
/// A diffusion-wave step with frozen face conductances minimizes a convex energy whose
/// Hessian, the step matrix `J`, is a symmetric M-matrix: its off-diagonal entries are the
/// negative face weights, and each row exceeds the sum of its off-diagonal magnitudes by at
/// least the cell's storage area `A_i` (stage-boundary weights only add to the excess). The
/// dual of the Newton step `J d = r` gives the certificate `|d|_inf <= max_i |r_i| / A_i` (the
/// vector `max_i(|r_i| / A_i) 1` is dual-feasible: `J` times it dominates `|r|` and `J^-1 >= 0`),
/// and the quadratic model's duality gap `r^T J^-1 r / 2` is at most half that bound times
/// `|r|_1`. Once an outer iteration has taken at least one solve and closed its residual
/// within the volume tolerance, if the dual certificate for the next outer iteration is below
/// `kappa` times the stage tolerance, the next correction cannot move any stage by the stage
/// tolerance, so the gate ends the step without a further outer iteration (**G2**). Because
/// the certificate bounds stage movement rather than residual volume, skipping an outer polish
/// pass can retain up to `volume_tolerance` times cell area of unpolished residual; steps
/// running under [`STRICT_VOLUME_ENV`] therefore keep the gate closed.
///
/// The gate never skips the unconditional first solve of a step with a nonzero residual:
/// skipping that solve leaves the step's net forcing unintegrated and causes secular mass loss
/// on gentle inflows. Steps with zero residual already exit without a solve; steps with
/// interior structure transfers, volume-limited withdrawals, moving gates, strict volume
/// checking, or a pending nonlinear collapse never take the gate.
pub const FENCHEL_GATE_ENV: &str = "FAST_UNSTEADY_2D_FENCHEL_GATE";

/// Scale `kappa` of the gate's stage-tolerance threshold (`0 < kappa <= 1`, default 1).
pub const FENCHEL_KAPPA_ENV: &str = "FAST_UNSTEADY_2D_FENCHEL_KAPPA";

/// The gate's `kappa` when [`FENCHEL_GATE_ENV`] is on, else `None`.
pub fn fenchel_gate_from_env() -> Result<Option<f64>, String> {
    if !crate::env_switch(FENCHEL_GATE_ENV)? {
        return Ok(None);
    }
    match std::env::var(FENCHEL_KAPPA_ENV) {
        Err(std::env::VarError::NotPresent) => Ok(Some(1.0)),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("{FENCHEL_KAPPA_ENV} is not valid UTF-8"))
        }
        Ok(raw) => match raw.trim().parse::<f64>() {
            Ok(kappa) if kappa > 0.0 && kappa <= 1.0 => Ok(Some(kappa)),
            _ => Err(format!(
                "{FENCHEL_KAPPA_ENV} must be a number in (0, 1], not {raw:?}"
            )),
        },
    }
}

/// The dual certificate `max_i |r_i + shift_i| / A_i` over the physical cells, with `A_i` the
/// storage area. A cell with no storage area and a nonzero residual (or a residual that is not
/// a number) gives infinity. `shifts` lists `(cell, shift)` pairs added to `rhs`; a cell's
/// unshifted value is also counted, which can only raise the bound.
fn fenchel_certificate(
    pool: Option<&ThreadPool>,
    rhs: &[f64],
    storage: &[(f64, f64)],
    shifts: &[(usize, f64)],
) -> f64 {
    let ratio = |r: f64, area: f64| {
        if r == 0.0 {
            0.0
        } else if area > 0.0 && r.is_finite() {
            r.abs() / area
        } else {
            f64::INFINITY
        }
    };
    let base = crate::par::ordered_scan(
        pool,
        Cost::DiffusionStep,
        rhs.len(),
        |range| {
            range
                .map(|i| ratio(rhs[i], storage[i].1))
                .fold(0.0, f64::max)
        },
        f64::max,
    );
    shifts.iter().fold(base, |bound, &(cell, shift)| {
        bound.max(ratio(rhs[cell] + shift, storage[cell].1))
    })
}

/// Counters of the opt-in Fenchel gate, printed once on stderr when the engine is dropped.
#[derive(Default)]
struct FenchelCounts {
    steps: u64,
    checks: u64,
    g2: u64,
    solves: u64,
}

impl Drop for FenchelCounts {
    fn drop(&mut self) {
        if self.checks > 0 || self.steps > 0 {
            eprintln!(
                "[fenchel-gate] steps={} checks={} g2_skipped_outer={} solves={}",
                self.steps, self.checks, self.g2, self.solves
            );
        }
    }
}

/// Opt-in per-engine outer-loop diagnostics (`FAST_UNSTEADY_DW_DIAG=1`).
#[derive(Default)]
struct DwDiag {
    enabled: bool,
    steps: u64,
    outer1_converged_stage: u64,
    outer2_skipped: u64,
    outer2_entered: u64,
    outer2_partial_applied: u64,
    outer2_full_fallback: u64,
    outer1_res_zero: u64,
    outer1_res_lt_1e12: u64,
    outer1_res_lt_1e6: u64,
    outer1_res_lt_1e3: u64,
    outer1_res_lt_vol: u64,
    outer1_res_ge_vol_masked_ok: u64,
    total_solves: u64,
}

impl DwDiag {
    fn from_env() -> Self {
        let enabled = fast_unsteady_linalg::settings::switch("FAST_UNSTEADY_DW_DIAG", false);
        Self {
            enabled,
            ..Self::default()
        }
    }
}

impl Drop for DwDiag {
    fn drop(&mut self) {
        if self.enabled && self.steps > 0 {
            eprintln!(
                "[dw-diag] steps={} solves={} o1_stage_ok={} o2_skipped={} o2_entered={} o2_partial={} o2_full={} | o1_unmasked_hist: eq0={} <1e-12={} <1e-6={} <1e-3={} <vol={} >=vol(draining/masked)={}",
                self.steps,
                self.total_solves,
                self.outer1_converged_stage,
                self.outer2_skipped,
                self.outer2_entered,
                self.outer2_partial_applied,
                self.outer2_full_fallback,
                self.outer1_res_zero,
                self.outer1_res_lt_1e12,
                self.outer1_res_lt_1e6,
                self.outer1_res_lt_1e3,
                self.outer1_res_lt_vol,
                self.outer1_res_ge_vol_masked_ok,
            );
        }
    }
}

/// How the host engine and the device engine report an outer iteration that runs out of solves
/// before its volumes balance.
pub(crate) const UNBALANCED: &str = "volume balance did not converge";

/// Whether a step failed only because it ran out of solves.
pub(crate) fn ran_out_of_solves(error: &str) -> bool {
    error.contains(UNBALANCED)
}

#[derive(Debug, Clone, Copy)]
pub struct StepControls {
    pub seconds: f64,
    pub theta: f64,
    pub stage_tolerance: f64,
    pub volume_tolerance: f64,
    pub max_iterations: usize,
    /// Limit the step to `max_iterations + 1` linear solves in total, and accept the state
    /// reached at that limit (opt-in `native_iteration_cap`; off by default).
    ///
    /// Assumption, ungraded: no HEC-RAS 7.0.2 result has been compared with the rule.
    pub native_iteration_cap: bool,
    /// Seed every later local re-solve grid with the internal-structure cells too, as well as
    /// the cells whose correction exceeds the stage tolerance (opt-in
    /// `dw.native_partial_structure_seeds`; off by default). Static-confirmed, ungraded.
    pub native_partial_structure_seeds: bool,
}

/// The diffusion-wave rules a caller can opt in to, each off by default. Each is an assumption
/// that no HEC-RAS 7.0.2 result has been compared with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwOptIns {
    /// `native_iteration_cap` (see [`StepControls::native_iteration_cap`]).
    pub iteration_cap: bool,
    /// `dw.native_partial_structure_seeds`
    /// (see [`StepControls::native_partial_structure_seeds`]).
    pub partial_structure_seeds: bool,
}

#[derive(Debug)]
pub struct Step {
    pub stage: Vec<f64>,
    pub discharge: Vec<f64>,
    pub iterations: usize,
    pub maximum_volume_residual: f64,
}

pub struct DiffusionWave<'a> {
    area: &'a FlowArea,
    /// The cell beds as a breach inside the mesh has left them.
    beds: Arc<CellBeds>,
    solver: Box<dyn LinearSolver>,
    matrix: CsrMatrix,
    face_slots: Vec<Option<usize>>,
    diagnostics: AreaIteration,
    outer_reference: Vec<f64>,
    active_boundaries: Vec<usize>,
    active_structures: Vec<usize>,
    /// Withdrawals of the next step that its solve limits by the volume of their cell.
    volume_limits: Vec<VolumeLimit>,
    active_cache: ActiveCache,
    /// Per-step work buffers, reused across steps (refilled to their initial contents).
    scratch: DwScratch,
    storage: StorageCache,
    /// [`Self::set_conserve_drying`].
    conserve_drying: bool,
    /// Stage of native's last cell-volume evaluation per physical cell, when tracked
    /// (calibration-region storage). `None` when not tracked.
    volume_stage: Option<Vec<f64>>,
    last_solve_seconds: Option<f64>,
    /// Rule switch, on by default (`FAST_UNSTEADY_IMPOSED_GHOSTS_DO_NOT_SEED`): a ghost with
    /// an imposed stage does not seed the local re-solve grid.
    imposed_ghosts_do_not_seed: bool,
    /// Rule switch, on by default ([`DISCHARGE_AFTER_FLOOR_ENV`]): the face discharges see the
    /// stages floored at the cell minimum.
    discharge_after_floor: bool,
    /// Rule switch, on by default ([`DRY_STEP_SKIP_ENV`]): a dry, unfed step solves nothing.
    dry_step_skip: bool,
    /// [`crate::assumed_rules::RAIN_LAST_ENV`], off by default: a cell's source joins its
    /// balance after every boundary term.
    rain_last: bool,
    /// Unmasked outer-2 skip policy ([`OUTER2_SKIP_ENV`]).
    outer2_skip: Outer2Skip,
    /// Dry cells count in the volume test ([`Self::set_strict_volume`]).
    strict_volume: bool,
    /// Optional outer-loop diagnostic counters (`FAST_UNSTEADY_DW_DIAG=1`).
    diag: DwDiag,
    /// The opt-in Fenchel dual gate's `kappa` ([`FENCHEL_GATE_ENV`]); `None` when off.
    fenchel: Option<f64>,
    fenchel_counts: FenchelCounts,
    /// Pool for the face, cell and row loops of large meshes; `None` runs them serially.
    /// The linear solves keep their own thread settings.
    workers: Option<Arc<ThreadPool>>,
    /// Incidence lists of the parallel loops, built with `workers`.
    adjacency: Option<Arc<parallel::Adjacency>>,
    /// The matrix pattern's off-diagonal entries in column order (the fused row pass).
    columns: fused::Columns,
    /// Cell minimum elevations and surface areas as contiguous doubles.
    cells: fused::CellArrays,
    /// Opt-in forensic Newton diagnostics (`FAST_UNSTEADY_DW_NEWTON_DIAG=1`).
    newton_diag: Option<diag::NewtonDiag>,
    /// Reusable local partial-grid workspace.
    partial_work: PartialWorkspace,
    /// Whether the last step ended on a local grid.
    ended_on_grid: bool,
    /// Reusable local nonlinear pre-collapse workspace (`Front-ASPIN-Lite`).
    aspin_work: aspin::AspinWorkspace,
}

#[derive(Default)]
struct DwScratch {
    target: Vec<f64>,
    base_target: Vec<f64>,
    conductance_sum: Vec<f64>,
    face_weights: Vec<f64>,
    stage_faces: Vec<StageFace>,
    pressure_diag: Vec<f64>,
    target_with_stage: Vec<f64>,
    rhs: Vec<f64>,
    delta: Vec<f64>,
    pressure: Vec<f64>,
    residual_area: Vec<f64>,
    outer_stage: Vec<f64>,
    /// Volume each face moves over the explicit part of the step (parallel assembly only).
    face_volume: Vec<f64>,
    face_parts: Vec<parallel::FacePart>,
    scans: Vec<ResidualScan>,
}

/// A cell's balance with the source that has not joined it yet: the source volume of the
/// step under [`crate::assumed_rules::RAIN_LAST_ENV`], and nothing otherwise.
#[inline]
pub(crate) fn add_late_source(
    balance: f64,
    late_sources: Option<&[f64]>,
    cell: usize,
    seconds: f64,
) -> f64 {
    match late_sources {
        Some(rates) => balance + seconds * rates[cell],
        None => balance,
    }
}

/// Empty `buffer` and refill it with `len` zeros (the contents of a fresh `vec![0.0; len]`).
fn zeroed(buffer: &mut Vec<f64>, len: usize) -> &mut Vec<f64> {
    buffer.clear();
    buffer.resize(len, 0.0);
    buffer
}

/// `buffer` at length `len`, for a caller that writes every entry before reading it: the
/// entries it already holds are kept rather than zeroed.
fn sized(buffer: &mut Vec<f64>, len: usize) -> &mut Vec<f64> {
    buffer.resize(len, 0.0);
    buffer
}

/// Each physical cell's `cell_storage` at the last stage it was evaluated at, kept across
/// iterations and steps (`tuning::storage_cache`). `cell_storage` is a pure function of the
/// cell's fixed curve and surface area, its bed and the stage, so a cell whose stage bits are
/// unchanged gets exactly the pair the call would return ([`DiffusionWave::set_beds`] drops the
/// entries of lowered cells). Most cells keep their stage between iterations.
struct StorageCache {
    enabled: bool,
    /// Stage bits of each entry. The NaN sentinel never equals a stage the step accepts.
    bits: Vec<u64>,
    values: Vec<(f64, f64)>,
    /// The table bracket of each cell's last evaluation, tried first by the next one.
    brackets: Vec<u32>,
    /// `cell_storage` evaluations (phase-profile builds only).
    evaluations: u64,
}

impl StorageCache {
    const EMPTY: u64 = u64::MAX;

    fn new(cells: usize) -> Self {
        Self {
            enabled: crate::tuning::switches().storage_cache,
            bits: vec![Self::EMPTY; cells],
            values: vec![(0.0, 0.0); cells],
            brackets: vec![0; cells],
            evaluations: 0,
        }
    }

    /// Make the entry of `cell` current for `stage` and return it.
    #[inline]
    fn refresh(&mut self, area: &FlowArea, beds: &CellBeds, cell: usize, stage: f64) -> (f64, f64) {
        Self::refresh_entry(
            self.enabled,
            area,
            beds,
            cell,
            stage,
            &mut self.bits[cell],
            &mut self.values[cell],
            &mut self.brackets[cell],
            &mut self.evaluations,
        )
    }

    /// [`Self::refresh`] on the parts of one entry, which a thread may own apart from the
    /// other cells' entries.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn refresh_entry(
        enabled: bool,
        area: &FlowArea,
        beds: &CellBeds,
        cell: usize,
        stage: f64,
        bits: &mut u64,
        value: &mut (f64, f64),
        bracket: &mut u32,
        evaluations: &mut u64,
    ) -> (f64, f64) {
        let new_bits = stage.to_bits();
        if !enabled || *bits != new_bits {
            if cfg!(feature = "phase-profile") {
                *evaluations += 1;
            }
            *value = storage_hinted(area, beds, cell, stage, bracket);
            *bits = new_bits;
        }
        *value
    }

    /// The entry of `cell` if it is current for `stage`, else a fresh evaluation.
    #[inline]
    fn get(&self, area: &FlowArea, beds: &CellBeds, cell: usize, stage: f64) -> (f64, f64) {
        if self.enabled && self.bits[cell] == stage.to_bits() {
            self.values[cell]
        } else {
            let mut bracket = self.brackets[cell];
            storage_hinted(area, beds, cell, stage, &mut bracket)
        }
    }
}

#[inline]
fn storage_hinted(
    area: &FlowArea,
    beds: &CellBeds,
    cell: usize,
    stage: f64,
    bracket: &mut u32,
) -> (f64, f64) {
    cell_storage_hinted(
        area.tables.cell_volume.curve(cell),
        f64::from(area.mesh.cells[cell].surface_area),
        beds.table_stage(cell, stage),
        bracket,
    )
}

impl<'a> DiffusionWave<'a> {
    /// Build upper-triangle CSR in native physical cell order. Each interior face contributes
    /// one symmetric coupling. Its symbolic analysis is shared by all iterations and steps.
    pub fn new(area: &'a FlowArea, mut solver: Box<dyn LinearSolver>) -> Result<Self, String> {
        let mesh = &area.mesh;
        let n = mesh.physical_cell_count;
        let (pattern, face_slots) = crate::features::pressure_pattern(mesh);
        solver.analyze(&pattern).map_err(|e| e.to_string())?;
        let columns = fused::Columns::new(&pattern)?;
        let matrix = CsrMatrix {
            values: vec![0.0; pattern.nnz()],
            pattern,
        };
        Ok(Self {
            area,
            beds: Arc::new(CellBeds::of(mesh)),
            solver,
            matrix,
            face_slots,
            diagnostics: starting_record(),
            outer_reference: vec![0.0; n],
            active_boundaries: Vec::new(),
            active_structures: Vec::new(),
            volume_limits: Vec::new(),
            active_cache: ActiveCache::default(),
            scratch: DwScratch::default(),
            storage: StorageCache::new(n),
            volume_stage: None,
            last_solve_seconds: None,
            imposed_ghosts_do_not_seed: imposed_ghosts_do_not_seed_from_env()?,
            discharge_after_floor: discharge_after_floor_from_env()?,
            dry_step_skip: dry_step_skip_from_env()?,
            rain_last: false,
            outer2_skip: outer2_skip_from_env()?,
            strict_volume: false,
            conserve_drying: false,
            diag: DwDiag::from_env(),
            fenchel: fenchel_gate_from_env()?,
            fenchel_counts: FenchelCounts::default(),
            workers: None,
            adjacency: None,
            columns,
            cells: fused::CellArrays::new(mesh),
            newton_diag: diag::NewtonDiag::from_env(mesh)?,
            partial_work: PartialWorkspace::new(mesh),
            ended_on_grid: false,
            aspin_work: aspin::AspinWorkspace::new(n),
        })
    }

    /// The cell beds the next step reads.
    pub(crate) fn beds(&self) -> &Arc<CellBeds> {
        &self.beds
    }

    /// The cells of the local grid the last step ended on; `None` when it ended on the full mesh.
    pub(crate) fn final_grid(&self) -> Option<&[usize]> {
        self.ended_on_grid.then(|| self.partial_work.last_grid())
    }

    /// Read these cell beds from the next step on.
    pub(crate) fn set_beds(&mut self, beds: Arc<CellBeds>) {
        for cell in beds.lowered() {
            self.storage.bits[cell] = StorageCache::EMPTY;
        }
        self.beds = beds;
    }

    /// Whether dry cells count in the volume test and pass 0 is always re-tested post-solve
    /// ([`STRICT_VOLUME_ENV`]). Off, as in HEC-RAS, unless the caller asks: the engine reads no
    /// variable for it.
    pub fn set_strict_volume(&mut self, on: bool) {
        self.strict_volume = on;
    }

    /// Whether a cell that drains gives no more water than it holds (correction ND-4,
    /// docs/native-defects.md). Off, as in HEC-RAS, unless the caller asks. With it, `stage`,
    /// `discharge` and the sources of a returned [`Step`] balance in every cell to rounding, which
    /// `maximum_volume_residual` then holds, and a limited face reports the discharge it carried.
    /// A step with interior structures, or whose sources take more than a cell can give, is an
    /// error.
    pub fn set_conserve_drying(&mut self, on: bool) {
        self.conserve_drying = on;
    }

    /// Take the HEC-RAS 6.6 ending of a step on an empty local grid
    /// ([`PartialWorkspace::set_empty_grid_ends_step`]). Off under the 7.0 rule set.
    pub(crate) fn set_empty_grid_ends_step(&mut self, on: bool) {
        self.partial_work.set_empty_grid_ends_step(on);
    }

    /// Configure the unmasked outer-2 skip policy (`DD.6`) on this engine.
    pub fn set_outer2_skip(&mut self, mode: Outer2Skip) {
        self.outer2_skip = mode;
    }

    /// Configure the opt-in Fenchel dual gate ([`FENCHEL_GATE_ENV`]): `Some(kappa)` turns it
    /// on with that threshold scale, `None` off.
    pub fn set_fenchel_gate(&mut self, kappa: Option<f64>) {
        self.fenchel = kappa;
    }

    /// Run the face, cell and row loops of large meshes on `workers` and the calling
    /// thread. The results do not depend on the thread count.
    pub(crate) fn set_workers(&mut self, workers: Option<Arc<ThreadPool>>) {
        self.adjacency = workers.is_some().then(|| {
            Arc::new(parallel::Adjacency::new(
                &self.area.mesh,
                &self.matrix.pattern,
            ))
        });
        self.workers = workers;
    }

    /// Turn [`crate::assumed_rules::RAIN_LAST_ENV`] on or off.
    pub(crate) fn set_rain_last(&mut self, on: bool) {
        self.rain_last = on;
    }

    /// Track the stage of native's last cell-volume evaluation, starting from `stage`.
    pub(crate) fn track_volume_stage(&mut self, stage: &[f64]) {
        self.volume_stage = Some(stage[..self.area.mesh.physical_cell_count].to_vec());
    }

    /// The stage of native's last cell-volume evaluation, if tracked. Native evaluates cell
    /// volumes with each residual; a step that ends on the unconditional correction after a
    /// residual already in tolerance leaves them at the stage before that correction.
    pub(crate) fn volume_stage(&self) -> Option<&[f64]> {
        self.volume_stage.as_deref()
    }

    /// The full-mesh symbolic pattern, including rows of inactive cells.
    pub fn pattern(&self) -> &CsrPattern {
        &self.matrix.pattern
    }

    pub(crate) fn set_active_boundary_cells(&mut self, cells: Vec<usize>) {
        self.active_boundaries = cells;
    }

    /// Headwater and tailwater cells of same-mesh connections: level-0 active-grid seeds.
    pub(crate) fn set_active_structure_cells(&mut self, cells: Vec<usize>) {
        self.active_structures = cells;
    }

    /// Whether [`Self::set_conserve_drying`] is on.
    pub(crate) fn conserves_drying(&self) -> bool {
        self.conserve_drying
    }

    /// The limited withdrawals of the next step; that step takes them.
    pub(crate) fn set_volume_limits(&mut self, limits: Vec<VolumeLimit>) {
        self.volume_limits = limits;
    }

    pub(crate) fn diagnostics(&self) -> AreaIteration {
        self.diagnostics
    }

    /// A new variable-pattern solver for a time-refinement trial. The coarse
    /// solver, active grid and partial workspace are never borrowed for it.
    pub(crate) fn refinement_solver(&self) -> Result<Box<dyn LinearSolver>, String> {
        crate::dw_partial::variable_pattern_solver(self.solver.name())
            .ok_or_else(|| "unsupported local refinement backend".to_owned())
    }

    /// Publish diagnostics only after the complete refined interval succeeds.
    pub(crate) fn record_refinement(
        &mut self,
        state: &Step,
        reference: Vec<f64>,
        fraction: f64,
        residual: (f64, i32),
    ) {
        let mut correction = (0.0, -1);
        for (i, (z, before)) in state.stage.iter().zip(&reference).enumerate() {
            update_maximum(&mut correction, (z - before).abs(), i);
        }
        self.outer_reference = reference;
        self.diagnostics = dw_iteration_record(
            state.iterations,
            0,
            residual,
            correction,
            true,
            (fraction * 100.0) as f32,
        );
    }

    pub(crate) fn outer_reference(&self) -> &[f64] {
        &self.outer_reference
    }

    /// Advance the volume balance. Source rates are positive into each physical cell. The
    /// output stage includes only physical cells. Discharge has one value per native face.
    pub fn step(
        &mut self,
        previous_stage: &[f64],
        face_terms: &[FaceTerm],
        source_rates: &[f64],
        controls: StepControls,
    ) -> Result<Step, String> {
        self.step_weighted(
            previous_stage,
            face_terms,
            source_rates,
            controls,
            None,
            None,
        )
    }

    /// [`Self::step_weighted`], but a step that runs out of solves short of its volume balance is
    /// taken as HEC-RAS takes it ([`StepControls::native_iteration_cap`]) and not refused. Its
    /// record says that it did not converge.
    pub(crate) fn step_weighted_or_unbalanced(
        &mut self,
        previous_stage: &[f64],
        face_terms: &[FaceTerm],
        source_rates: &[f64],
        controls: StepControls,
        prepared: Option<PreparedFaces<'_>>,
        interior: Option<&dyn InteriorFlux>,
    ) -> Result<Step, String> {
        let limits = self.volume_limits.clone();
        let take = |engine: &mut Self, controls| {
            engine.step_weighted(
                previous_stage,
                face_terms,
                source_rates,
                controls,
                prepared,
                interior,
            )
        };
        let first = take(self, controls);
        if !matches!(&first, Err(error) if ran_out_of_solves(error)) {
            return first;
        }
        self.volume_limits = limits;
        let capped = StepControls {
            native_iteration_cap: true,
            ..controls
        };
        let step = take(self, capped)?;
        // HEC-RAS reports a step that ends where it began as converged, whatever its volumes.
        self.diagnostics.status = -1;
        Ok(step)
    }

    pub(crate) fn step_weighted(
        &mut self,
        previous_stage: &[f64],
        face_terms: &[FaceTerm],
        source_rates: &[f64],
        controls: StepControls,
        prepared: Option<PreparedFaces<'_>>,
        interior: Option<&dyn InteriorFlux>,
    ) -> Result<Step, String> {
        if crate::step_stats::on() {
            let beds = self.beds.levels();
            crate::step_stats::wetness(previous_stage, |i| beds[i]);
        }
        let mut scratch = std::mem::take(&mut self.scratch);
        let result = self.step_weighted_with(
            &mut scratch,
            previous_stage,
            face_terms,
            source_rates,
            controls,
            prepared,
            interior,
        );
        self.scratch = scratch;
        result
    }

    #[allow(clippy::too_many_arguments, clippy::unnecessary_lazy_evaluations)]
    fn step_weighted_with(
        &mut self,
        scratch: &mut DwScratch,
        previous_stage: &[f64],
        face_terms: &[FaceTerm],
        source_rates: &[f64],
        controls: StepControls,
        prepared: Option<PreparedFaces<'_>>,
        interior: Option<&dyn InteriorFlux>,
    ) -> Result<Step, String> {
        let _p = crate::prof::phase("dw.step");
        let limits = std::mem::take(&mut self.volume_limits);
        self.ended_on_grid = false;
        let mesh = &self.area.mesh;
        let n = mesh.physical_cell_count;
        if previous_stage.len() != n
            || source_rates.len() != n
            || face_terms.len() != mesh.faces.len()
        {
            return Err("DW step input dimensions disagree with mesh".into());
        }
        if !(controls.seconds.is_finite()
            && controls.seconds > 0.0
            && (0.5..=1.0).contains(&controls.theta)
            && controls.stage_tolerance.is_finite()
            && controls.stage_tolerance > 0.0
            && controls.volume_tolerance.is_finite()
            && controls.volume_tolerance > 0.0
            && controls.max_iterations > 0)
        {
            return Err("invalid DW time-step or convergence controls".into());
        }
        for (i, ((&stage, &rate), &bed)) in previous_stage
            .iter()
            .zip(source_rates)
            .zip(self.beds.levels())
            .enumerate()
        {
            if !stage.is_finite() || stage < bed || !rate.is_finite() {
                return Err(format!("cell {i}: invalid initial stage or source rate"));
            }
        }
        if self.conserve_drying && (interior.is_some() || !limits.is_empty()) {
            return Err(
                "the drying-cell correction does not cover flows of structures inside the mesh"
                    .into(),
            );
        }
        if self.dry_step_skip
            && dry_and_unfed(
                mesh,
                self.beds.levels(),
                previous_stage,
                face_terms,
                source_rates,
                interior,
            )?
        {
            return Ok(self.skip_dry_step(previous_stage, face_terms, controls.seconds));
        }
        let flow_area = self.area;
        let beds = &*Arc::clone(&self.beds);
        let workers = self.workers.clone();
        let adjacency = self.adjacency.clone();
        // The pool and its incidence lists, when this mesh is large enough to repay them.
        let parallel =
            pool_for(workers.as_deref(), n, Cost::DiffusionStep).zip(adjacency.as_deref());
        let evaluations_before = self.storage.evaluations;
        let p_assemble = crate::prof::phase("dw.assemble");
        let dt = controls.seconds;
        let implicit = controls.theta * dt;
        let explicit = (1.0 - controls.theta) * dt;
        let diagonal = &self.matrix.pattern.row_ptr[..n];
        let DwScratch {
            target,
            base_target,
            conductance_sum,
            face_weights,
            stage_faces,
            pressure_diag,
            target_with_stage,
            rhs,
            delta,
            pressure,
            residual_area,
            outer_stage,
            face_volume,
            face_parts,
            scans,
        } = scratch;
        // The storage entries now match `previous_stage`, the starting `stage`. Only the stage
        // update below changes a cell's stage, and it refreshes the entry there.
        // Cell sources that join at the residual, after every boundary term. Without the
        // switch they are part of `target` from the start.
        let late_sources = self.rain_last.then_some(source_rates);
        match parallel {
            // Writes every entry: `target` keeps its old values only until then.
            Some((pool, _)) => parallel::initial_target(
                pool,
                flow_area,
                beds,
                &mut self.storage,
                previous_stage,
                source_rates,
                late_sources.is_some(),
                dt,
                target,
            ),
            None => {
                target.clear();
                target.extend((0..n).map(|i| {
                    let stored = self
                        .storage
                        .refresh(flow_area, beds, i, previous_stage[i])
                        .0;
                    if late_sources.is_some() {
                        stored
                    } else {
                        stored + dt * source_rates[i]
                    }
                }));
            }
        }
        base_target.clear();
        base_target.extend_from_slice(target);
        stage_faces.clear();
        // Interior transfers re-evaluated at later outer iterations replace their flux terms.
        let mut terms = std::borrow::Cow::Borrowed(face_terms);
        if let Some((pool, adjacency)) = parallel {
            // The parallel assembly writes every face weight, conductance sum and stored
            // value itself (zeros first), so the buffers need no serial clearing.
            let conductance_sum = sized(conductance_sum, n);
            let face_weights = sized(face_weights, mesh.faces.len());
            parallel::assemble(
                pool,
                adjacency,
                parallel::Faces {
                    mesh,
                    terms: face_terms,
                    face_slots: &self.face_slots,
                    previous_stage,
                    weights: prepared.map(|p| p.weights),
                    dt,
                    implicit,
                    explicit,
                },
                &self.matrix.pattern.row_ptr,
                &mut self.matrix.values,
                target,
                conductance_sum,
                face_weights,
                face_volume,
                stage_faces,
                face_parts,
            )?;
        } else {
            let conductance_sum = zeroed(conductance_sum, n);
            let face_weights = zeroed(face_weights, mesh.faces.len());
            self.matrix.values.fill(0.0);
            for (index, (&term, face)) in face_terms.iter().zip(&mesh.faces).enumerate() {
                let [a, b] = face.cells;
                match term {
                    FaceTerm::Closed => {}
                    FaceTerm::Interior { conductance }
                        if valid_conductance(conductance) && self.face_slots[index].is_some() =>
                    {
                        let coeff =
                            prepared.map_or_else(|| implicit * conductance, |p| p.weights[index]);
                        self.matrix.values[self.face_slots[index].unwrap()] -= coeff;
                        face_weights[index] = coeff;
                        let volume =
                            explicit * conductance * (previous_stage[a] - previous_stage[b]);
                        target[a] -= volume;
                        target[b] += volume;
                    }
                    FaceTerm::Stage {
                        conductance,
                        elevation,
                    } if valid_conductance(conductance) && elevation.is_finite() => {
                        let (cell, _) = mesh.boundary_cell(index).ok_or_else(|| {
                            format!("face {index}: stage requires an external face")
                        })?;
                        face_weights[index] =
                            prepared.map_or_else(|| implicit * conductance, |p| p.weights[index]);
                        target[cell] -= explicit * conductance * (previous_stage[cell] - elevation);
                        stage_faces.push(StageFace {
                            index,
                            cell,
                            elevation,
                        });
                    }
                    FaceTerm::Flux { discharge } if discharge.is_finite() => {
                        match mesh.boundary_cell(index) {
                            Some((cell, sign)) => target[cell] -= dt * f64::from(sign) * discharge,
                            // An interior transfer (same-mesh gate) leaves the face's first cell.
                            None => {
                                target[a] -= dt * discharge;
                                target[b] += dt * discharge;
                            }
                        }
                    }
                    _ => return Err(format!("face {index}: invalid DW face term")),
                }
            }

            for (cell, sum) in conductance_sum.iter_mut().enumerate() {
                *sum = mesh
                    .cell_faces(cell)
                    .iter()
                    .filter(|entry| matches!(terms[entry.face], FaceTerm::Interior { .. }))
                    .map(|entry| face_weights[entry.face])
                    .sum();
            }
        }
        // The off-diagonal values are final for the step: the parallel row pass reads the
        // reflected entries from their column-order copy.
        let fused_rows = crate::tuning::switches().fused_rows;
        if let Some((pool, _)) = parallel
            && fused_rows
        {
            self.columns.refresh(pool, &self.matrix.values);
        }
        drop(p_assemble);
        // Every iteration overwrites these five whole before it reads them (`pressure` holds
        // the pressure products of the separate loops).
        let pressure_diag = sized(pressure_diag, n);
        let target_with_stage = sized(target_with_stage, n);
        let mut stage = previous_stage.to_vec();
        let rhs = sized(rhs, n);
        let delta = zeroed(delta, n);
        let residual_area = sized(residual_area, n);
        let pressure = sized(pressure, n);
        outer_stage.clear();
        outer_stage.extend_from_slice(previous_stage);
        let mut outer_iterations = 1;
        let mut inner_iterations = 0;
        let mut iterations = 0;
        // The off-diagonal values are assembled once per step above; inside the
        // iteration loop only diagonal entries are rewritten (the storage area,
        // the stage-face weights and the transfer slopes), so every full solve
        // after the first in this step is a diagonal-only refresh of the last one.
        let mut full_solve_done = false;
        let mut aspin_passes = 0usize;
        let mut need_aspin_polish = false;
        let mut correction;
        let p_select = crate::prof::phase("dw.active_select");
        let mut active = ActiveDomain::select_cached(
            &mut self.active_cache,
            mesh,
            beds.levels(),
            previous_stage,
            source_rates,
            &self.active_boundaries,
            &self.active_structures,
            &self.matrix.pattern,
            self.solver.name(),
        );
        drop(p_select);
        let mut accepted_before_correction = None;
        // Same-mesh gates are evaluated once per outer iteration, at the stage entering it (the
        // stage the step starts from on the first). Inside the iteration the transfer is the
        // value there plus the upstream cell's tangent, whose slope joins that cell's diagonal.
        // A stage the inner solves pass through never reaches the gate law.
        let mut held = match interior {
            Some(interior) => interior.evaluate(outer_stage)?,
            None => Vec::new(),
        };
        let mut added = if held
            .iter()
            .any(|t| matches!(t.mode, TransferMode::AddBetweenCells { .. }))
        {
            vec![0.0; held.len()]
        } else {
            Vec::new()
        };
        if let Some(interior) = interior {
            interior.applied(&held);
        }
        if let Some(d) = self.newton_diag.as_mut() {
            d.begin_step(mesh, previous_stage);
        }
        // Set when the flow test says the structures still move: this iteration cannot end.
        let mut gates_moving = false;
        loop {
            // Native evaluates cell volumes with each residual, except the one fast-unsteady
            // repeats after an accepted unconditional correction.
            if accepted_before_correction.is_none()
                && let Some(tracked) = self.volume_stage.as_mut()
            {
                tracked.copy_from_slice(&stage);
            }
            apply_transfers(
                mesh,
                dt,
                &held,
                outer_stage,
                &stage,
                &mut terms,
                target,
                &mut added,
            )?;
            let p_rows = crate::prof::phase("dw.rows");
            pressure_diag.copy_from_slice(conductance_sum);
            target_with_stage.copy_from_slice(target);
            for &StageFace {
                index,
                cell,
                elevation,
            } in stage_faces.iter()
            {
                let weight = if outer_iterations > 1 {
                    prepared.map_or(face_weights[index], |p| p.outer_stage_weights[index])
                } else {
                    face_weights[index]
                };
                pressure_diag[cell] += weight;
                target_with_stage[cell] += weight * elevation;
            }
            drop(p_rows);
            // On the pool, the rows, the pressure product and the residual scan in one pass
            // (`fused`); on one thread, or with the switch off, as three loops.
            let p_fused = crate::prof::phase("dw.rows_product_scan");
            let scan = if let Some((pool, _)) = parallel
                && fused_rows
            {
                let inputs = fused::RowInputs {
                    pattern: &self.matrix.pattern,
                    cells: &self.cells,
                    beds: beds.levels(),
                    storage: &self.storage.values,
                    target_with_stage,
                    pressure_diag,
                    late_sources,
                    dt,
                    stage: &stage,
                    outer_stage,
                };
                fused::rows_parallel(
                    pool,
                    &inputs,
                    &self.columns,
                    scans,
                    &mut self.matrix.values,
                    rhs,
                    residual_area,
                )
                .totals()
            } else {
                match parallel {
                    Some((pool, _)) => parallel::rows(
                        pool,
                        mesh,
                        &self.matrix.pattern.row_ptr,
                        &self.storage.values,
                        target_with_stage,
                        pressure_diag,
                        late_sources,
                        dt,
                        &mut self.matrix.values,
                        rhs,
                        residual_area,
                    ),
                    None => {
                        for (i, &(volume, area)) in self.storage.values.iter().enumerate() {
                            let surface = self.cells.surface[i];
                            rhs[i] =
                                add_late_source(target_with_stage[i], late_sources, i, dt) - volume;
                            let mut value = area + pressure_diag[i];
                            residual_area[i] = area.max(RESIDUAL_AREA_FRACTION * surface);
                            // A zero-area, isolated dry cell has a zero residual. Keep its row
                            // positive.
                            if value == 0.0 {
                                value = surface;
                            }
                            self.matrix.values[diagonal[i]] = value;
                        }
                    }
                }
                match parallel {
                    Some((pool, adjacency)) => parallel::pressure_product(
                        pool,
                        adjacency,
                        &self.matrix,
                        pressure_diag,
                        &stage,
                        pressure,
                    ),
                    None => pressure_product(&self.matrix, pressure_diag, &stage, pressure),
                }
                for (b, p) in rhs.iter_mut().zip(pressure.iter()) {
                    *b -= p;
                }
                residual_scan(
                    scans,
                    parallel.map(|(pool, _)| pool),
                    beds.levels(),
                    rhs,
                    residual_area,
                    &stage,
                    outer_stage,
                )
            };
            // The transfer slopes join the diagonal after the row pass, as before; the
            // pressure product reads the pressure diagonal, which they do not change.
            for transfer in &held {
                self.matrix.values[diagonal[transfer.cell]] += dt * transfer.slope;
            }
            let (maximum_volume_residual, unmasked_residual_depth, residual_depth, scanned) = scan;
            let residual_depth = if self.strict_volume {
                all_cell_residual(rhs, residual_area)
            } else {
                residual_depth
            };
            correction = scanned;
            // Native tests the residual evaluated before each solve. When the
            // unconditional first solve of an outer iteration starts within tolerance,
            // the inner loop ends after that solve without a new residual test.
            drop(p_fused);
            let accepted_before = accepted_before_correction.take();
            let reported_residual = accepted_before.unwrap_or(residual_depth);
            // Under `native_iteration_cap` an outer iteration also ends when its own solve
            // count reaches the limit, and the step ends when the solves of all its outer
            // iterations reach it. The total is tested only here, at the end of an outer
            // iteration, so a step can use more solves than the limit.
            let solve_limit = controls.max_iterations + 1;
            let inner_at_limit = controls.native_iteration_cap && inner_iterations >= solve_limit;
            let step_at_limit = controls.native_iteration_cap && iterations >= solve_limit;
            // If ASPIN just collapsed local brackets, only allow early exit without a final
            // global polish solve when the unmasked (wet + dry) residual is below `polish_tol`.
            let aspin_blocks_exit = if need_aspin_polish {
                need_aspin_polish = false;
                let polish_tol = self.aspin_work.polish_tol();
                if polish_tol <= 0.0 {
                    true
                } else {
                    let unmasked = rhs
                        .iter()
                        .zip(residual_area.iter())
                        .map(|(r, a)| r.abs() / a)
                        .fold(0.0f64, f64::max);
                    unmasked >= polish_tol
                }
            } else {
                false
            };
            // Opt-in Fenchel dual gate (G2): eligible only on plain steps (no interior
            // structures, volume-limited withdrawals, moving gates, ASPIN block, pre-solve
            // acceptance, strict volume checking, or native iteration cap). Never skips the
            // first solve (inner == 0), because dropping a nonzero initial residual discards
            // that step's net forcing.
            let gate_open = self.fenchel.is_some()
                && !self.strict_volume
                && interior.is_none()
                && held.is_empty()
                && limits.is_empty()
                && !gates_moving
                && !aspin_blocks_exit
                && accepted_before.is_none()
                && !controls.native_iteration_cap;
            // The first native correction is unconditional for a nonzero balance.
            // It can wet a dry cell even when the wet-cell residual is zero.
            if !aspin_blocks_exit
                && (accepted_before.is_some()
                    || inner_at_limit
                    || ((inner_iterations > 0 || maximum_volume_residual == 0.0)
                        && residual_depth.0 < controls.volume_tolerance))
            {
                // DD.6 unmasked outer-2 skip: if outer iteration 1 already satisfies the
                // unmasked volume-balance gate across ALL cells (including draining/dry cells),
                // and no interior structure or stage-boundary weight change alters the system on
                // outer iteration 2, skip the redundant second outer pass cleanly.
                let mut unmasked_outer2_depth = unmasked_residual_depth;
                // The residual shift of each stage-boundary cell from the outer-2 weights.
                let mut deltas: Vec<(usize, f64)> = Vec::new();
                if outer_iterations == 1
                    && !stage_faces.is_empty()
                    && let Some(prepared) = prepared
                {
                    for &StageFace {
                        index,
                        cell,
                        elevation,
                    } in stage_faces.iter()
                    {
                        let dw = prepared.outer_stage_weights[index] - face_weights[index];
                        if dw != 0.0 {
                            let d = dw * (elevation - stage[cell]);
                            if let Some((_, sum)) = deltas.iter_mut().find(|(c, _)| *c == cell) {
                                *sum += d;
                            } else {
                                deltas.push((cell, d));
                            }
                        }
                    }
                    for &(cell, d) in &deltas {
                        let shifted = (rhs[cell] + d).abs() / residual_area[cell];
                        if shifted > unmasked_outer2_depth {
                            unmasked_outer2_depth = shifted;
                        }
                    }
                }
                let stage_converged = correction.0 < controls.stage_tolerance && !gates_moving;
                let skip_tol = match self.outer2_skip {
                    Outer2Skip::Off => None,
                    Outer2Skip::VolumeTolerance => Some(controls.volume_tolerance),
                    Outer2Skip::Threshold(t) => Some(t),
                };
                let outer2_skipped = !stage_converged
                    && outer_iterations == 1
                    && inner_iterations > 0
                    && interior.is_none()
                    && limits.is_empty()
                    && !gates_moving
                    && !inner_at_limit
                    && skip_tol.is_some_and(|tol| unmasked_outer2_depth < tol);
                // Opt-in Fenchel dual gate (G2): the next outer iteration starts from this
                // residual (shifted by its stage-boundary weights) and its correction is bounded
                // by the dual certificate, so below the stage tolerance it cannot change the
                // convergence decision; end the step here instead.
                let fenchel_outer = gate_open
                    && !stage_converged
                    && !outer2_skipped
                    && inner_iterations > 0
                    && !inner_at_limit
                    && !step_at_limit
                    && {
                        self.fenchel_counts.checks += 1;
                        let kappa = self.fenchel.unwrap_or(1.0);
                        fenchel_certificate(
                            parallel.map(|(pool, _)| pool),
                            rhs,
                            &self.storage.values,
                            &deltas,
                        ) < kappa * controls.stage_tolerance
                    };
                if fenchel_outer {
                    self.fenchel_counts.g2 += 1;
                    crate::prof::count("dw.fenchel_g2", 1);
                }
                let outer2_skipped = outer2_skipped || fenchel_outer;
                if self.diag.enabled && outer_iterations == 1 {
                    if stage_converged {
                        self.diag.outer1_converged_stage += 1;
                    } else {
                        if unmasked_outer2_depth == 0.0 {
                            self.diag.outer1_res_zero += 1;
                        }
                        if unmasked_outer2_depth < 1e-12 {
                            self.diag.outer1_res_lt_1e12 += 1;
                        }
                        if unmasked_outer2_depth < 1e-6 {
                            self.diag.outer1_res_lt_1e6 += 1;
                        }
                        if unmasked_outer2_depth < 1e-3 {
                            self.diag.outer1_res_lt_1e3 += 1;
                        }
                        if unmasked_outer2_depth < controls.volume_tolerance {
                            self.diag.outer1_res_lt_vol += 1;
                        } else {
                            self.diag.outer1_res_ge_vol_masked_ok += 1;
                        }
                    }
                }
                if let Some(d) = self.newton_diag.as_mut() {
                    d.note_outer_done(inner_iterations);
                }
                if stage_converged
                    || outer2_skipped
                    || step_at_limit
                    || (!controls.native_iteration_cap
                        && outer_iterations == controls.max_iterations)
                {
                    if outer2_skipped {
                        crate::prof::count("dw.outer2_skipped", 1);
                        if self.diag.enabled {
                            self.diag.outer2_skipped += 1;
                        }
                    }
                    if self.diag.enabled {
                        self.diag.steps += 1;
                        self.diag.total_solves += iterations as u64;
                    }
                    if self.fenchel.is_some() {
                        self.fenchel_counts.steps += 1;
                        self.fenchel_counts.solves += iterations as u64;
                    }
                    if let Some(d) = self.newton_diag.as_mut() {
                        d.end_step(iterations, 0, outer_iterations);
                    }
                    self.outer_reference.copy_from_slice(outer_stage);
                    self.diagnostics = dw_iteration_record(
                        iterations,
                        outer_iterations - 1,
                        reported_residual,
                        correction,
                        // A zero correction is reported first, then the limit, then a
                        // correction within tolerance (or unmasked DD.6 outer-2 skip).
                        ((correction.0 < controls.stage_tolerance || outer2_skipped)
                            && !step_at_limit)
                            || correction.0 == 0.0,
                        // A step that needs no solve reports the step-start grid while any
                        // cell is wet (the correction scan found a cell), else the full domain.
                        active
                            .as_ref()
                            .filter(|_| iterations > 0 || correction.1 >= 0)
                            .map_or(100.0, |grid| grid.percent(n)),
                    );
                    self.active_cache.park(active.take());
                    self.report_storage(evaluations_before);
                    let outer = outer_iterations > 1;
                    return self.finish_accepted(
                        previous_stage,
                        controls,
                        stage,
                        &terms,
                        source_rates,
                        &|face| last_weight(face_weights, prepared, outer, &terms, face),
                        iterations,
                        maximum_volume_residual,
                    );
                }
                if self.diag.enabled && outer_iterations == 1 {
                    self.diag.outer2_entered += 1;
                }
                // The next outer iteration enters at this stage: evaluate the gates there, so
                // the local grid below takes the new value.
                if let Some(interior) = interior {
                    let mut fresh = interior.evaluate(&stage)?;
                    gates_moving = interior.relax(&mut fresh, &held, outer_iterations)?;
                    held = fresh;
                    interior.applied(&held);
                    apply_transfers(
                        mesh, dt, &held, &stage, &stage, &mut terms, target, &mut added,
                    )?;
                }
                // So are the withdrawals limited by the volume of their cell.
                for limit in &limits {
                    let FaceTerm::Flux { discharge: old } = terms[limit.face] else {
                        return Err(format!("face {}: withdrawal without flux", limit.face));
                    };
                    let fresh =
                        limit.discharge(mesh, &terms, |cell| stage[cell].max(beds.levels()[cell]));
                    if fresh != old {
                        target[limit.cell] -= dt * limit.sign * (fresh - old);
                        terms.to_mut()[limit.face] = FaceTerm::Flux { discharge: fresh };
                    }
                }
                // Native evaluates a local grid at the start of every later outer iteration, also
                // while the structure flows still move: the local iterations carry them on.
                let p_partial = crate::prof::phase("dw.partial");
                if let Some(prepared) = prepared {
                    if let Some(d) = self.newton_diag.as_mut() {
                        d.note_partial_attempt();
                    }
                    let imposed = if self.imposed_ghosts_do_not_seed {
                        stage_faces.as_slice()
                    } else {
                        &[]
                    };
                    let structures = if controls.native_partial_structure_seeds {
                        self.active_structures.as_slice()
                    } else {
                        &[]
                    };
                    let selected = self.partial_work.select(
                        mesh,
                        &stage,
                        outer_stage,
                        previous_stage,
                        outer_iterations == 1,
                        controls.stage_tolerance,
                        &CurrentGrid {
                            cells: active.as_ref().map(ActiveDomain::grid_cells),
                        },
                        imposed,
                        structures,
                    );
                    if selected.is_none()
                        && let Some(d) = self.newton_diag.as_mut()
                    {
                        d.note_partial_select_none();
                    }
                    // HEC-RAS 6.6: from the third outer iteration on an empty grid ends the step
                    // at this stage and with these transfers. It counts as one more solve.
                    if selected.is_none()
                        && outer_iterations > 1
                        && interior.is_some()
                        && self.partial_work.empty_grid_ends_step()
                    {
                        self.outer_reference.copy_from_slice(&stage);
                        self.diagnostics = empty_grid_record(iterations + 1, outer_iterations);
                        self.active_cache.park(active.take());
                        self.report_storage(evaluations_before);
                        return Ok(self.finish_step(
                            previous_stage,
                            controls.theta,
                            stage,
                            &terms,
                            iterations,
                            maximum_volume_residual,
                        ));
                    }
                    if let Some(cells) = selected {
                        let cell_count = cells.len();
                        let maybe_partial = self.partial_work.try_correction(
                            &cells,
                            PartialStep {
                                mesh,
                                active: CurrentGrid {
                                    cells: active.as_ref().map(ActiveDomain::grid_cells),
                                },
                                beds: beds.levels(),
                                face_slots: &self.face_slots,
                                full: &self.matrix,
                                stage_faces,
                                prepared,
                                previous_stage,
                                base_target,
                                late_sources,
                                face_terms: &terms,
                                limits: &limits,
                                transfers: interior.map(|interior| LocalTransfers {
                                    interior,
                                    held: &held,
                                    moving: gates_moving,
                                    outers_before: outer_iterations,
                                }),
                                imposed,
                                structures,
                                controls,
                                solves_before: iterations,
                                strict_volume: self.strict_volume,
                            },
                            &stage,
                            |i, z| self.storage.get(flow_area, beds, i, z),
                            self.solver.name(),
                        )?;
                        if maybe_partial.is_none() {
                            if let Some(d) = self.newton_diag.as_mut() {
                                d.note_partial_try_none();
                            }
                            // The full mesh goes on from this stage with the transfers held here.
                            if let Some(interior) = interior {
                                interior.evaluate(&stage)?;
                                interior.applied(&held);
                            }
                        }
                        if let Some(partial) = maybe_partial {
                            self.ended_on_grid = true;
                            if let Some(d) = self.newton_diag.as_mut() {
                                d.note_partial_applied(cell_count, partial.solves);
                                d.end_step(
                                    iterations,
                                    partial.solves,
                                    outer_iterations + partial.outers,
                                );
                            }
                            crate::prof::count("dw.partial.applied", 1);
                            if self.fenchel.is_some() {
                                self.fenchel_counts.steps += 1;
                                self.fenchel_counts.solves += (iterations + partial.solves) as u64;
                            }
                            if self.diag.enabled {
                                if outer_iterations == 1 {
                                    self.diag.outer2_partial_applied += 1;
                                }
                                self.diag.steps += 1;
                                self.diag.total_solves += (iterations + partial.solves) as u64;
                            }
                            if controls.native_partial_structure_seeds
                                && !self.active_structures.is_empty()
                            {
                                crate::prof::count("dw.partial.structure_seeded", 1);
                            }
                            self.outer_reference.copy_from_slice(&partial.reference);
                            // The last local solve starts from `reference` without a later residual.
                            if let Some(tracked) = self.volume_stage.as_mut() {
                                tracked.copy_from_slice(&partial.reference);
                            }
                            let solves = iterations + partial.solves;
                            let outer = outer_iterations + partial.outers - 1;
                            self.diagnostics = if partial.empty {
                                empty_grid_record(solves, outer)
                            } else {
                                dw_iteration_record(
                                    solves,
                                    outer,
                                    partial.residual,
                                    partial.correction,
                                    !partial.capped,
                                    // The last grid the step solved on.
                                    (100.0 * (partial.cells as f64 / n as f64)) as f32,
                                )
                            };
                            self.active_cache.park(active.take());
                            self.report_storage(evaluations_before);
                            let replaced = replaced_fluxes(&partial.held);
                            for &(face, discharge) in partial.limited.iter().chain(&replaced) {
                                terms.to_mut()[face] = FaceTerm::Flux { discharge };
                            }
                            return self.finish_accepted(
                                previous_stage,
                                controls,
                                partial.stage,
                                &terms,
                                source_rates,
                                &|face| {
                                    last_weight(face_weights, Some(prepared), true, &terms, face)
                                },
                                iterations + 1,
                                partial.maximum_volume_residual,
                            );
                        }
                    }
                }
                drop(p_partial);
                if self.diag.enabled && outer_iterations == 1 {
                    self.diag.outer2_full_fallback += 1;
                }
                outer_stage.copy_from_slice(&stage);
                outer_iterations += 1;
                inner_iterations = 0;
                aspin_passes = 0;
                need_aspin_polish = false;
                continue;
            }
            if let Some(d) = self.newton_diag.as_mut()
                && inner_iterations > 0
                && residual_depth.0 >= controls.volume_tolerance
            {
                d.note_unconverged_inner(
                    mesh,
                    inner_iterations,
                    &stage,
                    rhs,
                    residual_area,
                    pressure_diag,
                    &self.storage.values,
                    &self.storage.brackets,
                    residual_depth,
                    controls.volume_tolerance,
                );
            }
            // Without the opt-in, an outer iteration that runs out of solves stops the run.
            if !controls.native_iteration_cap && inner_iterations == controls.max_iterations {
                break;
            }
            if inner_iterations >= 1
                && held.is_empty()
                && aspin_passes < self.aspin_work.max_passes()
                && self.aspin_work.try_collapse(
                    flow_area,
                    beds,
                    &self.face_slots,
                    &self.matrix,
                    pressure_diag,
                    rhs,
                    residual_area,
                    &mut self.storage,
                    &mut stage,
                    controls.volume_tolerance,
                    workers.as_deref(),
                    self.solver.name(),
                )
            {
                aspin_passes += 1;
                need_aspin_polish = true;
                continue;
            }
            // The unconditional first solve can start with a residual already in
            // tolerance. Native retains that accepted check and exits after that
            // solve without re-testing the post-solve residual. Under `strict_volume`,
            // require the post-solve residual of every cell (wet and dry) to pass
            // instead so a pass-0 overshoot across a dry-bed subgrid kink cannot
            // bypass convergence.
            if !self.strict_volume
                && inner_iterations == 0
                && residual_depth.0 < controls.volume_tolerance
            {
                accepted_before_correction = Some(residual_depth);
            }
            let record = crate::step_stats::on();
            if record && outer_iterations == 1 && inner_iterations == 0 {
                crate::step_stats::coupling(&self.matrix);
            }
            if record {
                crate::step_stats::sample(&self.matrix, rhs, residual_area.iter().copied());
            }
            let solve_started = record.then(std::time::Instant::now);
            let p_solve = crate::prof::phase("dw.solve");
            let solved_active = if let Some(grid) = active.as_mut() {
                grid.solve(&self.matrix, rhs, delta)?
            } else {
                false
            };
            if let Some(d) = self.newton_diag.as_mut() {
                d.before_solve(
                    &self.matrix,
                    &stage,
                    rhs,
                    residual_area,
                    &self.storage.values,
                    &self.storage.brackets,
                    outer_iterations,
                    inner_iterations,
                    accepted_before_correction.is_some(),
                    solved_active,
                );
            }
            if !solved_active {
                self.active_cache.park(active.take());
                // Inexact Newton: while the volume residual is far above its
                // tolerance the linear solve may stop proportionally early; the
                // scale reaches 1 (full tolerance) as the residual approaches
                // tolerance, and the iteration-1 solve of an already converged
                // residual is always at full tolerance. Backends that ignore the
                // hint keep the exact solve.
                let tol_scale =
                    if inner_iterations == 0 && residual_depth.0 <= controls.volume_tolerance {
                        1.0
                    } else {
                        (residual_depth.0 / controls.volume_tolerance).clamp(1.0, 1000.0)
                    };
                if let Some(previous) = self.last_solve_seconds {
                    self.solver
                        .hint_warm_scale(fast_unsteady_linalg::dt_warm_scale(
                            controls.seconds,
                            previous,
                        ));
                }
                self.last_solve_seconds = Some(controls.seconds);
                self.solver.hint_next_solve(full_solve_done, tol_scale);
                self.solver
                    .factor_solve_analyzed(&self.matrix, rhs, delta)
                    .map_err(|e| e.to_string())?;
                full_solve_done = true;
            }
            drop(p_solve);
            if let Some(started) = solve_started {
                crate::step_stats::solve(started.elapsed());
            }
            let p_update = crate::prof::phase("dw.update_stage");
            if let Some((pool, _)) = parallel {
                parallel::update_stage(
                    pool,
                    flow_area,
                    beds,
                    &mut self.storage,
                    &mut stage,
                    delta,
                )?;
            } else {
                for (i, (z, &dz)) in stage.iter_mut().zip(delta.iter()).enumerate() {
                    if !dz.is_finite() {
                        return Err(format!("cell {i}: non-finite DW stage correction"));
                    }
                    *z += dz;
                    self.storage.refresh(flow_area, beds, i, *z);
                }
            }
            drop(p_update);
            inner_iterations += 1;
            iterations += 1;
        }
        let (cell, &residual) = rhs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        Err(format!(
            "DW {UNBALANCED}: cell {cell}, residual {residual} ft^3, stage {} ft, invert {} ft, max correction {} ft",
            stage[cell],
            beds.levels()[cell],
            correction.0,
        ))
    }
    /// Phase-profile builds: the step's `cell_storage` evaluations.
    fn report_storage(&self, before: u64) {
        if cfg!(feature = "phase-profile") {
            crate::prof::count("dw.storage_evaluations", self.storage.evaluations - before);
        }
    }

    /// The step [`DRY_STEP_SKIP_ENV`] leaves unsolved: the stages stay, the record is that of a
    /// step without a solve, and only the prescribed fluxes carry a discharge.
    ///
    /// A flux prescribed out of a dry cell has no water to take. As after a solve, it is still
    /// reported, and the volume residual holds what the cell did not deliver. With
    /// [`Self::set_conserve_drying`] the face carries nothing and nothing is left over.
    fn skip_dry_step(&mut self, previous_stage: &[f64], terms: &[FaceTerm], seconds: f64) -> Step {
        self.outer_reference.copy_from_slice(previous_stage);
        self.diagnostics = dw_iteration_record(0, 0, (0.0, -1), (0.0, -1), true, 100.0);
        let delivered = |&term: &FaceTerm| match term {
            FaceTerm::Flux { discharge } if !self.conserve_drying => discharge,
            _ => 0.0,
        };
        let discharge: Vec<f64> = terms.iter().map(delivered).collect();
        let mesh = &self.area.mesh;
        let undelivered = (0..mesh.physical_cell_count).map(|cell| {
            let faces = mesh.cell_faces(cell).iter();
            let out: f64 = faces
                .map(|entry| f64::from(entry.orientation) * discharge[entry.face])
                .sum();
            (seconds * out).abs()
        });
        let maximum_volume_residual = undelivered.fold(0.0, f64::max);
        Step {
            stage: previous_stage.to_vec(),
            discharge,
            iterations: 0,
            maximum_volume_residual,
        }
    }

    /// [`Self::finish_step`], with the balance of every cell closed when
    /// [`Self::set_conserve_drying`] asks for it. `weight` gives the implicit volume weight of a
    /// face in the last system.
    #[allow(clippy::too_many_arguments)]
    fn finish_accepted(
        &self,
        previous_stage: &[f64],
        controls: StepControls,
        stage: Vec<f64>,
        terms: &[FaceTerm],
        sources: &[f64],
        weight: &dyn Fn(usize) -> f64,
        iterations: usize,
        maximum_volume_residual: f64,
    ) -> Result<Step, String> {
        let StepControls { seconds, theta, .. } = controls;
        let solved = self.conserve_drying.then(|| stage.clone());
        let mut step = self.finish_step(
            previous_stage,
            theta,
            stage,
            terms,
            iterations,
            maximum_volume_residual,
        );
        if let Some(stage) = &solved {
            let solved = crate::drying::Solved {
                area: self.area,
                beds: &self.beds,
                previous_stage,
                stage,
                sources,
                terms,
                weight,
                seconds,
                theta,
            };
            crate::drying::close(&solved, &mut step)?;
        }
        Ok(step)
    }

    fn finish_step(
        &self,
        previous_stage: &[f64],
        theta: f64,
        mut stage: Vec<f64>,
        terms: &[FaceTerm],
        iterations: usize,
        maximum_volume_residual: f64,
    ) -> Step {
        let _p = crate::prof::phase("dw.finish");
        let mesh = &self.area.mesh;
        let beds = self.beds.levels();
        let workers = self.workers.as_deref();
        let floor = |stage: &mut [f64]| {
            let clamp = |stage: &mut [f64], beds: &[f64]| {
                for (stage, &bed) in stage.iter_mut().zip(beds) {
                    *stage = stage.max(bed);
                }
            };
            match pool_for(workers, stage.len(), Cost::DiffusionStep) {
                Some(pool) if stage.len() == beds.len() => {
                    let run = crate::par::run_length(pool, stage.len());
                    let parts = stage.chunks_mut(run).zip(beds.chunks(run));
                    crate::par::run_parts(pool, parts, |(stage, beds)| clamp(stage, beds));
                }
                _ => clamp(stage, beds),
            }
        };
        if self.discharge_after_floor {
            floor(&mut stage);
        }
        // Every face reports its discharge at the accepted stage, including the faces a local
        // grid cut: native evaluates them again after the local correction (BaldEagle p18
        // BaldEagleCr at 34.83 h).
        let discharge_at = |face: usize| {
            let term = terms[face];
            if theta != 1.0
                && let FaceTerm::Stage {
                    conductance,
                    elevation,
                } = term
            {
                let (cell, sign) = mesh.boundary_cell(face).unwrap();
                let gradient =
                    stage_difference(theta, previous_stage[cell], stage[cell], elevation);
                return f64::from(sign) * (conductance * gradient);
            }
            face_discharge(mesh, &stage, face, term)
        };
        let discharge = match pool_for(self.workers.as_deref(), terms.len(), Cost::DiffusionStep) {
            Some(pool) => parallel::discharges(pool, terms.len(), discharge_at),
            None => (0..terms.len()).map(discharge_at).collect(),
        };
        floor(&mut stage);
        Step {
            stage,
            discharge,
            iterations,
            maximum_volume_residual,
        }
    }
}

impl Drop for DiffusionWave<'_> {
    fn drop(&mut self) {
        if let Some(d) = self.newton_diag.as_ref() {
            d.print_summary();
        }
    }
}

/// The implicit volume weight that the last system of a step gave `face`: from the second outer
/// iteration on (`outer`) an imposed stage takes its corrected weight.
fn last_weight(
    weights: &[f64],
    prepared: Option<PreparedFaces<'_>>,
    outer: bool,
    terms: &[FaceTerm],
    face: usize,
) -> f64 {
    match (terms[face], prepared) {
        (FaceTerm::Stage { .. }, Some(prepared)) if outer => prepared.outer_stage_weights[face],
        _ => weights[face],
    }
}

// Keep the native groups of four and the reversed tail. Scatter the reflected
// triangle only after completing all stored row products.
pub(crate) fn pressure_product(
    matrix: &CsrMatrix,
    diagonal: &[f64],
    stage: &[f64],
    out: &mut [f64],
) {
    pressure_product_with(&matrix.pattern, &matrix.values, diagonal, stage, out);
}

/// [`pressure_product`] with the stored values apart from their pattern.
pub(crate) fn pressure_product_with(
    pattern: &CsrPattern,
    values: &[f64],
    diagonal: &[f64],
    stage: &[f64],
    out: &mut [f64],
) {
    for (row, value) in out.iter_mut().enumerate() {
        *value = row_product(pattern, values, diagonal, stage, row);
    }
    for (row, &z) in stage.iter().enumerate() {
        for index in pattern.row_ptr[row] + 1..pattern.row_ptr[row + 1] {
            out[pattern.col_idx[index]] += values[index] * z;
        }
    }
}

/// The stored entries of one row times their stages.
#[inline(always)]
fn row_product(
    pattern: &CsrPattern,
    values: &[f64],
    diagonal: &[f64],
    stage: &[f64],
    row: usize,
) -> f64 {
    row_product_at(pattern, values, 0, diagonal, stage, row)
}

/// [`row_product`] with `values` holding the stored values from index `base` on. Always
/// inlined, so a zero `base` folds away in the whole-matrix loops.
#[inline(always)]
fn row_product_at(
    pattern: &CsrPattern,
    values: &[f64],
    base: usize,
    diagonal: &[f64],
    stage: &[f64],
    row: usize,
) -> f64 {
    let start = pattern.row_ptr[row];
    let end = pattern.row_ptr[row + 1];
    let cols = &pattern.col_idx[start..end];
    let coeffs = &values[start - base..end - base];
    let (columns, tail_cols) = cols.as_chunks::<4>();
    let (blocks, tail) = coeffs.as_chunks::<4>();
    // Preserve the native (0+2)+(1+3) tree and reversed scalar tail.
    // The stored diagonal includes storage, but this product excludes it.
    let group = |v: &[f64; 4], c: &[usize; 4]| {
        (v[0] * stage[c[0]] + v[2] * stage[c[2]]) + (v[1] * stage[c[1]] + v[3] * stage[c[3]])
    };
    let mut sum = 0.0;
    let mut groups = blocks.iter().zip(columns);
    if let Some((first, c)) = groups.next() {
        let mut first = *first;
        first[0] = diagonal[row];
        sum += group(&first, c);
        for (v, c) in groups {
            sum += group(v, c);
        }
        for (&v, &c) in tail.iter().zip(tail_cols).rev() {
            sum += v * stage[c];
        }
    } else if let Some((&c, rest)) = tail_cols.split_first() {
        for (&v, &c) in tail[1..].iter().zip(rest).rev() {
            sum += v * stage[c];
        }
        sum += diagonal[row] * stage[c];
    }
    sum
}

/// Whether a step starts dry and unfed ([`DRY_STEP_SKIP_ENV`]): every cell at its minimum
/// elevation and without a source, no prescribed flux into a cell, no imposed stage above its
/// cell, and no interior transfer with a discharge.
fn dry_and_unfed(
    mesh: &crate::mesh::Mesh,
    beds: &[f64],
    stage: &[f64],
    terms: &[FaceTerm],
    source_rates: &[f64],
    interior: Option<&dyn InteriorFlux>,
) -> Result<bool, String> {
    let dry = stage
        .iter()
        .zip(source_rates)
        .zip(beds)
        .all(|((&z, &rate), &bed)| z <= bed && rate == 0.0);
    if !dry {
        return Ok(false);
    }
    for (face, &term) in terms.iter().enumerate() {
        let fed = match (term, mesh.boundary_cell(face)) {
            (FaceTerm::Flux { discharge }, Some((_, sign))) => f64::from(sign) * discharge < 0.0,
            (FaceTerm::Flux { discharge }, None) => discharge != 0.0,
            (
                FaceTerm::Stage {
                    conductance,
                    elevation,
                },
                Some((cell, _)),
            ) => conductance > 0.0 && elevation > stage[cell],
            _ => false,
        };
        if fed {
            return Ok(false);
        }
    }
    let Some(interior) = interior else {
        return Ok(true);
    };
    let transfers = interior.evaluate(stage)?;
    if transfers.iter().any(|t| t.discharge != 0.0) {
        return Ok(false);
    }
    interior.applied(&transfers);
    Ok(true)
}

/// Both parts of a DW stage face use this step's prescribed ordinate. Only the
/// physical cell varies between the explicit and implicit terms.
pub(crate) fn stage_difference(theta: f64, start: f64, end: f64, imposed: f64) -> f64 {
    if theta == 1.0 {
        end - imposed
    } else {
        theta * (end - imposed) + (1.0 - theta) * (start - imposed)
    }
}

/// The discharge of one face term at `stage`.
#[inline]
pub(crate) fn face_discharge(
    mesh: &crate::mesh::Mesh,
    stage: &[f64],
    face: usize,
    term: FaceTerm,
) -> f64 {
    face_discharge_at(mesh, |cell| stage[cell], face, term)
}

/// [`face_discharge`] with the stages from a function of the cell.
#[inline]
pub(crate) fn face_discharge_at(
    mesh: &crate::mesh::Mesh,
    stage: impl Fn(usize) -> f64,
    face: usize,
    term: FaceTerm,
) -> f64 {
    let [a, b] = mesh.faces[face].cells;
    match term {
        FaceTerm::Closed => 0.0,
        FaceTerm::Interior { conductance } => conductance * (stage(a) - stage(b)),
        FaceTerm::Stage {
            conductance,
            elevation,
        } => {
            let (cell, sign) = mesh.boundary_cell(face).unwrap();
            let flow = conductance * (stage(cell) - elevation);
            flow * f64::from(sign)
        }
        FaceTerm::Flux { discharge } => discharge,
    }
}
pub(crate) fn update_maximum(maximum: &mut (f64, i32), value: f64, cell: usize) {
    if maximum.1 < 0 || value > maximum.0 {
        *maximum = (value, cell as i32);
    }
}

/// `update_maximum` over a run of values, split so that runs can be scanned apart and
/// joined in order with the serial result: the first candidate, and the first largest
/// of the candidates that are numbers. The serial scan keeps a first candidate that is
/// not a number (no later value compares greater), and otherwise the first largest.
#[derive(Clone, Copy)]
pub(crate) struct MaxPick {
    first: (f64, i32),
    best: (f64, i32),
}

impl MaxPick {
    pub(crate) const NONE: Self = Self {
        first: (0.0, -1),
        best: (0.0, -1),
    };

    #[inline]
    pub(crate) fn offer(&mut self, value: f64, cell: usize) {
        use core::hint::select_unpredictable;
        let candidate = (value, cell as i32);
        self.first = select_unpredictable(self.first.1 < 0, candidate, self.first);
        let take = !value.is_nan() && (self.best.1 < 0 || value > self.best.0);
        self.best = select_unpredictable(take, candidate, self.best);
    }

    /// `self` covers the cells before `later`.
    pub(crate) fn join(self, later: Self) -> Self {
        Self {
            first: if self.first.1 < 0 {
                later.first
            } else {
                self.first
            },
            best: if later.best.1 >= 0 && (self.best.1 < 0 || later.best.0 > self.best.0) {
                later.best
            } else {
                self.best
            },
        }
    }

    pub(crate) fn result(self) -> (f64, i32) {
        if self.first.1 < 0 || self.first.0.is_nan() {
            self.first
        } else {
            self.best
        }
    }
}

/// The residual scan of one Newton iteration, equal to the serial loop at any split.
#[derive(Clone, Copy)]
struct ResidualScan {
    /// Largest |volume residual| over the scanned (not skipped) cells.
    volume: f64,
    /// Largest depth residual over the scanned cells, wet or dry.
    unmasked: f64,
    /// Depth residual over the wet scanned cells.
    depth: MaxPick,
    /// |stage - outer stage| over the wet scanned cells.
    correction: MaxPick,
}

impl ResidualScan {
    fn join(self, later: Self) -> Self {
        Self {
            volume: self.volume.max(later.volume),
            unmasked: self.unmasked.max(later.unmasked),
            depth: self.depth.join(later.depth),
            correction: self.correction.join(later.correction),
        }
    }
}

/// Cells per task of the parallel residual scan: fixed, so the split does not depend
/// on the thread count (the join is exact at any split in any case).
const SCAN_CHUNK: usize = 16_384;

/// Scan `rhs` (volume residuals), the depth residuals `|rhs| / residual_area` and the
/// stage corrections. A cell is wet when its stage is above its bed. Returns
/// `(max |rhs|, max depth residual, (depth residual, cell), (correction, cell))`; the cell
/// indices are the serial loop's.
#[allow(clippy::too_many_arguments)]
fn residual_scan(
    scans: &mut Vec<ResidualScan>,
    pool: Option<&ThreadPool>,
    beds: &[f64],
    rhs: &[f64],
    residual_area: &[f64],
    stage: &[f64],
    outer_stage: &[f64],
) -> (f64, f64, (f64, i32), (f64, i32)) {
    let n = stage.len();
    let scan = |range: std::ops::Range<usize>| {
        let mut out = ResidualScan {
            volume: 0.0,
            unmasked: 0.0,
            depth: MaxPick::NONE,
            correction: MaxPick::NONE,
        };
        for i in range {
            let abs_r = rhs[i].abs();
            if abs_r > out.volume {
                out.volume = abs_r;
            }
            let depth_res = abs_r / residual_area[i];
            if depth_res > out.unmasked {
                out.unmasked = depth_res;
            }
            let current = stage[i];
            if current > beds[i] {
                out.depth.offer(depth_res, i);
                out.correction.offer((current - outer_stage[i]).abs(), i);
            }
        }
        out
    };
    let total = match pool.filter(|_| n > SCAN_CHUNK) {
        Some(pool) => {
            use rayon::prelude::*;
            pool.install(|| {
                (0..n.div_ceil(SCAN_CHUNK))
                    .into_par_iter()
                    .map(|c| scan(c * SCAN_CHUNK..n.min((c + 1) * SCAN_CHUNK)))
                    .collect_into_vec(scans)
            });
            let mut parts = scans.iter().copied();
            let first = parts.next().expect("at least one chunk");
            parts.fold(first, ResidualScan::join)
        }
        None => scan(0..n),
    };
    (
        total.volume,
        total.unmasked,
        total.depth.result(),
        total.correction.result(),
    )
}

pub(crate) fn iteration_record(
    solves: usize,
    outer: usize,
    residual: (f64, i32),
    correction: (f64, i32),
    converged: bool,
    percent_active: f32,
) -> AreaIteration {
    let total = solves.saturating_sub(1);
    AreaIteration {
        inner: total.saturating_sub(outer) as i32,
        outer: outer as i32,
        residual: (residual.0 as f32, residual.1),
        correction: (correction.0 as f32, correction.1),
        trimmed_correction: None,
        // Shared with SWE-ELM. DW's zero-correction status 7 is applied by
        // `dw_iteration_record`, so SWE keeps its qualified rule.
        status: if converged {
            i32::from(correction.1 >= 0)
        } else {
            -1
        },
        sampled_status: None,
        percent_active,
    }
}

/// Native reports the initial condition as a step without a solve: no residual or correction
/// cell, status 0, and the full domain active.
pub(crate) fn starting_record() -> AreaIteration {
    dw_iteration_record(0, 0, (0.0, -1), (0.0, -1), true, 100.0)
}

/// DW iteration record. Native stops the outer loop on an exactly zero correction
/// and reports status 7 for it, whichever solve produced the accepted stage.
pub(crate) fn dw_iteration_record(
    solves: usize,
    outer: usize,
    residual: (f64, i32),
    correction: (f64, i32),
    converged: bool,
    percent_active: f32,
) -> AreaIteration {
    let mut record = iteration_record(
        solves,
        outer,
        residual,
        correction,
        converged,
        percent_active,
    );
    if converged && correction.1 >= 0 && correction.0 == 0.0 {
        record.status = 7;
    }
    record
}

/// The record of a step that an empty local grid ended (HEC-RAS 6.6): status 7, no residual or
/// correction cell, and no active cell.
pub(crate) fn empty_grid_record(solves: usize, outer: usize) -> AreaIteration {
    AreaIteration {
        status: 7,
        ..iteration_record(solves, outer, (0.0, -1), (0.0, -1), true, 0.0)
    }
}

/// `1` ends a diffusion-wave step only when the post-solve volume residual of every cell (wet and
/// dry) is within the tolerance, rather than keeping HEC-RAS's wet-only mask and pre-solve pass-0
/// acceptance. A cell can still retain up to `volume_tolerance * max(A_i, 0.1 * surface_area)` per
/// step. Not native parity: it changes results, so it acts only together with the opt-in
/// `route::UNQUALIFIED_STRICT_VOLUME`, which a run then records, and is refused without it. The
/// standalone diffusion-wave loops on the host have it; every other route refuses it.
pub const STRICT_VOLUME_ENV: &str = "FAST_UNSTEADY_STRICT_VOLUME";

/// Whether [`STRICT_VOLUME_ENV`] asks for the strict test.
pub fn strict_volume_from_env() -> Result<bool, String> {
    parse_strict_volume(&std::env::var(STRICT_VOLUME_ENV).unwrap_or_default())
}

/// The volume test of a model that was opted in or not (`opted_in`). The variable without the
/// opt-in is an error, so no result of the strict test goes unmarked and no run with the variable
/// set passes for one.
pub(crate) fn strict_volume(opted_in: bool) -> Result<bool, String> {
    if opted_in || !strict_volume_from_env()? {
        return Ok(opted_in);
    }
    Err(format!(
        "{key}: {STRICT_VOLUME_ENV}=1 also tests the dry cells for convergence, which changes \
         results; it needs the opt-in {key}",
        key = crate::route::UNQUALIFIED_STRICT_VOLUME
    ))
}

fn parse_strict_volume(value: &str) -> Result<bool, String> {
    match value.trim() {
        "" | "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(format!("{STRICT_VOLUME_ENV} must be 0 or 1, not {value:?}")),
    }
}

/// The largest residual depth of all cells, dry ones included, and its cell. A NaN is returned as
/// it stands, so it never passes the test.
fn all_cell_residual(rhs: &[f64], residual_area: &[f64]) -> (f64, i32) {
    let mut largest = (0.0, -1);
    for (cell, (balance, area)) in rhs.iter().zip(residual_area).enumerate() {
        let depth = balance.abs() / area;
        if depth.is_nan() {
            return (depth, cell as i32);
        }
        if depth > largest.0 {
            largest = (depth, cell as i32);
        }
    }
    largest
}

fn valid_conductance(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// Default sparse SPD backend.
#[cfg(feature = "faer")]
pub fn faer_solver() -> Box<dyn LinearSolver> {
    Box::<fast_unsteady_linalg::faer_spd::FaerSpdSolver>::default()
}

/// faer for the full-mesh solves of the diffusion-wave engine: with four threads or more it
/// factors a mesh from 16,000 cells in parallel (`FaerOptions::for_mesh`).
#[cfg(feature = "faer")]
pub fn faer_mesh_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::faer_spd::FaerSpdSolver::for_mesh())
}

/// Settings of [`jacobi_solver`] in this process ([`fast_unsteady_linalg::jacobi`]).
#[cfg(feature = "faer")]
pub(crate) static JACOBI: std::sync::OnceLock<fast_unsteady_linalg::jacobi::JacobiOptions> =
    std::sync::OnceLock::new();

/// Opt-in diagonal-preconditioned conjugate gradients, with faer made only for a solve that does
/// not converge.
#[cfg(feature = "faer")]
pub(crate) fn jacobi_solver() -> Box<dyn LinearSolver> {
    let options = JACOBI.get().copied().unwrap_or_default();
    Box::new(fast_unsteady_linalg::jacobi::JacobiPcgSolver::new(
        options,
        Box::new(faer_solver),
    ))
}

/// Share the physics workers and defer the backend-specific factorization until fallback.
#[cfg(any(feature = "faer", feature = "mkl-link"))]
pub(crate) fn jacobi_solver_with_pool(
    options: fast_unsteady_linalg::jacobi::JacobiOptions,
    direct: fast_unsteady_linalg::jacobi::MakeDirect,
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
) -> Box<dyn LinearSolver> {
    use fast_unsteady_linalg::jacobi::JacobiPcgSolver;
    #[cfg(feature = "faer-parallel")]
    {
        Box::new(JacobiPcgSolver::with_pool(options, direct, pool))
    }
    #[cfg(not(feature = "faer-parallel"))]
    {
        let _ = pool;
        Box::new(JacobiPcgSolver::new(options, direct))
    }
}

/// Opt-in double-pairwise aggregation AMG-FCG backend (`--solver amg`). Experimental, capped at
/// L2, and never the default. Standalone SWE-ELM requires the separate CPU AMG opt-in.
pub fn amg_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::amg::AmgSpdSolver::for_diffusion_wave())
}

/// The CUDA AGMG hybrid solver (`--solver gpu-amg`): systems of at least
/// `FAST_UNSTEADY_GPU_AMG_MIN_N` unknowns solve on the GPU, smaller ones on the CPU AMG solver.
#[cfg(feature = "gpu-amg")]
pub fn gpu_amg_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_gpu_dw_cuda::GpuAmgSpdSolver::default())
}

/// The native-style one-core MKL backend with a fixed symbolic pattern.
#[cfg(feature = "mkl")]
pub fn mkl_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::pardiso::PardisoSolver::native_spd(
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forcing::tests::two_cell_area;
    use fast_unsteady_linalg::skyline::SkylineSolver;

    #[test]
    fn hydraulic_row_preserves_group_order_at_every_tail_and_base() {
        let stage: Vec<_> = (0..25).map(|i| (i as f64 + 1.0) / 3.0).collect();
        let diagonal = [0.0, 1.0e16];
        for width in 1..=24 {
            let pattern = CsrPattern {
                n: 2,
                row_ptr: vec![0, 1, width + 1],
                col_idx: (0..=width).collect(),
            };
            let mut values: Vec<_> = (0..=width)
                .map(|i| [1.0, -0.5, 2.0, -5.0e15][i % 4])
                .collect();
            values[1] = f64::NAN; // The stored diagonal must never enter this product.
            let term = |i: usize| {
                let v = if i == 1 { diagonal[1] } else { values[i] };
                v * stage[i]
            };
            let mut expected = 0.0;
            let tail = 1 + width / 4 * 4;
            for i in (1..tail).step_by(4) {
                expected += (term(i) + term(i + 2)) + (term(i + 1) + term(i + 3));
            }
            for i in (tail..=width).rev() {
                expected += term(i);
            }
            for base in [0, 1] {
                let actual = row_product_at(&pattern, &values[base..], base, &diagonal, &stage, 1);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "width {width}, base {base}"
                );
            }
        }
    }

    #[test]
    fn maximum_keeps_first_nan_signed_zero_and_ties() {
        for samples in [[f64::NAN, 9.0, 9.0], [-0.0, 0.0, f64::NAN], [1.0, 2.0, 2.0]] {
            let mut pick = MaxPick::NONE;
            for (i, x) in samples.into_iter().enumerate() {
                pick.offer(x, i);
            }
            let expected = usize::from(samples[0] == 1.0);
            let (value, index) = pick.result();
            assert_eq!(index, expected as i32);
            assert_eq!(value.to_bits(), samples[expected].to_bits());
        }
    }

    #[test]
    fn the_floor_switch_changes_the_discharge_from_a_stage_below_the_bed() {
        let area = two_cell_area();
        let mut engine = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        // Cell 1 (minimum 100.5 ft) ends the solve below its bed.
        let terms = [
            FaceTerm::Closed,
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 2.0 },
        ];
        let stage = vec![101.0, 100.0];
        engine.discharge_after_floor = false;
        let off = engine.finish_step(&[], 1.0, stage.clone(), &terms, 0, 0.0);
        engine.discharge_after_floor = true;
        let on = engine.finish_step(&[], 1.0, stage, &terms, 0, 0.0);
        assert_eq!(off.discharge[2], 2.0);
        assert_eq!(on.discharge[2], 1.0);
        // The returned stage is floored either way.
        assert_eq!(off.stage, [101.0, 100.5]);
        assert_eq!(on.stage, [101.0, 100.5]);
    }
}

#[cfg(test)]
mod dry_step_tests {
    use super::*;
    use crate::forcing::tests::two_cell_area;
    use fast_unsteady_linalg::skyline::SkylineSolver;

    fn controls() -> StepControls {
        StepControls {
            seconds: 30.0,
            theta: 1.0,
            stage_tolerance: 1e-10,
            volume_tolerance: 1e-10,
            max_iterations: 40,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        }
    }

    #[test]
    fn stage_flow_balances_the_storage_change_even_when_end_head_reverses() {
        let area = two_cell_area();
        let mut engine = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        let terms = [
            FaceTerm::Stage {
                conductance: 100.0,
                elevation: 101.5,
            },
            FaceTerm::Closed,
            FaceTerm::Closed,
        ];
        for theta in [0.6, 1.0] {
            let controls = StepControls {
                theta,
                ..controls()
            };
            let step = engine
                .step(&[101.0, 101.0], &terms, &[0.0; 2], controls)
                .unwrap();
            let stored = 100.0 * (step.stage[0] - 101.0);
            assert_eq!(step.stage[0] > 101.5, theta < 1.0);
            assert!(step.discharge[0] < 0.0);
            assert!((stored + controls.seconds * step.discharge[0]).abs() < 1e-9);
        }
    }

    #[test]
    fn a_dry_unfed_step_keeps_its_stages_and_reports_no_solve() {
        let area = two_cell_area();
        let mut engine = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        let (_, sign) = area.mesh.boundary_cell(0).unwrap();
        let outflow = f64::from(sign) * 0.25;
        // Both cells at their minimum, an outflow from cell 0 and an open face between them.
        let terms = [
            FaceTerm::Flux { discharge: outflow },
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 5.0 },
        ];
        let stage = [100.0, 100.5];
        let step = engine
            .step(&stage, &terms, &[0.0, 0.0], controls())
            .unwrap();
        assert_eq!(step.stage, stage);
        assert_eq!(step.iterations, 0);
        assert_eq!(step.discharge, [outflow, 0.0, 0.0]);
        // The dry cell delivered none of the 0.25 cfs in 30 s.
        assert_eq!(step.maximum_volume_residual, 7.5);
        let record = engine.diagnostics();
        assert_eq!(
            (record.inner, record.outer, record.status),
            (0, 0, 0),
            "{record:?}"
        );
        assert_eq!((record.residual.1, record.correction.1), (-1, -1));
        assert_eq!(record.percent_active, 100.0);
        engine.dry_step_skip = false;
        let solved = engine
            .step(&stage, &terms, &[0.0, 0.0], controls())
            .unwrap();
        assert!(solved.iterations > 0);
    }

    #[test]
    fn a_source_a_wet_cell_an_inflow_or_a_higher_stage_is_solved() {
        let area = two_cell_area();
        let mesh = &area.mesh;
        let (_, sign) = mesh.boundary_cell(0).unwrap();
        let sign = f64::from(sign);
        let skip = |stage: &[f64], terms: &[FaceTerm], rain: &[f64]| {
            dry_and_unfed(mesh, &[100.0, 100.5], stage, terms, rain, None).unwrap()
        };
        let dry = [100.0, 100.5];
        let open = FaceTerm::Interior { conductance: 5.0 };
        let closed = [FaceTerm::Closed, FaceTerm::Closed, open];
        let with = |first: FaceTerm| [first, FaceTerm::Closed, open];
        assert!(skip(&dry, &closed, &[0.0, 0.0]));
        assert!(!skip(&[100.01, 100.5], &closed, &[0.0, 0.0]));
        assert!(!skip(&dry, &closed, &[0.0, 1e-9]));
        assert!(!skip(
            &dry,
            &with(FaceTerm::Flux { discharge: -sign }),
            &[0.0, 0.0]
        ));
        assert!(skip(
            &dry,
            &with(FaceTerm::Flux { discharge: sign }),
            &[0.0, 0.0]
        ));
        let stage_at = |elevation| FaceTerm::Stage {
            conductance: 1.0,
            elevation,
        };
        assert!(!skip(&dry, &with(stage_at(100.2)), &[0.0, 0.0]));
        assert!(skip(&dry, &with(stage_at(99.0)), &[0.0, 0.0]));
        let transfer = [
            FaceTerm::Closed,
            FaceTerm::Closed,
            FaceTerm::Flux { discharge: 0.5 },
        ];
        assert!(!skip(&dry, &transfer, &[0.0, 0.0]));
    }
}

#[cfg(test)]
mod assumed_rules_tests {
    use super::*;
    use crate::forcing::tests::two_cell_area;
    use fast_unsteady_linalg::skyline::SkylineSolver;

    #[test]
    fn a_late_source_joins_after_the_boundary_term() {
        // 1000 ft3 stored, 512 ft3 leaving through a boundary face and a rain volume of half
        // an ulp of 1000: the rain survives only when it joins last.
        let rain = [2.0_f64.powi(-44)];
        let early = (1000.0 + rain[0]) - 512.0;
        let late = add_late_source(1000.0 - 512.0, Some(&rain), 0, 1.0);
        assert_eq!(early, 488.0);
        assert_eq!(late, 488.0 + rain[0]);
        assert_ne!(early.to_bits(), late.to_bits());
        assert_eq!(add_late_source(early, None, 0, 1.0), early);
    }

    #[test]
    fn rain_last_solves_the_same_balance() {
        let area = two_cell_area();
        let controls = StepControls {
            seconds: 30.0,
            theta: 1.0,
            stage_tolerance: 1e-10,
            volume_tolerance: 1e-10,
            max_iterations: 40,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let faces = [
            FaceTerm::Flux { discharge: -1.0 },
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 5.0 },
        ];
        let stage = [101.0, 101.5];
        let run = |rain_last: bool, rain: &[f64]| {
            let mut engine = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
            engine.set_rain_last(rain_last);
            engine.step(&stage, &faces, rain, controls).unwrap().stage
        };
        // Without rain the two orders are the same sums.
        assert_eq!(run(false, &[0.0, 0.0]), run(true, &[0.0, 0.0]));
        let (early, late) = (run(false, &[0.5, 0.25]), run(true, &[0.5, 0.25]));
        for (a, b) in early.iter().zip(&late) {
            assert!((a - b).abs() < 1e-9, "{early:?} {late:?}");
        }
        assert!(late[0] > run(true, &[0.0, 0.0])[0]);
    }
}

#[cfg(test)]
pub(crate) mod native_iteration_cap_tests {
    use super::*;
    use crate::forcing::tests::two_cell_area;
    use crate::htab::Tables;
    use fast_unsteady_linalg::skyline::SkylineSolver;

    /// The two-cell mesh with cell 0's storage slope halving from 1024 ft² at each whole foot
    /// above 100 ft. Each solve of a 1488 ft³ inflow from 100.5 ft then lands on an exact binary
    /// fraction: 101.953125, 102.90625, 103.8125, 104.625, 105.25 and last 105.5 ft.
    pub(crate) fn stepped_area() -> FlowArea {
        let mut area = two_cell_area();
        area.tables.cell_volume = std::sync::Arc::new(Tables::from_owned(
            vec![0..7, 7..10, 10..10, 10..10],
            vec![
                [100.0, 0.0],
                [101.0, 1024.0],
                [102.0, 1536.0],
                [103.0, 1792.0],
                [104.0, 1920.0],
                [105.0, 1984.0],
                [106.0, 2016.0],
                [100.5, 0.0],
                [101.5, 100.0],
                [102.5, 200.0],
            ],
        ));
        area
    }

    /// The two-cell mesh with cell 0's storage steep from 100.75 to 101.25 ft. The first solve of a
    /// 1024 ft³ inflow from 100.5 ft ends at 101.5 ft, and the second is back at 100.5 ft.
    pub(crate) fn cycling_area() -> FlowArea {
        let mut area = two_cell_area();
        area.tables.cell_volume = std::sync::Arc::new(Tables::from_owned(
            vec![0..5, 5..8, 8..8, 8..8],
            vec![
                [100.0, 0.0],
                [100.75, 768.0],
                [101.25, 1920.0],
                [102.25, 2432.0],
                [103.25, 2944.0],
                [100.5, 0.0],
                [101.5, 100.0],
                [102.5, 200.0],
            ],
        ));
        area
    }

    #[test]
    fn a_step_that_ends_where_it_began_did_not_converge() {
        let area = cycling_area();
        let mut engine = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        let controls = StepControls {
            seconds: 1.0,
            theta: 1.0,
            stage_tolerance: 1e-6,
            volume_tolerance: 1e-6,
            max_iterations: 1,
            native_iteration_cap: true,
            native_partial_structure_seeds: false,
        };
        let (start, faces) = ([100.5, 100.5], [FaceTerm::Closed; 3]);
        // The cap by itself reports it as HEC-RAS does.
        let step = engine.step(&start, &faces, &[1024.0, 0.0], controls);
        assert_eq!(
            (step.unwrap().stage[0], engine.diagnostics().status),
            (100.5, 7)
        );
        let step = engine.step_weighted_or_unbalanced(
            &start,
            &faces,
            &[1024.0, 0.0],
            StepControls {
                native_iteration_cap: false,
                ..controls
            },
            None,
            None,
        );
        assert_eq!(
            (step.unwrap().stage[0], engine.diagnostics().status),
            (100.5, -1)
        );
    }

    #[test]
    fn a_limited_withdrawal_takes_the_inflow_of_its_own_step() {
        let area = stepped_area();
        // Cell 0 holds 204.8 ft³, all of it asked for in 10 s; cell 1 runs into it at 2 cfs per
        // foot, and did not in the step before.
        let (previous, volume_rate) = ([100.2, 102.0], (100.2 - 100.0) * 1024.0 / 10.0);
        let terms = [
            FaceTerm::Flux {
                discharge: volume_rate,
            },
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 2.0 },
        ];
        let controls = StepControls {
            seconds: 10.0,
            theta: 1.0,
            stage_tolerance: 1e-4,
            volume_tolerance: 1e-4,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let limit = VolumeLimit {
            face: 0,
            cell: 0,
            sign: 1.0,
            wanted: 1.0e6,
            volume_rate,
        };
        let mut engine = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        engine.set_volume_limits(vec![limit]);
        let emptied = engine.step(&previous, &terms, &[0.0; 2], controls).unwrap();
        // The limit holds for one step: the next one takes the flow it is given.
        let kept = engine.step(&previous, &terms, &[0.0; 2], controls).unwrap();
        assert_eq!(kept.discharge[0], volume_rate);
        assert!(kept.stage[0] > 100.03, "{:?}", kept.stage);
        assert!(emptied.stage[0] < 100.0001, "{:?}", emptied.stage);
        // Face 2 runs from cell 0 to cell 1, so its flow into cell 0 is negative.
        let taken = volume_rate - emptied.discharge[2];
        assert!(emptied.discharge[2] < -3.0);
        assert!((emptied.discharge[0] - taken).abs() < 1e-3);
    }

    /// One 1 s step with every face closed and `inflow` ft³/s into cell 0.
    fn step(
        inflow: f64,
        max_iterations: usize,
        cap: bool,
    ) -> Result<(Step, AreaIteration), String> {
        let area = stepped_area();
        let mut engine = DiffusionWave::new(&area, Box::new(SkylineSolver::new()))?;
        let step = engine.step(
            &[100.5, 100.5],
            &[FaceTerm::Closed; 3],
            &[inflow, 0.0],
            StepControls {
                seconds: 1.0,
                theta: 1.0,
                stage_tolerance: 1e-6,
                volume_tolerance: 1e-6,
                max_iterations,
                native_iteration_cap: cap,
                native_partial_structure_seeds: false,
            },
        )?;
        Ok((step, engine.diagnostics()))
    }

    /// Solves, cell 0's stage and the reported status of the six-solve inflow.
    fn run(max_iterations: usize, cap: bool) -> Result<(usize, f64, i32), String> {
        let (step, record) = step(1488.0, max_iterations, cap)?;
        Ok((step.iterations, step.stage[0], record.status))
    }

    #[test]
    fn strict_volume_counts_the_dry_cells() {
        // Cell 1 holds the largest residual depth; the default test skips it while it is dry.
        assert_eq!(
            all_cell_residual(&[1.0, -8.0, 2.0], &[10.0, 4.0, 10.0]),
            (2.0, 1)
        );
        assert_eq!(all_cell_residual(&[0.0; 2], &[1.0; 2]), (0.0, -1));
        let (depth, cell) = all_cell_residual(&[5.0, f64::NAN, 9.0], &[1.0; 3]);
        assert!(depth.is_nan() && cell == 1);
        assert_eq!(
            ["", "0", " 1 "].map(parse_strict_volume),
            [Ok(false), Ok(false), Ok(true)]
        );
        assert!(parse_strict_volume("yes").is_err());
    }

    #[test]
    fn a_step_within_the_limit_is_unchanged_by_the_cap() {
        for max_iterations in [6, 20] {
            for cap in [false, true] {
                assert_eq!(run(max_iterations, cap), Ok((6, 105.5, 7)), "{cap}");
            }
        }
    }

    #[test]
    fn without_the_cap_an_outer_iteration_out_of_solves_stops_the_run() {
        for max_iterations in [3, 5] {
            let error = run(max_iterations, false).unwrap_err();
            assert!(error.contains("did not converge"), "{error}");
        }
    }

    #[test]
    fn with_the_cap_the_step_is_accepted_at_the_maximum_plus_one() {
        // Four solves of the six, short of the balance.
        assert_eq!(run(3, true), Ok((4, 104.625, -1)));
        let (step, _) = step(1488.0, 3, true).unwrap();
        assert_eq!(step.maximum_volume_residual, 40.0);
        // The sixth solve closes the balance, and it is also the limit.
        assert_eq!(run(5, true), Ok((6, 105.5, -1)));
    }

    #[test]
    fn the_cap_counts_solves_where_the_default_counts_outer_iterations() {
        // One linear solve of 256 ft³, corrected by 0.25 ft. The default accepts it at the last
        // outer iteration; the cap allows one more, which finds nothing to correct.
        for (cap, status) in [(false, -1), (true, 7)] {
            let (step, record) = step(256.0, 1, cap).unwrap();
            assert_eq!(
                (step.iterations, step.stage[0], record.status),
                (1, 100.75, status),
                "{cap}"
            );
        }
    }
}

#[cfg(all(test, feature = "faer"))]
mod interior_flux_tests {
    use super::*;
    use crate::forcing::tests::two_cell_area;
    use std::cell::RefCell;

    #[test]
    fn an_added_transfer_keeps_the_crest_and_replaces_its_previous_volume() {
        let area = two_cell_area();
        let original = FaceTerm::Interior { conductance: 15.0 };
        let mut terms = std::borrow::Cow::Owned(vec![original; area.mesh.faces.len()]);
        let mut target = [20.0, 20.0];
        let mut added = [0.0];
        let mut transfer = Transfer {
            face: 2,
            cell: 0,
            sign: 1.0,
            toward: 1.0,
            group: 0,
            discharge: 2.0,
            slope: 0.0,
            mode: TransferMode::AddBetweenCells { cells: [0, 1] },
            evaluated: 2.0,
            open_area: 0.0,
            submergence: 0.0,
        };
        let entry = [105.0, 101.0];
        for _ in 0..2 {
            apply_transfers(
                &area.mesh,
                5.0,
                &[transfer],
                &entry,
                &entry,
                &mut terms,
                &mut target,
                &mut added,
            )
            .unwrap();
            assert_eq!(target, [10.0, 30.0]);
        }
        transfer.cell = 1;
        transfer.sign = -1.0;
        transfer.discharge = 1.0;
        apply_transfers(
            &area.mesh,
            5.0,
            &[transfer],
            &entry,
            &entry,
            &mut terms,
            &mut target,
            &mut added,
        )
        .unwrap();
        assert_eq!(target, [25.0, 15.0]);
        assert!(matches!(terms[2], FaceTerm::Interior { conductance: 15.0 }));
    }

    /// A transfer out of cell 0 across face 2 of (stage - 100 ft) squared cfs.
    struct Spill(RefCell<Vec<[f64; 2]>>);

    impl InteriorFlux for Spill {
        fn evaluate(&self, stage: &[f64]) -> Result<Vec<Transfer>, String> {
            self.0.borrow_mut().push([stage[0], stage[1]]);
            let head = stage[0] - 100.0;
            Ok(vec![Transfer {
                face: 2,
                cell: 0,
                sign: 1.0,
                toward: 1.0,
                group: 0,
                discharge: head * head,
                slope: 2.0 * head,
                mode: TransferMode::ReplaceFace,
                evaluated: (head * head) as f32,
                open_area: 0.0,
                submergence: 0.0,
            }])
        }
    }

    #[test]
    fn a_transfer_is_evaluated_once_per_outer_iteration_and_held_with_its_tangent() {
        let area = two_cell_area();
        let spill = Spill(RefCell::default());
        let mut engine = DiffusionWave::new(&area, faer_solver()).unwrap();
        let controls = StepControls {
            seconds: 10.0,
            theta: 1.0,
            stage_tolerance: 1e-4,
            volume_tolerance: 1e-6,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let previous = [101.8, 100.6];
        let terms = [
            FaceTerm::Closed,
            FaceTerm::Closed,
            FaceTerm::Flux {
                discharge: 1.8 * 1.8,
            },
        ];
        let step = engine
            .step_weighted(&previous, &terms, &[0.0; 2], controls, None, Some(&spill))
            .unwrap();
        let calls = spill.0.borrow();
        let outer = engine.diagnostics().outer as usize + 1;
        assert!(outer > 1);
        assert_eq!(calls.len(), outer);
        assert_eq!(calls[0], previous);
        // The accepted discharge is the last evaluation's tangent, and both cells see it.
        let head = calls[outer - 1][0] - 100.0;
        let held = head * head + 2.0 * head * (step.stage[0] - calls[outer - 1][0]);
        assert!((step.discharge[2] - held).abs() < 1e-12);
        let out = 100.0 * (previous[0] - step.stage[0]);
        let into = 100.0 * (step.stage[1] - previous[1]);
        assert!((out - 10.0 * held).abs() < 1e-3, "{out} {held}");
        assert!((into - 10.0 * held).abs() < 1e-3, "{into} {held}");
    }

    /// `Spill` with the gate relaxation, holding the step open below `hold_until`.
    struct Relaxed {
        spill: Spill,
        applied: RefCell<Vec<f64>>,
        hold_until: usize,
    }

    impl InteriorFlux for Relaxed {
        fn evaluate(&self, stage: &[f64]) -> Result<Vec<Transfer>, String> {
            self.spill.evaluate(stage)
        }

        fn relax(
            &self,
            fresh: &mut [Transfer],
            applied: &[Transfer],
            k: usize,
        ) -> Result<bool, String> {
            let tolerance = crate::gate_coupling::FlowTolerance {
                relative: 1.0,
                minimum: 1e9,
            };
            crate::gate_coupling::relax(fresh, applied, k, tolerance)?;
            Ok(k < self.hold_until)
        }

        fn applied(&self, transfers: &[Transfer]) {
            self.applied.borrow_mut().push(transfers[0].discharge);
        }
    }

    #[test]
    fn culvert_transfer_conserves_water_with_or_without_crest_flow() {
        let area = two_cell_area();
        let [a, b] = area.mesh.faces[2].cells;
        let transfer = Transfer {
            face: 2,
            cell: b,
            sign: -1.0,
            toward: 1.0,
            group: 0,
            discharge: 1.5,
            slope: 0.0,
            mode: TransferMode::AddBetweenCells { cells: [a, b] },
            evaluated: 1.5,
            open_area: 0.0,
            submergence: 0.0,
        };
        for discharge in [0.0, 5.0] {
            let face_terms = [
                FaceTerm::Closed,
                FaceTerm::Closed,
                FaceTerm::Flux { discharge },
            ];
            let mut terms = std::borrow::Cow::Borrowed(face_terms.as_slice());
            let mut target = [0.0; 2];
            let mut added = [0.0];
            let stage = [101.0, 102.0];
            for _ in 0..2 {
                apply_transfers(
                    &area.mesh,
                    2.0,
                    &[transfer],
                    &stage,
                    &stage,
                    &mut terms,
                    &mut target,
                    &mut added,
                )
                .unwrap();
                assert_eq!([target[a], target[b]], [3.0, -3.0]);
                assert!(matches!(terms[2], FaceTerm::Flux { discharge: q } if q == discharge));
            }
        }
    }

    #[test]
    fn relaxed_flows_are_applied_and_a_held_step_takes_more_iterations() {
        let area = two_cell_area();
        let gates = Relaxed {
            spill: Spill(RefCell::default()),
            applied: RefCell::default(),
            hold_until: 4,
        };
        let mut engine = DiffusionWave::new(&area, faer_solver()).unwrap();
        let controls = StepControls {
            seconds: 10.0,
            theta: 1.0,
            stage_tolerance: 1e-4,
            volume_tolerance: 1e-6,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let previous = [101.8, 100.6];
        let terms = [
            FaceTerm::Closed,
            FaceTerm::Closed,
            FaceTerm::Flux {
                discharge: 1.8 * 1.8,
            },
        ];
        let step = engine
            .step_weighted(&previous, &terms, &[0.0; 2], controls, None, Some(&gates))
            .unwrap();
        let calls = gates.spill.0.borrow();
        let applied = gates.applied.borrow();
        // Iterations 1 to 3 were held open, so the step has five at least.
        let outer = engine.diagnostics().outer as usize + 1;
        assert!(outer >= 5, "{outer}");
        assert_eq!(applied.len(), calls.len());
        // Entering the second iteration: 0.9 of the new flow and 0.1 of the one before.
        let law = |x: f64| (x - 100.0) * (x - 100.0);
        let second = 0.9 * law(calls[1][0]) + 0.1 * law(calls[0][0]);
        assert!((applied[1] - second).abs() < 1e-5, "{}", applied[1]);
        let last = calls[calls.len() - 1][0];
        let held = applied[applied.len() - 1] + 2.0 * (last - 100.0) * (step.stage[0] - last);
        assert!((step.discharge[2] - held).abs() < 1e-6);
    }

    /// BaldEagle p06 at its first gated steps: HEC-RAS 6.6 reports outer iteration 2 (0-based)
    /// with status 7, no cell and 0 % active, where HEC-RAS 7.0.2 iterates until the gate settles.
    #[test]
    fn under_hecras66_an_empty_local_grid_ends_the_step_while_a_gate_moves() {
        let area = two_cell_area();
        let controls = StepControls {
            seconds: 10.0,
            theta: 1.0,
            // The first iteration moves a cell by more than this, the second by less.
            stage_tolerance: 0.2,
            volume_tolerance: 1e-6,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let previous = [101.8, 100.6];
        let terms = [
            FaceTerm::Closed,
            FaceTerm::Closed,
            FaceTerm::Flux {
                discharge: 1.8 * 1.8,
            },
        ];
        let pressure = [FacePressure {
            factor: 0.0,
            inverse_distance: 0.0,
        }; 3];
        let run = |hecras66: bool| {
            let prepared = PreparedFaces {
                weights: &[0.0; 3],
                outer_stage_weights: &[0.0; 3],
                pressure: &pressure,
            };
            let gates = Relaxed {
                spill: Spill(RefCell::default()),
                applied: RefCell::default(),
                hold_until: 6,
            };
            let mut engine = DiffusionWave::new(&area, faer_solver()).unwrap();
            engine.set_empty_grid_ends_step(hecras66);
            let step = engine
                .step_weighted(
                    &previous,
                    &terms,
                    &[0.0; 2],
                    controls,
                    Some(prepared),
                    Some(&gates),
                )
                .unwrap();
            let applied = gates.applied.borrow().clone();
            (engine.diagnostics(), step, applied)
        };
        let (record, _, applied) = run(false);
        assert!(record.outer >= 6, "{}", record.outer);
        assert_eq!(record.percent_active, 100.0);
        assert_eq!(applied.len(), record.outer as usize + 1);

        let (record, step, applied) = run(true);
        assert_eq!((record.outer, record.status), (2, 7));
        assert_eq!(record.percent_active, 0.0);
        assert_eq!((record.residual, record.correction), ((0.0, -1), (0.0, -1)));
        // The third evaluation is the step's flow; no solve follows it.
        assert_eq!(applied.len(), 3);
        assert!((step.discharge[2] - applied[2]).abs() < 1e-12);
    }
}

#[cfg(all(test, feature = "faer"))]
pub(crate) mod amg_parity_tests {
    use super::*;
    use crate::htab::{FaceMemo, HydraulicTables, Tables};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};

    /// Build a synthetic `nx x ny` rectangular 2D flow area with sloping terrain, an incised
    /// central channel, nonlinear subgrid cell-volume curves (narrow bottom + wide overbank),
    /// and ghost cells on the west (inflow) and east (outflow) boundaries.
    pub(crate) fn synthetic_flow_area(
        nx: usize,
        ny: usize,
        dx: f64,
    ) -> (FlowArea, Vec<usize>, Vec<usize>) {
        let phys = nx * ny;
        // Ghost cells: `ny` on the west boundary (indices phys..phys+ny), `ny` on east.
        let total_cells = phys + 2 * ny;
        let area_cell = (dx * dx) as f32;

        // Corner face-points on an `(nx + 1) x (ny + 1)` lattice.
        let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
        for y in 0..=ny {
            for x in 0..=nx {
                face_points.push([x as f64 * dx, y as f64 * dx]);
            }
        }
        let pt = |x: usize, y: usize| y * (nx + 1) + x;

        let mut min_elev = vec![0.0f32; total_cells];
        for y in 0..ny {
            let cy = (y as f64 + 0.5) / ny as f64;
            for x in 0..nx {
                let cx = (x as f64 + 0.5) / nx as f64;
                // Gentle slope from west (104 ft) to east (100 ft) + incised central channel.
                let slope = 104.0 - 4.0 * cx;
                let bank = if (cy - 0.5).abs() < 0.15 { 0.0 } else { 3.0 };
                min_elev[y * nx + x] = (slope + bank) as f32;
            }
        }
        for y in 0..ny {
            min_elev[phys + y] = min_elev[y * nx];
            min_elev[phys + ny + y] = min_elev[y * nx + (nx - 1)];
        }

        let mut faces = Vec::new();
        let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); total_cells];
        let mut push_face = |c0: usize, c1: usize, p0: usize, p1: usize, normal: [f32; 2]| {
            let idx = faces.len();
            let z = min_elev[c0].max(min_elev[c1]);
            faces.push(Face {
                cells: [c0, c1],
                points: [p0, p1],
                unit_normal: normal,
                length: dx as f32,
                minimum_elevation: z,
            });
            cell_face_lists[c0].push(OrientedFace {
                face: idx,
                orientation: 1,
            });
            cell_face_lists[c1].push(OrientedFace {
                face: idx,
                orientation: -1,
            });
            idx
        };

        // Interior x-faces and y-faces.
        for y in 0..ny {
            for x in 0..(nx - 1) {
                let a = y * nx + x;
                let b = a + 1;
                push_face(a, b, pt(x + 1, y), pt(x + 1, y + 1), [1.0, 0.0]);
            }
        }
        for y in 0..(ny - 1) {
            for x in 0..nx {
                let a = y * nx + x;
                let b = a + nx;
                push_face(a, b, pt(x, y + 1), pt(x + 1, y + 1), [0.0, 1.0]);
            }
        }
        // West and east external boundary faces.
        let mut west_faces = Vec::with_capacity(ny);
        let mut east_faces = Vec::with_capacity(ny);
        for y in 0..ny {
            let cell_w = y * nx;
            let ghost_w = phys + y;
            west_faces.push(push_face(
                cell_w,
                ghost_w,
                pt(0, y),
                pt(0, y + 1),
                [-1.0, 0.0],
            ));
            let cell_e = y * nx + (nx - 1);
            let ghost_e = phys + ny + y;
            east_faces.push(push_face(
                cell_e,
                ghost_e,
                pt(nx, y),
                pt(nx, y + 1),
                [1.0, 0.0],
            ));
        }

        let mut flat_cell_faces = Vec::new();
        let mut cells = Vec::with_capacity(total_cells);
        for (i, list) in cell_face_lists.into_iter().enumerate() {
            let start = flat_cell_faces.len();
            flat_cell_faces.extend(list);
            let end = flat_cell_faces.len();
            let center = if i < phys {
                let x = i % nx;
                let y = i / nx;
                [(x as f64 + 0.5) * dx, (y as f64 + 0.5) * dx]
            } else if i < phys + ny {
                let y = i - phys;
                [-0.5 * dx, (y as f64 + 0.5) * dx]
            } else {
                let y = i - (phys + ny);
                [(nx as f64 + 0.5) * dx, (y as f64 + 0.5) * dx]
            };
            cells.push(Cell {
                center,
                minimum_elevation: min_elev[i],
                surface_area: area_cell,
                faces: start..end,
            });
        }

        // Nonlinear piecewise-linear subgrid cell-volume curves (4 breakpoints: narrow trough -> full cell).
        let mut vol_ranges = Vec::with_capacity(total_cells);
        let mut vol_values = Vec::with_capacity(phys * 4);
        for (i, &z0) in min_elev.iter().enumerate() {
            let start = vol_values.len();
            if i < phys {
                let a = area_cell;
                vol_values.push([z0, 0.0]);
                vol_values.push([z0 + 0.5, 0.15 * a * 0.5]);
                vol_values.push([z0 + 2.0, 0.15 * a * 0.5 + 0.55 * a * 1.5]);
                vol_values.push([z0 + 10.0, 0.15 * a * 0.5 + 0.55 * a * 1.5 + a * 8.0]);
            }
            vol_ranges.push(start..vol_values.len());
        }

        let face_count = faces.len();
        let mesh = Mesh::with_edge_vectors(cells, faces, face_points, phys, flat_cell_faces);
        let tables = HydraulicTables {
            cell_volume: std::sync::Arc::new(Tables::from_owned(vol_ranges, vol_values)),
            face_area: std::sync::Arc::new(Tables::from_owned(vec![0..0; face_count], Vec::new())),
            face_memo: FaceMemo::new(face_count),
        };
        (
            FlowArea::new("Synthetic2D".into(), mesh, tables),
            west_faces,
            east_faces,
        )
    }

    #[test]
    fn worker_threads_do_not_change_a_bit() {
        // 900 cells: above the forced parallel threshold, so four partitions of each loop.
        let (nx, ny) = (30, 30);
        let dx = 50.0;
        let (area, west_faces, east_faces) = synthetic_flow_area(nx, ny, dx);
        let n = area.mesh.physical_cell_count;
        crate::par::force_parallel(true);
        let mut serial = DiffusionWave::new(&area, faer_solver()).unwrap();
        let mut threaded = DiffusionWave::new(&area, faer_solver()).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        threaded.set_workers(Some(Arc::new(pool)));

        let mut stage: Vec<f64> = (0..n)
            .map(|i| f64::from(area.mesh.cells[i].minimum_elevation))
            .collect();
        for y in 13..17 {
            stage[y * nx] += 2.5;
        }
        let controls = StepControls {
            seconds: 15.0,
            theta: 0.8,
            stage_tolerance: 0.005,
            volume_tolerance: 0.005,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        // One interior face carries a prescribed flow, which changes both of its cells.
        let transfer = area
            .mesh
            .faces
            .iter()
            .position(|face| face.cells == [15 * nx + 1, 15 * nx + 2])
            .unwrap();
        for step_index in 0..12 {
            let mut terms = vec![FaceTerm::Closed; area.mesh.faces.len()];
            for (term, face) in terms.iter_mut().zip(&area.mesh.faces) {
                let [a, b] = face.cells;
                if a < n && b < n {
                    let depth = |i: usize| (stage[i] - f64::from(face.minimum_elevation)).max(0.0);
                    let h = 0.5 * (depth(a) + depth(b));
                    if h > 1e-4 {
                        *term = FaceTerm::Interior {
                            conductance: 80.0 * h.powf(5.0 / 3.0) + 1e-3,
                        };
                    }
                }
            }
            terms[transfer] = FaceTerm::Flux { discharge: 7.0 };
            for &face in &west_faces[13..17] {
                terms[face] = FaceTerm::Flux {
                    discharge: -(400.0 + 150.0 * f64::from(step_index)),
                };
            }
            for &face in &east_faces[13..17] {
                let cell = area.mesh.faces[face].cells[0];
                terms[face] = FaceTerm::Stage {
                    conductance: 250.0,
                    elevation: f64::from(area.mesh.cells[cell].minimum_elevation) + 0.5,
                };
            }
            let mut sources = vec![0.0; n];
            if step_index >= 5 {
                for y in 2..6 {
                    for x in 22..26 {
                        sources[y * nx + x] = 80.0;
                    }
                }
            }
            let one = serial.step(&stage, &terms, &sources, controls).unwrap();
            let many = threaded.step(&stage, &terms, &sources, controls).unwrap();
            let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&one.stage), bits(&many.stage), "step {step_index}");
            assert_eq!(bits(&one.discharge), bits(&many.discharge));
            assert_eq!(one.iterations, many.iterations);
            assert_eq!(
                one.maximum_volume_residual.to_bits(),
                many.maximum_volume_residual.to_bits()
            );
            stage = one.stage;
        }
        crate::par::force_parallel(false);
    }

    #[test]
    fn dw_amg_matches_faer_across_wetting_drying_and_partial_grids() {
        // 30x30 = 900 physical cells (> 256 coarsest cutoff => exercises multi-level AMG-FCG),
        // wetting front across initially dry upland + incised channel + stage/flux BCs +
        // ActiveDomain + PartialGrid (< 30% active subgrid).
        let (nx, ny) = (30, 30);
        let dx = 50.0;
        let (area, west_faces, east_faces) = synthetic_flow_area(nx, ny, dx);
        let n = area.mesh.physical_cell_count;
        let face_count = area.mesh.faces.len();

        let mut dw_faer = DiffusionWave::new(&area, faer_solver()).unwrap();
        let mut dw_amg = DiffusionWave::new(&area, amg_solver()).unwrap();
        // Register west channel inlet boundary cells so the 5-hop ActiveDomain stays < 30%.
        let boundary_cells: Vec<usize> = (13..17).map(|y| y * nx).collect();
        dw_faer.set_active_boundary_cells(boundary_cells.clone());
        dw_amg.set_active_boundary_cells(boundary_cells);

        // Start completely dry except a shallow pond at the west channel inlet.
        let mut stage_faer: Vec<f64> = (0..n)
            .map(|i| f64::from(area.mesh.cells[i].minimum_elevation))
            .collect();
        for y in 13..17 {
            let c = y * nx;
            stage_faer[c] += 2.5;
        }
        let mut stage_amg = stage_faer.clone();

        let controls = StepControls {
            seconds: 15.0,
            theta: 1.0,
            stage_tolerance: 0.005,
            volume_tolerance: 0.005,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let mut max_wse_diff = 0.0f64;
        let mut saw_partial = false;
        let mut saw_full = false;

        for step_idx in 0..12 {
            let build_terms = |stage: &[f64]| {
                let mut terms = vec![FaceTerm::Closed; face_count];
                let mut weights = vec![0.0; face_count];
                let mut outer_stage_weights = vec![0.0; face_count];
                let mut pressure = vec![
                    FacePressure {
                        factor: 0.0,
                        inverse_distance: 1.0 / dx,
                    };
                    face_count
                ];
                for (fi, face) in area.mesh.faces.iter().enumerate() {
                    let [a, b] = face.cells;
                    if a < n && b < n {
                        let depth_a = (stage[a] - f64::from(face.minimum_elevation)).max(0.0);
                        let depth_b = (stage[b] - f64::from(face.minimum_elevation)).max(0.0);
                        let h = 0.5 * (depth_a + depth_b);
                        if h > 1e-4 {
                            let k = 80.0 * h.powf(5.0 / 3.0) + 1e-3;
                            terms[fi] = FaceTerm::Interior { conductance: k };
                            weights[fi] = controls.theta * controls.seconds * k;
                            pressure[fi].factor = k * dx;
                        }
                    }
                }
                let inflow_q = 400.0 + 150.0 * (step_idx as f64);
                for &fi in &west_faces[13..17] {
                    terms[fi] = FaceTerm::Flux {
                        discharge: -inflow_q,
                    };
                }
                for &fi in &east_faces[13..17] {
                    let cell = area.mesh.faces[fi].cells[0];
                    let elev = f64::from(area.mesh.cells[cell].minimum_elevation) + 0.5;
                    let k = 250.0;
                    terms[fi] = FaceTerm::Stage {
                        conductance: k,
                        elevation: elev,
                    };
                    weights[fi] = controls.theta * controls.seconds * k;
                    outer_stage_weights[fi] = weights[fi];
                }
                (terms, weights, outer_stage_weights, pressure)
            };

            let mut sources = vec![0.0; n];
            // Later steps add a remote rainfall patch to force full-mesh multi-level AMG solves
            // as well as partial-grid outer corrections!
            if step_idx >= 5 {
                for y in 2..6 {
                    for x in 22..26 {
                        sources[y * nx + x] = 80.0;
                    }
                }
            }

            let (terms_f, w_f, ow_f, p_f) = build_terms(&stage_faer);
            let prep_f = PreparedFaces {
                weights: &w_f,
                outer_stage_weights: &ow_f,
                pressure: &p_f,
            };
            let res_f = dw_faer
                .step_weighted(
                    &stage_faer,
                    &terms_f,
                    &sources,
                    controls,
                    Some(prep_f),
                    None,
                )
                .unwrap();

            let (terms_a, w_a, ow_a, p_a) = build_terms(&stage_amg);
            let prep_a = PreparedFaces {
                weights: &w_a,
                outer_stage_weights: &ow_a,
                pressure: &p_a,
            };
            let res_a = dw_amg
                .step_weighted(&stage_amg, &terms_a, &sources, controls, Some(prep_a), None)
                .unwrap();

            if dw_amg.diagnostics().percent_active < 99.9 {
                saw_partial = true;
            } else {
                saw_full = true;
            }
            for (&zf, &za) in res_f.stage.iter().zip(&res_a.stage) {
                max_wse_diff = max_wse_diff.max((zf - za).abs());
            }
            stage_faer = res_f.stage;
            stage_amg = res_a.stage;
        }

        let wet_cells = stage_amg
            .iter()
            .enumerate()
            .filter(|&(i, &z)| z > f64::from(area.mesh.cells[i].minimum_elevation) + 1e-4)
            .count();
        assert!(
            wet_cells > 30,
            "expected wetting front expansion, got {wet_cells} wet cells"
        );
        assert!(
            saw_partial,
            "expected partial/active subgrid solve to be exercised"
        );
        assert!(
            saw_full,
            "expected full-mesh multi-level AMG solve to be exercised"
        );
        eprintln!(
            "2D DW AMG vs faer (30x30, 12 steps, {wet_cells} wet cells): max |WSE_amg - WSE_faer| = {max_wse_diff:.3e} ft"
        );
        assert!(
            max_wse_diff < 1e-5,
            "2D DW WSE parity diff {max_wse_diff:.3e} ft >= 1e-5 ft (L2 gate 0.01 ft)"
        );
    }

    #[cfg(feature = "faer")]
    #[test]
    fn aspin_collapses_multi_bracket_htab_kinks_to_one_global_solve() {
        let mut area = crate::forcing::tests::two_cell_area();
        area.tables.cell_volume = std::sync::Arc::new(crate::htab::Tables::from_owned(
            vec![0..7, 7..10, 10..10, 10..10],
            vec![
                [100.0, 0.0],
                [101.0, 1024.0],
                [102.0, 1536.0],
                [103.0, 1792.0],
                [104.0, 1920.0],
                [105.0, 1984.0],
                [106.0, 2016.0],
                [100.5, 0.0],
                [101.5, 100.0],
                [102.5, 200.0],
            ],
        ));
        let controls = StepControls {
            seconds: 1.0,
            theta: 1.0,
            stage_tolerance: 1e-6,
            volume_tolerance: 1e-6,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let run = |aspin: bool| {
            let mut engine = DiffusionWave::new(&area, faer_solver()).unwrap();
            engine.aspin_work.set_enabled(aspin);
            engine
                .step(
                    &[100.5, 100.5],
                    &[FaceTerm::Closed; 3],
                    &[1488.0, 0.0],
                    controls,
                )
                .unwrap()
        };
        let base = run(false);
        let collapsed = run(true);
        assert_eq!(base.iterations, 6);
        assert_eq!(collapsed.iterations, 1);
        assert!((collapsed.stage[0] - base.stage[0]).abs() < 1e-12);
        assert!((collapsed.stage[1] - base.stage[1]).abs() < 1e-12);
    }
}

#[cfg(test)]
mod dd6_outer2_skip_tests {
    use super::*;
    use crate::forcing::tests::two_cell_area;
    use fast_unsteady_linalg::skyline::SkylineSolver;

    /// C5 draining-cell guard (Landmine 1): cell 1 starts shallow above its bed (100.6 vs
    /// invert 100.5) and drains into cell 0 (100.2 vs invert 100.0). Linear solve 1 overshoots
    /// cell 1 below its bed (stage < 100.5) while leaving wet cell 0 with ~0 residual. The
    /// masked wet-only residual is < volume_tolerance, but the unmasked residual on draining
    /// cell 1 is ~1.0 ft >> volume_tolerance. DD.6 MUST NOT skip outer iteration 2 and must
    /// match the baseline stage and discharge bit for bit.
    #[test]
    fn dd6_outer2_skip_preserves_draining_cell_c5() {
        let area = two_cell_area();
        let controls = StepControls {
            seconds: 10.0,
            theta: 1.0,
            stage_tolerance: 1e-4,
            volume_tolerance: 1e-4,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let terms = [
            FaceTerm::Closed,
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 100.0 },
        ];
        let previous = [100.2, 100.6];
        let mut base = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        base.set_outer2_skip(Outer2Skip::Off);
        let step_base = base.step(&previous, &terms, &[0.0, 0.0], controls).unwrap();

        let mut skipped = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        skipped.set_outer2_skip(Outer2Skip::VolumeTolerance);
        let step_skip = skipped
            .step(&previous, &terms, &[0.0, 0.0], controls)
            .unwrap();

        // Outer iteration 2 must NOT have been skipped because draining cell 1 still had mass
        // residual after solve 1.
        assert!(
            skipped.diagnostics().outer >= 1,
            "expected draining cell C5 to prevent outer-2 skip, got {:?}",
            skipped.diagnostics()
        );
        assert_eq!(
            step_base
                .stage
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            step_skip
                .stage
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "C5 draining stage must be bitwise identical: base={:?} skip={:?}",
            step_base.stage,
            step_skip.stage
        );
        assert_eq!(
            step_base
                .discharge
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            step_skip
                .discharge
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );
        // Verify cell 1 drained to its bed invert (100.5 ft) and cell 0 rose accordingly.
        assert_eq!(step_skip.stage[1], 100.5);
        assert!(
            step_skip.stage[0] > previous[0] && step_skip.stage[0] < 100.35,
            "unexpected draining stage {:?}",
            step_skip.stage
        );
    }

    /// When outer iteration 1 converges on every cell (unmasked residual < volume_tolerance)
    /// with a large stage move (>= stage_tolerance) and no interior structures, DD.6 skips the
    /// redundant second outer iteration cleanly while preserving the exact solution.
    #[test]
    fn dd6_outer2_skip_skips_redundant_second_outer_when_unmasked_converged() {
        let area = two_cell_area();
        let controls = StepControls {
            seconds: 10.0,
            theta: 1.0,
            stage_tolerance: 1e-4,
            volume_tolerance: 1e-4,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let terms = [
            FaceTerm::Closed,
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 10.0 },
        ];
        let previous = [102.0, 101.0];

        let mut base = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        base.set_outer2_skip(Outer2Skip::Off);
        let step_base = base.step(&previous, &terms, &[0.0, 0.0], controls).unwrap();

        let mut skipped = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        skipped.set_outer2_skip(Outer2Skip::VolumeTolerance);
        let step_skip = skipped
            .step(&previous, &terms, &[0.0, 0.0], controls)
            .unwrap();

        assert!(base.diagnostics().outer >= 1, "{:?}", base.diagnostics());
        assert_eq!(
            skipped.diagnostics().outer,
            0,
            "expected outer iteration 2 to be skipped: {:?}",
            skipped.diagnostics()
        );
        assert!(
            step_skip.iterations <= step_base.iterations,
            "skip={} base={}",
            step_skip.iterations,
            step_base.iterations
        );
        for (&a, &b) in step_base.stage.iter().zip(&step_skip.stage) {
            assert!(
                (a - b).abs() < controls.volume_tolerance,
                "base={a} skip={b}"
            );
        }
        for (&a, &b) in step_base.discharge.iter().zip(&step_skip.discharge) {
            assert!((a - b).abs() < 1e-3, "base={a} skip={b}");
        }
    }
}

#[cfg(test)]
mod strict_volume_and_fenchel_tests {
    use super::*;
    use crate::forcing::tests::two_cell_area;
    use crate::htab::Tables;
    use fast_unsteady_linalg::skyline::SkylineSolver;

    /// Two-cell area whose cell 1 has a narrow 0.001 ft dry-bed subgrid trough (slope 5 ft²)
    /// transitioning to the full 100 ft² cell terrace above 100.501 ft.
    fn subgrid_kink_area() -> FlowArea {
        let mut area = two_cell_area();
        area.tables.cell_volume = std::sync::Arc::new(Tables::from_owned(
            vec![0..3, 3..6, 6..6, 6..6],
            vec![
                [100.0, 0.0],
                [101.0, 100.0],
                [102.0, 200.0],
                [100.5, 0.0],
                [100.501, 0.005],
                [102.5, 199.905],
            ],
        ));
        area
    }

    /// Under `strict_volume`, the pass-0 pre-solve residual on a dry subgrid trough must NOT arm
    /// `accepted_before_correction` and accept the pass-0 overshoot across the kink; default mode
    /// keeps HEC-RAS 7.0.2 native behavior.
    #[test]
    fn strict_volume_rejects_pass0_subgrid_kink_overshoot() {
        let area = subgrid_kink_area();
        let controls = StepControls {
            seconds: 1.0,
            theta: 1.0,
            stage_tolerance: 0.01,
            volume_tolerance: 0.005,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let previous = [100.0, 100.5];
        let terms = [FaceTerm::Closed; 3];
        // Pre-solve residual_area[1] = max(5, 0.1 * 100) = 10 -> 0.04 / 10 = 0.004 < vol_tol (0.005).
        // Pass-0 step dz = 0.04 / 5 = 0.008 < stage_tol (0.01), landing at V = 0.705 ft³ (+0.665 ft³
        // overshoot) with post-solve residual 0.665 / 100 = 0.00665 > vol_tol (0.005).
        let sources = [0.0, 0.04];

        // Default preserves native HEC-RAS 7.0.2 pass-0 overshoot acceptance.
        let mut native = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        let native_step = native.step(&previous, &terms, &sources, controls).unwrap();
        assert_eq!(native_step.iterations, 1);
        assert!(
            (native_step.stage[1] - 100.508).abs() < 1e-4,
            "default should reproduce native pass-0 overshoot: {:?}",
            native_step.stage
        );

        // `strict_volume` must evaluate the post-solve residual on all cells and close the mass
        // balance across the subgrid kink.
        let mut strict = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        strict.set_strict_volume(true);
        let strict_step = strict.step(&previous, &terms, &sources, controls).unwrap();
        let stored_v1 = crate::htab::cell_storage(
            area.tables.cell_volume.curve(1),
            f64::from(area.mesh.cells[1].surface_area),
            strict_step.stage[1],
        )
        .0;
        assert!(
            strict_step.iterations >= 2,
            "strict_volume must not exit on pre-solve pass-0 residual: iters={}",
            strict_step.iterations
        );
        assert!(
            (stored_v1 - 0.04).abs() < 1e-9,
            "strict_volume must close mass balance: V={stored_v1}, expected=0.04, stage={:?}",
            strict_step.stage
        );
        assert!(
            strict_step.maximum_volume_residual < 1e-9,
            "strict_volume post-solve residual too large: {}",
            strict_step.maximum_volume_residual
        );
    }

    /// The Fenchel dual gate must never skip the first solve of a step with nonzero forcing
    /// (G1 would silently discard 100% of gentle inflow on both wet and dry starts), while still
    /// skipping zero-forcing equilibrium steps cleanly.
    #[test]
    fn fenchel_gate_preserves_gentle_inflow_and_skips_zero_equilibrium() {
        let area = two_cell_area();
        let controls = StepControls {
            seconds: 1.0,
            theta: 1.0,
            stage_tolerance: 0.01,
            volume_tolerance: 0.005,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let make_solver = || -> Box<dyn LinearSolver> {
            #[cfg(feature = "faer")]
            {
                faer_solver()
            }
            #[cfg(not(feature = "faer"))]
            {
                Box::new(SkylineSolver::new())
            }
        };
        let wet_terms = if cfg!(feature = "faer") {
            [
                FaceTerm::Closed,
                FaceTerm::Closed,
                FaceTerm::Interior { conductance: 5.0 },
            ]
        } else {
            [FaceTerm::Closed; 3]
        };
        let dry_terms = [FaceTerm::Closed; 3];

        for (label, initial, terms) in [
            ("wet_start", [101.0, 101.0], wet_terms),
            ("dry_start", [100.0, 100.5], dry_terms),
        ] {
            let mut base = DiffusionWave::new(&area, make_solver()).unwrap();
            let mut engine = DiffusionWave::new(&area, make_solver()).unwrap();
            engine.set_fenchel_gate(Some(1.0));
            let mut base_stage = initial;
            let mut stage = initial;
            let s0: f64 = (0..2)
                .map(|c| {
                    crate::htab::cell_storage(
                        area.tables.cell_volume.curve(c),
                        f64::from(area.mesh.cells[c].surface_area),
                        stage[c],
                    )
                    .0
                })
                .sum();
            for _ in 0..20 {
                let b = base
                    .step(&base_stage, &terms, &[0.03, 0.0], controls)
                    .unwrap();
                base_stage = [b.stage[0], b.stage[1]];
                let step = engine.step(&stage, &terms, &[0.03, 0.0], controls).unwrap();
                stage = [step.stage[0], step.stage[1]];
            }
            let s_end: f64 = (0..2)
                .map(|c| {
                    crate::htab::cell_storage(
                        area.tables.cell_volume.curve(c),
                        f64::from(area.mesh.cells[c].surface_area),
                        stage[c],
                    )
                    .0
                })
                .sum();
            let ds = s_end - s0;
            assert!(
                (ds - 0.60).abs() < 1e-9,
                "{label}: fenchel gate dropped inflow: dS={ds}, expected=0.60, stage={stage:?}"
            );
            assert_eq!(
                stage, base_stage,
                "{label}: should match baseline on gentle inflow"
            );
        }

        // Exact zero-forcing equilibrium still takes 0 solves.
        let mut eq = DiffusionWave::new(&area, make_solver()).unwrap();
        eq.set_fenchel_gate(Some(1.0));
        let step = eq
            .step(&[101.0, 101.0], &wet_terms, &[0.0, 0.0], controls)
            .unwrap();
        assert_eq!(step.iterations, 0);
        assert_eq!(step.stage, vec![101.0, 101.0]);
    }

    /// G2 still skips a redundant outer iteration once inner solve(s) have integrated the step,
    /// and does NOT skip when a volume-limited withdrawal (`limits`) must be re-evaluated.
    #[test]
    fn fenchel_gate_g2_skips_redundant_outer_and_respects_volume_limits() {
        let area = two_cell_area();
        let controls = StepControls {
            seconds: 10.0,
            theta: 1.0,
            stage_tolerance: 1e-4,
            volume_tolerance: 1e-4,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let terms = [
            FaceTerm::Closed,
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 10.0 },
        ];
        let previous = [102.0, 101.0];

        let mut base = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        let step_base = base.step(&previous, &terms, &[0.0, 0.0], controls).unwrap();

        let mut gated = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        gated.set_fenchel_gate(Some(1.0));
        let step_gated = gated
            .step(&previous, &terms, &[0.0, 0.0], controls)
            .unwrap();
        assert!(base.diagnostics().outer >= 1);
        assert_eq!(gated.diagnostics().outer, 0);
        assert_eq!(gated.fenchel_counts.g2, 1);
        for (&a, &b) in step_base.stage.iter().zip(&step_gated.stage) {
            assert!((a - b).abs() < controls.volume_tolerance, "{a} vs {b}");
        }

        // With a volume-limited withdrawal (`limits` non-empty), G2 must NOT skip outer 2.
        let stepped = native_iteration_cap_tests::stepped_area();
        let (prev_lim, volume_rate) = ([100.2, 102.0], (100.2 - 100.0) * 1024.0 / 10.0);
        let lim_terms = [
            FaceTerm::Flux {
                discharge: volume_rate,
            },
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 2.0 },
        ];
        let limit = VolumeLimit {
            face: 0,
            cell: 0,
            sign: 1.0,
            wanted: 1.0e6,
            volume_rate,
        };
        let mut base_lim = DiffusionWave::new(&stepped, Box::new(SkylineSolver::new())).unwrap();
        base_lim.set_volume_limits(vec![limit]);
        let out_base = base_lim
            .step(&prev_lim, &lim_terms, &[0.0; 2], controls)
            .unwrap();

        let mut gate_lim = DiffusionWave::new(&stepped, Box::new(SkylineSolver::new())).unwrap();
        gate_lim.set_volume_limits(vec![limit]);
        gate_lim.set_fenchel_gate(Some(1.0));
        let out_gate = gate_lim
            .step(&prev_lim, &lim_terms, &[0.0; 2], controls)
            .unwrap();
        assert_eq!(gate_lim.fenchel_counts.g2, 0);
        assert_eq!(out_gate.stage, out_base.stage);
        assert_eq!(out_gate.discharge, out_base.discharge);
    }

    /// Combining `strict_volume` with `fenchel_gate` must keep G2 closed so strict volume
    /// checking never degrades conservation by skipping outer-iteration polish solves.
    #[test]
    fn strict_volume_closes_fenchel_g2_gate() {
        let area = two_cell_area();
        let controls = StepControls {
            seconds: 10.0,
            theta: 1.0,
            stage_tolerance: 1e-4,
            volume_tolerance: 1e-4,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let terms = [
            FaceTerm::Closed,
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 10.0 },
        ];
        let previous = [102.0, 101.0];

        let mut strict_only = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        strict_only.set_strict_volume(true);
        let out_strict = strict_only
            .step(&previous, &terms, &[0.0, 0.0], controls)
            .unwrap();

        let mut both = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        both.set_strict_volume(true);
        both.set_fenchel_gate(Some(1.0));
        let out_both = both.step(&previous, &terms, &[0.0, 0.0], controls).unwrap();

        assert_eq!(both.fenchel_counts.g2, 0);
        assert_eq!(both.diagnostics().outer, strict_only.diagnostics().outer);
        assert_eq!(out_both.stage, out_strict.stage);
        assert_eq!(out_both.discharge, out_strict.discharge);
    }
}
