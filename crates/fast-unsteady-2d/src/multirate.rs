//! Opt-in conservative multirate diffusion-wave screening engine (`FluxReg-IMR-DW`).
//!
//! A two-rate scheme for 2D subgrid Casulli diffusion-wave flows:
//!
//! - Partition physical cells into a high-Courant **Fast Set** `F` (`C_macro > C_max`), its
//!   **1-ring neighbor buffer** `B`, giving the coupled fine active region `A = F U B`, and the
//!   complementary **Slow Floodplain Set** `S = I \ A`.
//! - Advance `A = F U B` through `M` fine implicit Casulli sub-steps of width `dt = dT / M` against
//!   the frozen stages of `S`, adding up the interface fluxes across `Gamma = partial(A, S)` in a
//!   flux register `R_f = sum_{m=0}^{M-1} dt * Q_f^{(m)}`. A cap keeps a slow border cell of
//!   `partial S` from giving more water than it has.
//! - Advance the slow bulk `S` once over the macro-step `dT`, decoupling `A` and injecting the
//!   register `R_j` into each border cell `j in partial S`. What leaves `A` enters `S`, so the
//!   macro-step keeps the water volume as well as its solves close their balances.
//! - Keep only what was solved. A step counts when every solve meets the volume tolerance in every
//!   row, dry cells included, and the volume balance of the returned stages closes. Otherwise it is
//!   dropped and taken in shorter steps of the whole mesh, and without a solution the run stops.
//! - Keep the coupling stable, which conservation alone does not: the register is explicit in the
//!   frozen slow stage over the whole macro-step. With `X_j = sum dt * c_f` over the sub-steps and
//!   the faces of slow cell `j` in `Gamma`, and `A_j` its wetted area, the limit is `X_j <= 2 A_j`
//!   at every slow cell ([`exchange_capacity`] has the form for `theta < 1`). It is sharp: a channel
//!   between two flood plains diverges just above it. The partition absorbs slow cells above
//!   `X_j = A_j`. A split that still ends past the limit is dropped and retried with those cells in
//!   `A`, then redone as `M` fine steps.
//!
//! Within the limit no macro-step raises the potential energy `sum of the integral of z dV` of a
//! closed basin without sources, if every balance is solved exactly and no slow cell gives more
//! than it holds: on any mesh, for any `M`, partition and nonnegative conductances, which may all
//! change from step to step. This holds for `theta = 1` when the wetted areas grow with the stage.
//! For `theta < 1` it holds for constant wetted areas only: a filling cell with a curved volume
//! table can gain energy without any interface. The limit bounds neither the error of a step nor
//! the distance between two flowing states. It is derived by hand. No proof assistant has checked
//! it or this code.
//!
//! Strictly opt-in (`--allow-unqualified-feature solver.multirate_screening`). When disabled,
//! default regulatory-parity execution is completely untouched.
//!
//! Public mathematical references:
//! - V. Casulli (2009), *Int. J. Numer. Meth. Fluids* 60(4), 391-408.
//! - M. J. Berger & P. Colella (1989), *J. Comput. Phys.* 82(1), 64-84.

use crate::dw::{
    BalanceRow, CoarseSolve, DRAINED_SLOPE_FRACTION, DiffusionWave, FaceTerm, MULTIRATE_ITERATIONS,
    RESIDUAL_AREA_FRACTION, Step, StepControls, WorstResidual, pressure_product, solved_rows,
};
use crate::dw_partial::variable_pattern_solver;
use crate::forcing::FaceForcing;
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use crate::mesh::Mesh;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::collections::VecDeque;

/// Interface exchange above which the partition absorbs a slow cell, as a multiple of
/// [`exchange_capacity`]: up to here, at `theta = 1` and with constant wetted areas, its new stage
/// is a weighted mean of old ones.
const EXCHANGE_SELECT: f64 = 1.0;

/// Exchange above which a finished split step is dropped: the sharp stability limit. The factor
/// of 2 over [`EXCHANGE_SELECT`] is the room for conductances and wetted areas to move in a step.
const EXCHANGE_LIMIT: f64 = 2.0;

/// How often a full-mesh step that does not solve is cut in half before the run stops.
const MAX_HALVINGS: u32 = 6;

/// Rounding in a water balance, as a part of the volumes it adds up.
const BALANCE_ROUNDING: f64 = 1e-12;

/// Explicit unqualified-feature opt-in key for the multirate screening engine.
pub const UNQUALIFIED_MULTIRATE_SCREENING: &str = "solver.multirate_screening";

/// Environment switch (`0` or `1`) enabling the opt-in multirate screening engine when paired
/// with `--allow-unqualified-feature solver.multirate_screening`.
pub const SCREENING_MULTIRATE_ENV: &str = "FAST_UNSTEADY_SCREENING_MULTIRATE";

/// Environment override for the fine-to-coarse sub-step ratio `M >= 1`.
pub const SCREENING_RATIO_ENV: &str = "FAST_UNSTEADY_SCREENING_RATIO";

/// Environment override for the target/cap macro step width in seconds (`> 0`).
pub const SCREENING_MACRO_DT_ENV: &str = "FAST_UNSTEADY_SCREENING_MACRO_DT";

/// Environment override for the Courant threshold multiplier (`> 0`, default `1.0`).
pub const SCREENING_COURANT_SCALE_ENV: &str = "FAST_UNSTEADY_SCREENING_COURANT_SCALE";

/// Environment override for the coupled buffer ring depth (`>= 1`, default `1`).
pub const SCREENING_BUFFER_RINGS_ENV: &str = "FAST_UNSTEADY_SCREENING_BUFFER_RINGS";

/// Configuration for the opt-in `FluxReg-IMR-DW` multirate screening engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreeningConfig {
    /// Sub-stepping ratio `M = dT / dt_fine` (`1` runs the default solver).
    pub ratio: usize,
    /// Optional explicit macro step cap/target in seconds.
    pub macro_dt_seconds: Option<f64>,
    /// Multiplier on the plan's `Max Courant` when selecting the fast set `F` (default `1.0`).
    pub courant_scale: f64,
    /// Number of neighbor rings in buffer `B` around `F` (default `1`).
    pub buffer_rings: u8,
    /// Maximum fraction of physical cells allowed in `A = F U B` before falling back to `M`
    /// standard full-mesh fine steps (default `0.45`).
    pub max_fast_fraction: f64,
}

impl Default for ScreeningConfig {
    fn default() -> Self {
        Self {
            ratio: 4,
            macro_dt_seconds: None,
            courant_scale: 1.0,
            buffer_rings: 1,
            max_fast_fraction: 0.45,
        }
    }
}

/// Alias of [`SCREENING_MULTIRATE_ENV`] named for the engine (`0` or `1`, default `0`). Either
/// switch turns screening on; both still need the unqualified-feature opt-in.
pub const FLUXREG_IMR_ENV: &str = "FAST_UNSTEADY_2D_FLUXREG_IMR";

/// Whether `FAST_UNSTEADY_SCREENING_MULTIRATE` or `FAST_UNSTEADY_2D_FLUXREG_IMR` is set to `1`.
pub fn screening_multirate_from_env() -> Result<bool, String> {
    Ok(crate::env_switch(SCREENING_MULTIRATE_ENV)? | crate::env_switch(FLUXREG_IMR_ENV)?)
}

/// Parse screening multirate settings from optional CLI flags and environment variables.
///
/// Returns `Ok(None)` when neither CLI flags nor `FAST_UNSTEADY_SCREENING_MULTIRATE=1`
/// request screening mode.
pub fn screening_config_from_env(
    cli_ratio: Option<usize>,
    cli_macro_dt: Option<f64>,
) -> Result<Option<ScreeningConfig>, String> {
    let env_on = screening_multirate_from_env()?;
    let env_ratio = parse_env_usize(SCREENING_RATIO_ENV, 1)?;
    let env_macro_dt = parse_env_pos_f64(SCREENING_MACRO_DT_ENV)?;
    let env_c_scale = parse_env_pos_f64(SCREENING_COURANT_SCALE_ENV)?;
    let env_rings = parse_env_usize(SCREENING_BUFFER_RINGS_ENV, 1)?;

    if !env_on && cli_ratio.is_none() && cli_macro_dt.is_none() {
        return Ok(None);
    }

    let defaults = ScreeningConfig::default();
    let ratio = cli_ratio.or(env_ratio).unwrap_or(defaults.ratio);
    if ratio == 0 {
        return Err("screening ratio M must be at least 1".into());
    }
    let macro_dt_seconds = cli_macro_dt.or(env_macro_dt);
    if let Some(dt) = macro_dt_seconds
        && (!dt.is_finite() || dt <= 0.0)
    {
        return Err("screening macro time step must be finite and positive".into());
    }
    let courant_scale = env_c_scale.unwrap_or(defaults.courant_scale);
    let buffer_rings = match env_rings {
        Some(r) => {
            u8::try_from(r).map_err(|_| format!("{SCREENING_BUFFER_RINGS_ENV} too large"))?
        }
        None => defaults.buffer_rings,
    };

    Ok(Some(ScreeningConfig {
        ratio,
        macro_dt_seconds,
        courant_scale,
        buffer_rings,
        max_fast_fraction: defaults.max_fast_fraction,
    }))
}

fn parse_env_usize(name: &str, min: usize) -> Result<Option<usize>, String> {
    let Some(raw) = std::env::var_os(name) else {
        return Ok(None);
    };
    let text = raw
        .to_str()
        .ok_or_else(|| format!("{name} must be valid UTF-8"))?
        .trim();
    if text.is_empty() {
        return Ok(None);
    }
    let value: usize = text
        .parse()
        .map_err(|_| format!("{name}={text:?} must be an integer >= {min}"))?;
    if value < min {
        return Err(format!("{name}={text:?} must be an integer >= {min}"));
    }
    Ok(Some(value))
}

fn parse_env_pos_f64(name: &str) -> Result<Option<f64>, String> {
    let Some(raw) = std::env::var_os(name) else {
        return Ok(None);
    };
    let text = raw
        .to_str()
        .ok_or_else(|| format!("{name} must be valid UTF-8"))?
        .trim();
    if text.is_empty() {
        return Ok(None);
    }
    let value: f64 = text
        .parse()
        .map_err(|_| format!("{name}={text:?} must be a finite positive number"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("{name}={text:?} must be a finite positive number"));
    }
    Ok(Some(value))
}

/// Telemetry collected across a multirate screening run.
#[derive(Debug, Clone, Default)]
pub struct MultirateStats {
    pub ratio: usize,
    pub total_cells: usize,
    pub macro_steps: usize,
    pub multirate_split_steps: usize,
    pub coarse_only_steps: usize,
    pub fine_fallback_steps: usize,
    pub total_fine_substeps: usize,
    pub sum_fast_cells: u64,
    pub sum_buffer_cells: u64,
    pub sum_active_cells: u64,
    pub max_active_cells: usize,
    pub fine_symbolic_rebuilds: usize,
    pub fine_symbolic_reuses: usize,
    pub positivity_caps_applied: u64,
    /// Slow cells the interface guard moved into `A`, summed over the split steps.
    pub sum_absorbed_cells: u64,
    /// Fine fallback steps caused by the guard rather than by the size of `F U B`.
    pub interface_fallback_steps: usize,
    /// Splits dropped because an interface passed the stability limit or took more water than its
    /// slow cell held. The macro-step is then tried again with more cells in `A`, or taken in fine
    /// steps.
    pub interface_retries: usize,
    /// The part of `interface_retries` that only the end stages called for, after the coarse solve.
    pub late_interface_retries: usize,
    /// Macro-steps, split or whole, dropped because a solve missed its tolerance in some row or the
    /// water balance did not close. They are taken in fine steps instead.
    pub unsolved_macro_steps: usize,
    /// Full-mesh steps dropped for the same reasons and taken again as two halves.
    pub halved_steps: usize,
    /// Why the first of these steps was dropped.
    pub first_unsolved: Option<String>,
    /// The worst row of all accepted solves. Like the fields below, not measured for ratio 1, which
    /// is the default solver.
    pub worst_residual: WorstResidual,
    /// Largest volume error (ft^3) of an accepted step: the water its cells gained beyond the
    /// sources and the net boundary inflow.
    pub max_volume_error_ft3: f64,
    /// The volume errors of all accepted steps added up, with their signs (ft^3).
    pub net_volume_error_ft3: f64,
    /// Matrix rows factored, for dropped attempts too.
    pub factored_rows: u64,
    /// The part of `factored_rows` spent on dropped attempts.
    pub dropped_rows: u64,
    /// Matrix rows solved with a factor kept from an earlier iteration.
    pub back_solved_rows: u64,
}

impl MultirateStats {
    fn count_rows(&mut self, solve: &CoarseSolve) {
        self.factored_rows += solve.factored_rows;
        self.back_solved_rows += solve.back_solved_rows;
    }

    /// Count an attempt that is not kept and the rows it factored since `before`.
    fn drop_rows(&mut self, before: u64) {
        self.dropped_rows += self.factored_rows - before;
    }

    fn accept(&mut self, worst: WorstResidual, volume_error: f64) {
        self.worst_residual.include(worst);
        self.max_volume_error_ft3 = self.max_volume_error_ft3.max(volume_error.abs());
        self.net_volume_error_ft3 += volume_error;
    }

    /// Mean fraction of physical cells that took fine steps across all macro-steps: `A` in a split,
    /// every cell in a fine fallback step and none in a coarse one.
    pub fn mean_active_fraction(&self) -> f64 {
        if self.macro_steps == 0 || self.total_cells == 0 {
            return 0.0;
        }
        self.sum_active_cells as f64 / (self.macro_steps as f64 * self.total_cells as f64)
    }

    /// Peak fraction of physical cells that took fine steps on any macro-step.
    pub fn max_active_fraction(&self) -> f64 {
        if self.total_cells == 0 {
            return 0.0;
        }
        self.max_active_cells as f64 / self.total_cells as f64
    }

    /// Format a compact single-line telemetry summary for stderr logs.
    pub fn summary_line(&self) -> String {
        format!(
            "multirate-screening ratio={} macro_steps={} split={} coarse_only={} fallback={} \
             fine_substeps={} active_frac_mean={:.4}% active_frac_max={:.4}% \
             max_active_cells={}/{} fine_sym_rebuilds={} fine_sym_reuses={} positivity_caps={} \
             absorbed_cells={} interface_fallback={} interface_retries={} late_retries={} \
             unsolved={} halved={} worst_residual_ft={:.3e} worst_residual_ft3={:.3e} \
             max_volume_error_ft3={:.3e} net_volume_error_ft3={:.3e} factored_rows={} \
             dropped_rows={} back_solved_rows={}",
            self.ratio,
            self.macro_steps,
            self.multirate_split_steps,
            self.coarse_only_steps,
            self.fine_fallback_steps,
            self.total_fine_substeps,
            100.0 * self.mean_active_fraction(),
            100.0 * self.max_active_fraction(),
            self.max_active_cells,
            self.total_cells,
            self.fine_symbolic_rebuilds,
            self.fine_symbolic_reuses,
            self.positivity_caps_applied,
            self.sum_absorbed_cells,
            self.interface_fallback_steps,
            self.interface_retries,
            self.late_interface_retries,
            self.unsolved_macro_steps,
            self.halved_steps,
            self.worst_residual.depth_ft,
            self.worst_residual.volume_ft3,
            self.max_volume_error_ft3,
            self.net_volume_error_ft3,
            self.factored_rows,
            self.dropped_rows,
            self.back_solved_rows,
        )
    }
}

/// One interior interface face `f in Gamma = partial(A, S)` connecting an active cell `a in A`
/// and a slow cell `b in S`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct InterfaceFace {
    /// Mesh face index.
    pub face: usize,
    /// Physical cell index in `A = F U B`.
    pub fine_cell: usize,
    /// Local row/column index (`0..|A|`) of `fine_cell`.
    pub fine_local: usize,
    /// Physical cell index in `S = I \ A`.
    pub slow_cell: usize,
    /// Slot (`0..|partial S|`) of `slow_cell` in `slow_border_cells`.
    pub slow_slot: usize,
    /// `+1` when `mesh.faces[face].cells[0] == fine_cell` (face normal points `A -> S`),
    /// `-1` when `mesh.faces[face].cells[1] == fine_cell` (face normal points `S -> A`).
    pub orientation: f64,
}

/// Partition of physical cells into `A = F U B` and `S = I \ A`.
pub(crate) struct Partition {
    pub fast_count: usize,
    pub buffer_count: usize,
    /// Slow cells the interface guard added to `A`.
    pub absorbed_count: usize,
    /// Sorted physical cell indices in `A = F U B`.
    pub active_cells: Vec<usize>,
    /// Physical-cell membership bitmap (`true` for `A = F U B`, `false` for `S`).
    pub is_active: Vec<bool>,
    /// Fast-set (`F` only) membership bitmap for hysteresis on the next macro-step.
    pub is_fast: Vec<bool>,
    /// Map from physical cell to local index in `0..|A|`, or `usize::MAX` for cells in `S`.
    pub local_index: Vec<usize>,
    /// Interior faces with both endpoints in `A`.
    pub interior_faces: Vec<usize>,
    /// Cut faces between `A` and `S`.
    pub interface_faces: Vec<InterfaceFace>,
    /// Deduplicated slow border cells `partial S` adjacent to `interface_faces`.
    pub slow_border_cells: Vec<usize>,
    /// External boundary faces touching a cell in `A`.
    pub boundary_faces: Vec<usize>,
    /// Concatenation `interior_faces ++ interface_faces ++ boundary_faces` for subset forcing.
    pub eval_faces: Vec<usize>,
    /// Deduplicated faces whose normal gradients are read by `eval_faces`'s tangent stencils.
    pub grad_faces: Vec<usize>,
}

pub(crate) enum PartitionKind {
    /// No face exceeds the coarse Courant threshold: run one coarse full-mesh step.
    Empty,
    /// Active region `A` exceeds `max_fast_fraction`: fall back to `M` fine steps. `stiff` when
    /// the interface guard, not `F U B`, took it over.
    TooLarge { stiff: bool },
    /// Non-empty compact active region `A = F U B` ready for `FluxReg-IMR-DW`.
    Split(Box<Partition>),
}

/// The physical cells sharing a face with `cell`.
fn neighbors(mesh: &Mesh, cell: usize) -> impl Iterator<Item = usize> + '_ {
    mesh.cell_faces(cell).iter().filter_map(move |entry| {
        let [a, b] = mesh.faces[entry.face].cells;
        let other = if a == cell { b } else { a };
        (other < mesh.physical_cell_count).then_some(other)
    })
}

/// The exchange `X = dT * sum c_f` (ft^2) of slow cell `cell` over its faces with active cells at
/// the start-of-step conductances, and its capacity `A / (1 + (1 - theta)^2 Y / A)`. `A` is the
/// wetted area at the first of `stages`, or the mean over the way down when the second is lower.
/// `Y` is the sum over the cell's other faces, which the coarse step weights by `theta >= 1/2`.
/// It is read from `terms`: at a stage boundary, a later outer iteration of the coarse solve can
/// use another weight.
fn exchange_capacity(
    area: &FlowArea,
    terms: &[FaceTerm],
    is_active: impl Fn(usize) -> bool,
    cell: usize,
    stages: [f64; 2],
    macro_dt: f64,
    theta: f64,
) -> (f64, f64) {
    let mesh = &area.mesh;
    let (mut interface, mut other) = (0.0, 0.0);
    for entry in mesh.cell_faces(cell) {
        if let FaceTerm::Interior { conductance } | FaceTerm::Stage { conductance, .. } =
            terms[entry.face]
            && conductance > 0.0
        {
            let [a, b] = mesh.faces[entry.face].cells;
            let across = if a == cell { b } else { a };
            if across < mesh.physical_cell_count && is_active(across) {
                interface += macro_dt * conductance;
            } else {
                other += macro_dt * conductance;
            }
        }
    }
    let storage = |stage| {
        let curve = area.tables.cell_volume.curve(cell);
        cell_storage(curve, f64::from(mesh.cells[cell].surface_area), stage)
    };
    let [from, to] = stages;
    let (volume, mut wetted) = storage(from);
    if to < from {
        // The area only shrinks on the way down, so its end value bounds the mean from below.
        // That keeps rounding in the volume difference of a tiny fall out of the bound.
        let (left, lowest) = storage(to);
        wetted = lowest.max((volume - left) / (from - to));
    }
    let explicit = (1.0 - theta).powi(2) * other;
    let capacity = if wetted > 0.0 {
        wetted * (wetted / (wetted + explicit))
    } else {
        0.0
    };
    (interface, capacity)
}

/// Partition the mesh into Fast Set `F`, 1-ring buffer `B`, coupled fine active set `A = F U B`,
/// and slow bulk `S = I \ A` from per-face macro-step Courant estimates. `A` also takes every
/// slow cell whose exchange with it is above [`EXCHANGE_SELECT`] (see [`exchange_capacity`]), and
/// `stiff_cells`, for which a split of this macro-step was dropped.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_partition(
    area: &FlowArea,
    forcing: &FaceForcing<'_>,
    previous: &Step,
    theta: f64,
    macro_dt: f64,
    courant_scale: f64,
    c_threshold: f64,
    prev_fast: &[bool],
    buffer_rings: u8,
    max_active: usize,
    stiff_cells: &[usize],
) -> PartitionKind {
    let mesh = &area.mesh;
    let previous_discharge = &previous.discharge;
    let n = mesh.physical_cell_count;
    let mut levels = vec![u8::MAX; n];
    let mut queue = VecDeque::new();
    let mut fast_count = 0_usize;
    let hyst_threshold = 0.5 * c_threshold;
    let gradients = forcing.gradients();

    for (face_idx, (&q, geom)) in previous_discharge.iter().zip(&mesh.faces).enumerate() {
        let vel = forcing.velocity(face_idx, q).abs();
        if vel == 0.0 {
            continue;
        }
        let c_macro = vel * macro_dt * gradients[face_idx].inverse_distance * courant_scale;
        let [a, b] = geom.cells;
        let was_fast = (a < n && prev_fast.get(a).copied().unwrap_or(false))
            || (b < n && prev_fast.get(b).copied().unwrap_or(false));
        let trigger = c_macro > c_threshold || (was_fast && c_macro > hyst_threshold);
        if trigger {
            for cell in [a, b] {
                if cell < n && levels[cell] == u8::MAX {
                    levels[cell] = 0;
                    queue.push_back(cell);
                    fast_count += 1;
                }
            }
        }
    }

    if fast_count == 0 {
        return PartitionKind::Empty;
    }
    if fast_count > max_active {
        return PartitionKind::TooLarge { stiff: false };
    }

    let mut active_count = fast_count;
    while let Some(cell) = queue.pop_front() {
        let level = levels[cell];
        if level >= buffer_rings {
            continue;
        }
        for entry in mesh.cell_faces(cell) {
            let [a, b] = mesh.faces[entry.face].cells;
            let other = if a == cell { b } else { a };
            if other < n && levels[other] == u8::MAX {
                levels[other] = level + 1;
                queue.push_back(other);
                active_count += 1;
                if active_count > max_active {
                    return PartitionKind::TooLarge { stiff: false };
                }
            }
        }
    }
    let buffer_count = active_count - fast_count;

    // Absorb the slow cells with a stiff interface. Absorbing a cell only raises the exchange of
    // its slow neighbors, so those are checked again.
    let terms = forcing.terms();
    for &cell in stiff_cells {
        active_count += usize::from(levels[cell] == u8::MAX);
        levels[cell] = levels[cell].min(1);
    }
    let mut border: Vec<usize> = (0..n)
        .filter(|&cell| levels[cell] != u8::MAX)
        .flat_map(|cell| neighbors(mesh, cell))
        .collect();
    while active_count <= max_active
        && let Some(cell) = border.pop()
    {
        if levels[cell] != u8::MAX {
            continue;
        }
        let active = |other: usize| levels[other] != u8::MAX;
        let stages = [previous.stage[cell]; 2];
        let (exchange, capacity) =
            exchange_capacity(area, terms, active, cell, stages, macro_dt, theta);
        if exchange <= EXCHANGE_SELECT * capacity {
            continue;
        }
        levels[cell] = 1;
        active_count += 1;
        border.extend(neighbors(mesh, cell));
    }
    if active_count > max_active {
        return PartitionKind::TooLarge { stiff: true };
    }
    let absorbed_count = active_count - fast_count - buffer_count;

    let mut active_cells = Vec::with_capacity(active_count);
    let mut is_active = vec![false; n];
    let mut is_fast = vec![false; n];
    let mut local_index = vec![usize::MAX; n];
    for (cell, &lvl) in levels.iter().enumerate() {
        if lvl != u8::MAX {
            local_index[cell] = active_cells.len();
            active_cells.push(cell);
            is_active[cell] = true;
            if lvl == 0 {
                is_fast[cell] = true;
            }
        }
    }

    // Collect interior A x A, interface Gamma = A x S, and external boundary faces touching A.
    let mut interior_faces = Vec::with_capacity(active_count * 3);
    let mut interface_faces = Vec::new();
    let mut boundary_faces = Vec::new();
    let mut slow_slot_map: Vec<(usize, usize)> = Vec::new();

    // Visit only faces incident to cells in A (O(|A|), never scans all mesh faces).
    let mut seen_face = Vec::with_capacity(active_count * 5);
    for &cell in &active_cells {
        for entry in mesh.cell_faces(cell) {
            seen_face.push(entry.face);
        }
    }
    seen_face.sort_unstable();
    seen_face.dedup();

    for face in seen_face {
        let [a, b] = mesh.faces[face].cells;
        match (a < n, b < n) {
            (true, true) => {
                let la = local_index[a];
                let lb = local_index[b];
                match (la != usize::MAX, lb != usize::MAX) {
                    (true, true) => interior_faces.push(face),
                    (true, false) => {
                        slow_slot_map.push((b, 0));
                        interface_faces.push(InterfaceFace {
                            face,
                            fine_cell: a,
                            fine_local: la,
                            slow_cell: b,
                            slow_slot: 0,
                            orientation: 1.0,
                        });
                    }
                    (false, true) => {
                        slow_slot_map.push((a, 0));
                        interface_faces.push(InterfaceFace {
                            face,
                            fine_cell: b,
                            fine_local: lb,
                            slow_cell: a,
                            slow_slot: 0,
                            orientation: -1.0,
                        });
                    }
                    (false, false) => {}
                }
            }
            (true, false) if local_index[a] != usize::MAX => boundary_faces.push(face),
            (false, true) if local_index[b] != usize::MAX => boundary_faces.push(face),
            _ => {}
        }
    }

    slow_slot_map.sort_unstable_by_key(|&(cell, _)| cell);
    slow_slot_map.dedup_by_key(|entry| entry.0);
    let slow_border_cells: Vec<usize> = slow_slot_map.iter().map(|&(cell, _)| cell).collect();
    for iface in &mut interface_faces {
        iface.slow_slot = slow_border_cells
            .binary_search(&iface.slow_cell)
            .expect("slow border cell present");
    }

    let mut eval_faces =
        Vec::with_capacity(interior_faces.len() + interface_faces.len() + boundary_faces.len());
    eval_faces.extend_from_slice(&interior_faces);
    eval_faces.extend(interface_faces.iter().map(|f| f.face));
    eval_faces.extend_from_slice(&boundary_faces);

    // Gradient stencil faces: `eval_faces` plus every tangent neighbor of an `eval_face`.
    let mut grad_faces = Vec::with_capacity(eval_faces.len() * 4);
    for &face in &eval_faces {
        grad_faces.push(face);
        for (neighbor, _) in gradients.tangent(face) {
            grad_faces.push(neighbor);
        }
    }
    grad_faces.sort_unstable();
    grad_faces.dedup();

    PartitionKind::Split(Box::new(Partition {
        fast_count,
        buffer_count,
        absorbed_count,
        active_cells,
        is_active,
        is_fast,
        local_index,
        interior_faces,
        interface_faces,
        slow_border_cells,
        boundary_faces,
        eval_faces,
        grad_faces,
    }))
}

/// Cached compact SPD solver on the fine+buffer subdomain `A = F U B`.
struct FineSubdomainSolver {
    active_cells: Vec<usize>,
    matrix: CsrMatrix,
    /// Index in `matrix.values` for each face in `partition.interior_faces`.
    interior_slots: Vec<usize>,
    solver: Box<dyn LinearSolver>,
}

impl FineSubdomainSolver {
    fn build(mesh: &Mesh, partition: &Partition, backend: &str) -> Result<Self, String> {
        let len = partition.active_cells.len();
        let mut row_ptr = Vec::with_capacity(len + 1);
        row_ptr.push(0);
        let mut col_idx = Vec::with_capacity(len + partition.interior_faces.len());
        let mut face_slot_pairs: Vec<(usize, usize)> =
            Vec::with_capacity(partition.interior_faces.len());
        let mut cols: Vec<(usize, usize)> = Vec::new();

        for (local_row, &cell) in partition.active_cells.iter().enumerate() {
            col_idx.push(local_row);
            cols.clear();
            for entry in mesh.cell_faces(cell) {
                let [a, b] = mesh.faces[entry.face].cells;
                let other = if a == cell { b } else { a };
                if other < mesh.physical_cell_count {
                    let other_local = partition.local_index[other];
                    if other_local != usize::MAX && other_local > local_row {
                        cols.push((other_local, entry.face));
                    }
                }
            }
            cols.sort_unstable();
            for &(other_local, face) in &cols {
                if col_idx.last() != Some(&other_local) {
                    col_idx.push(other_local);
                }
                face_slot_pairs.push((face, col_idx.len() - 1));
            }
            row_ptr.push(col_idx.len());
        }

        face_slot_pairs.sort_unstable_by_key(|&(face, _)| face);
        let mut interior_slots = Vec::with_capacity(partition.interior_faces.len());
        for &face in &partition.interior_faces {
            let pos = face_slot_pairs
                .binary_search_by_key(&face, |&(f, _)| f)
                .map_err(|_| format!("fine subdomain missing interior face {face}"))?;
            interior_slots.push(face_slot_pairs[pos].1);
        }

        let pattern = CsrPattern {
            n: len,
            row_ptr,
            col_idx,
        };
        let mut solver = variable_pattern_solver(backend)
            .ok_or_else(|| format!("multirate fine solver unavailable for backend {backend:?}"))?;
        solver.analyze(&pattern).map_err(|e| e.to_string())?;
        let matrix = CsrMatrix {
            values: vec![0.0; pattern.nnz()],
            pattern,
        };
        Ok(Self {
            active_cells: partition.active_cells.clone(),
            matrix,
            interior_slots,
            solver,
        })
    }
}

/// External boundary volumes (ft^3) for `VolumeTally` after a multirate macro-step. Each boundary
/// face and solve counts by its own direction, so a flow that turns within the macro-step shows up
/// on both sides.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MacroBoundaryVolume {
    pub inflow_ft3: f64,
    pub outflow_ft3: f64,
}

impl MacroBoundaryVolume {
    fn cross(&mut self, outward: f64) {
        if outward > 0.0 {
            self.outflow_ft3 += outward;
        } else {
            self.inflow_ft3 -= outward;
        }
    }
}

/// Result of one multirate macro-step on a 2D area.
pub(crate) struct MacroStepResult {
    pub state: Step,
    /// Maximum fine-step Courant number (scaled to `fine_dt = macro_dt / substeps`) and face.
    pub fine_courant: (f64, Option<usize>),
    /// Boundary inflow and outflow over the macro-step, as the solves applied them.
    pub boundary_volume: MacroBoundaryVolume,
}

/// Why an attempt at a macro-step was dropped. Nothing of it is kept.
#[derive(Debug)]
pub(crate) enum Dropped {
    /// These slow border cells passed [`EXCHANGE_LIMIT`] or gave more water than they held.
    Interface(Vec<usize>),
    /// A solve missed its tolerance in some row, or the water balance did not close.
    Unsolved(String),
}

/// The volume error (ft^3) of a step: the water its cells gained beyond the sources and what came
/// in through the boundary, of which `outward` left on balance. More than `allowed` and rounding is
/// water from nowhere, whatever the residuals say, for instance from raising a stage to its bed.
fn volume_error(
    area: &FlowArea,
    [start, end]: [&[f64]; 2],
    source_rates: &[f64],
    seconds: f64,
    outward: f64,
    allowed: f64,
) -> Result<f64, String> {
    let (mut error, mut gross) = (outward, outward.abs());
    for (cell, (&from, &to)) in start.iter().zip(end).enumerate() {
        let curve = area.tables.cell_volume.curve(cell);
        let surface = f64::from(area.mesh.cells[cell].surface_area);
        let [before, after] = [from, to].map(|stage| cell_storage(curve, surface, stage).0);
        let source = seconds * source_rates[cell];
        error += (after - before) - source;
        gross += before + after + source.abs();
    }
    if error.abs() <= allowed + BALANCE_ROUNDING * gross {
        Ok(error)
    } else {
        Err(format!(
            "the water balance is off by {error} ft^3, where the solves allow {allowed} ft^3"
        ))
    }
}

/// Reusable workspace for `FluxReg-IMR-DW` on one 2D flow area.
pub(crate) struct MultirateWorkspace {
    cached_fine: Option<FineSubdomainSolver>,
    prev_fast: Vec<bool>,
    /// Per mesh face: `Some((line_index, face_offset_in_line))` if it lies on an external BC.
    boundary_lookup: Vec<Option<(usize, usize)>>,
    grad_overlay: Vec<f64>,
    pub stats: MultirateStats,
}

impl MultirateWorkspace {
    pub(crate) fn new(area: &FlowArea, forcing: &FaceForcing<'_>, ratio: usize) -> Self {
        let mesh = &area.mesh;
        let mut boundary_lookup = vec![None; mesh.faces.len()];
        for (line_idx, line) in forcing.boundaries().iter().enumerate() {
            for (pos, face) in line.faces.iter().enumerate() {
                boundary_lookup[face.index] = Some((line_idx, pos));
            }
        }
        Self {
            cached_fine: None,
            prev_fast: vec![false; mesh.physical_cell_count],
            boundary_lookup,
            grad_overlay: Vec::new(),
            stats: MultirateStats {
                ratio,
                total_cells: mesh.physical_cell_count,
                ..MultirateStats::default()
            },
        }
    }

    /// Execute one conservative `FluxReg-IMR-DW` macro-step `[t_start, t_end]` of width
    /// `macro_dt` subdivided into `substeps` fine steps on `A = F U B`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_macro(
        &mut self,
        area: &FlowArea,
        engine: &mut DiffusionWave<'_>,
        forcing: &mut FaceForcing<'_>,
        previous: &Step,
        source_rates: &[f64],
        t_start: f64,
        t_end: f64,
        macro_dt: f64,
        substeps: usize,
        controls: StepControls,
        max_courant: f64,
        courant_scale: f64,
        book_withdrawals: bool,
        config: ScreeningConfig,
    ) -> Result<MacroStepResult, String> {
        let _p = crate::prof::phase("dw.multirate_macro");
        let mesh = &area.mesh;
        let n = mesh.physical_cell_count;
        self.stats.macro_steps += 1;

        let macro_controls = StepControls {
            seconds: macro_dt,
            ..controls
        };

        // Ratio 1 is the default solver, bit for bit.
        if substeps <= 1 && config.ratio <= 1 {
            self.stats.coarse_only_steps += 1;
            self.prev_fast.fill(false);
            forcing.update_with_ramp(
                &previous.stage,
                t_end,
                1.0,
                None,
                macro_controls.theta * macro_dt,
                &[],
            )?;
            forcing.limit_withdrawals(&previous.discharge, macro_dt);
            let (terms, prepared) = forcing.prepared_terms();
            let state = engine.step_weighted(
                &previous.stage,
                terms,
                source_rates,
                macro_controls,
                Some(prepared),
                None,
            )?;
            let fine_courant = forcing.visit_face_courants(
                macro_dt,
                &state.discharge,
                None,
                courant_scale,
                |_, _| {},
            );
            let boundary_volume = standard_boundary_volume(
                forcing,
                previous,
                &state,
                t_end,
                macro_controls,
                book_withdrawals,
            );
            return Ok(MacroStepResult {
                state,
                fine_courant,
                boundary_volume,
            });
        }
        // A macro-step cut to one fine step, at an output time or where the steps are long.
        if substeps <= 1 {
            self.stats.coarse_only_steps += 1;
            self.prev_fast.fill(false);
            return self.run_full_steps(
                area,
                engine,
                forcing,
                previous,
                source_rates,
                [t_start, t_end],
                1,
                macro_controls,
                courant_scale,
                book_withdrawals,
            );
        }

        // Evaluate start-of-macro-step forcing once for the full mesh.
        forcing.update_with_ramp(
            &previous.stage,
            t_end,
            1.0,
            None,
            macro_controls.theta * macro_dt,
            &[],
        )?;
        forcing.limit_withdrawals(&previous.discharge, macro_dt);

        let c_threshold = max_courant * config.courant_scale;
        let max_active = ((n as f64) * config.max_fast_fraction).floor() as usize;
        let fine_dt = macro_dt / (substeps as f64);

        // A split dropped at its interface names the cells that the next one takes in. By an
        // estimate that takes one solve per sub-step, the dropped ones may cost as many rows as the
        // fine steps, which are taken after that. A solve that fails goes to the fine steps at
        // once: more cells in `A` would not help it.
        let mut stiff_cells = Vec::new();
        let mut spare_rows = n * substeps;
        let stiff = loop {
            let partition = select_partition(
                area,
                forcing,
                previous,
                macro_controls.theta,
                macro_dt,
                courant_scale,
                c_threshold,
                &self.prev_fast,
                config.buffer_rings,
                max_active,
                &stiff_cells,
            );
            let rows_before = self.stats.factored_rows;
            let (attempt, estimated_rows) = match partition {
                // Every cell satisfies C_macro <= C_max: one coarse step of the full mesh.
                PartitionKind::Empty => {
                    let mut boundary_volume = MacroBoundaryVolume::default();
                    let step = self.solve_full_step(
                        area,
                        engine,
                        forcing,
                        previous,
                        source_rates,
                        macro_controls,
                        book_withdrawals,
                        &mut boundary_volume,
                    );
                    let result = step.map(|state| {
                        self.stats.coarse_only_steps += 1;
                        self.prev_fast.fill(false);
                        MacroStepResult {
                            fine_courant: forcing.visit_face_courants(
                                fine_dt,
                                &state.discharge,
                                None,
                                courant_scale,
                                |_, _| {},
                            ),
                            state,
                            boundary_volume,
                        }
                    });
                    (result.map_err(Dropped::Unsolved), n)
                }
                PartitionKind::Split(split) => {
                    let attempt = self.run_fluxreg_split_step(
                        area,
                        engine,
                        forcing,
                        previous,
                        source_rates,
                        t_start,
                        t_end,
                        macro_dt,
                        substeps,
                        macro_controls,
                        courant_scale,
                        book_withdrawals,
                        &split,
                    )?;
                    (attempt, split.active_cells.len() * substeps + n)
                }
                PartitionKind::TooLarge { stiff } => break stiff,
            };
            let dropped = match attempt {
                Ok(result) => return Ok(result),
                Err(dropped) => dropped,
            };
            self.stats.drop_rows(rows_before);
            match dropped {
                Dropped::Interface(cells) => {
                    self.stats.interface_retries += 1;
                    if estimated_rows >= spare_rows {
                        break true;
                    }
                    spare_rows -= estimated_rows;
                    stiff_cells.extend(cells);
                }
                Dropped::Unsolved(reason) => {
                    self.stats.unsolved_macro_steps += 1;
                    self.note_unsolved(t_end, reason);
                    break false;
                }
            }
        };

        self.stats.fine_fallback_steps += 1;
        self.stats.interface_fallback_steps += usize::from(stiff);
        self.stats.total_fine_substeps += substeps;
        self.stats.sum_active_cells += n as u64;
        self.stats.max_active_cells = n;
        self.run_full_steps(
            area,
            engine,
            forcing,
            previous,
            source_rates,
            [t_start, t_end],
            substeps,
            macro_controls,
            courant_scale,
            book_withdrawals,
        )
    }

    /// Keep the reason why the first step was dropped as unsolved, with the time it was to end at.
    fn note_unsolved(&mut self, end: f64, reason: String) {
        let hours = end / 3600.0;
        self.stats
            .first_unsolved
            .get_or_insert_with(|| format!("step to {hours:.4} h: {reason}"));
    }

    /// Whether the volume tally counts boundary `face`. It leaves out the lines that withdraw water
    /// unless `book_withdrawals` is set, as the default path does.
    fn booked(&self, forcing: &FaceForcing<'_>, face: usize, book_withdrawals: bool) -> bool {
        book_withdrawals
            || self.boundary_lookup[face].is_none_or(|(line, _)| !forcing.withdrawing()[line])
    }

    /// The macro-step `[from, to]` as `parts` equal steps of the whole mesh. One that does not solve
    /// is taken again as two halves, [`MAX_HALVINGS`] times over at most, and then the run stops:
    /// there is no result to go on from. The next part starts at the full length again.
    #[allow(clippy::too_many_arguments)]
    fn run_full_steps(
        &mut self,
        area: &FlowArea,
        engine: &mut DiffusionWave<'_>,
        forcing: &mut FaceForcing<'_>,
        previous: &Step,
        source_rates: &[f64],
        [from, to]: [f64; 2],
        parts: usize,
        macro_controls: StepControls,
        courant_scale: f64,
        book_withdrawals: bool,
    ) -> Result<MacroStepResult, String> {
        let part_seconds = macro_controls.seconds / parts as f64;
        let mut boundary_volume = MacroBoundaryVolume::default();
        let mut fine_courant = (0.0_f64, None);
        let mut worst = WorstResidual::default();
        let mut state: Option<Step> = None;
        for part in 1..=parts {
            let part_end = if part == parts {
                to
            } else {
                from + part as f64 * part_seconds
            };
            // The part is taken in `pieces` equal steps, and `left` of them are still to do.
            let (mut pieces, mut left) = (1_u32, 1_u32);
            while left > 0 {
                let seconds = part_seconds / f64::from(pieces);
                let controls = StepControls {
                    seconds,
                    ..macro_controls
                };
                let start = state.as_ref().unwrap_or(previous);
                let end = part_end - f64::from(left - 1) * seconds;
                let implicit = controls.theta * seconds;
                forcing.update_with_ramp(&start.stage, end, 1.0, None, implicit, &[])?;
                forcing.limit_withdrawals(&start.discharge, seconds);
                let rows_before = self.stats.factored_rows;
                let step = self.solve_full_step(
                    area,
                    engine,
                    forcing,
                    start,
                    source_rates,
                    controls,
                    book_withdrawals,
                    &mut boundary_volume,
                );
                let next = match step {
                    Ok(next) => next,
                    Err(reason) if pieces < 1 << MAX_HALVINGS => {
                        self.stats.drop_rows(rows_before);
                        self.stats.halved_steps += 1;
                        self.note_unsolved(end, reason);
                        (pieces, left) = (2 * pieces, 2 * left);
                        continue;
                    }
                    Err(reason) => {
                        return Err(format!(
                            "multirate screening: the step to {:.4} h does not solve in steps of \
                             {seconds} s either: {reason}",
                            end / 3600.0
                        ));
                    }
                };
                forcing.accept_flow_stages();
                worst.include(engine.coarse_solve().worst);
                let courant = forcing.visit_face_courants(
                    part_seconds,
                    &next.discharge,
                    None,
                    courant_scale,
                    |_, _| {},
                );
                if courant.0 > fine_courant.0 || fine_courant.1.is_none() {
                    fine_courant = courant;
                }
                state = Some(next);
                left -= 1;
            }
        }
        let mut state = state.expect("at least one part");
        state.maximum_volume_residual = worst.volume_ft3;
        engine.record_worst_residual(worst);
        Ok(MacroStepResult {
            state,
            fine_courant,
            boundary_volume,
        })
    }

    /// One step of the whole mesh with the forcing prepared for it. The solve is the one for the
    /// slow cells of a split, with every cell slow: it counts the balance of dry cells too, which
    /// the default solver leaves out. An error leaves `boundary_volume` as it was.
    #[allow(clippy::too_many_arguments)]
    fn solve_full_step(
        &mut self,
        area: &FlowArea,
        engine: &mut DiffusionWave<'_>,
        forcing: &FaceForcing<'_>,
        previous: &Step,
        source_rates: &[f64],
        controls: StepControls,
        book_withdrawals: bool,
        boundary_volume: &mut MacroBoundaryVolume,
    ) -> Result<Step, String> {
        let (terms, prepared) = forcing.prepared_terms();
        let step = engine.step_coarse_with_flux_register(
            &previous.stage,
            &previous.stage,
            &vec![false; previous.stage.len()],
            &[],
            terms,
            source_rates,
            controls,
            Some(prepared),
        );
        let solve = engine.coarse_solve();
        self.stats.count_rows(solve);
        let step = step?;
        let error = volume_error(
            area,
            [&previous.stage, &step.stage],
            source_rates,
            controls.seconds,
            solve.outward.iter().map(|&(_, volume)| volume).sum(),
            solve.allowed_ft3,
        )?;
        self.stats.accept(solve.worst, error);
        for &(face, outward) in &solve.outward {
            if self.booked(forcing, face, book_withdrawals) {
                boundary_volume.cross(outward);
            }
        }
        Ok(step)
    }

    /// Execute the split macro-step:
    /// 1. `M` implicit Casulli fine sub-steps on `A = F U B`, adding up the interface fluxes in
    ///    registers `R_f` across `Gamma = partial(A, S)`, capped by what the slow cells have.
    /// 2. One coarse implicit Casulli macro-step on `S = I \ A` injecting `+R_j` into `partial S`.
    ///
    /// `Ok(Err(_))` says why the split is dropped: at its interface, or because a solve or the water
    /// balance failed. Nothing is accepted then, and the caller starts again from `previous`.
    #[allow(clippy::too_many_arguments)]
    fn run_fluxreg_split_step(
        &mut self,
        area: &FlowArea,
        engine: &mut DiffusionWave<'_>,
        forcing: &mut FaceForcing<'_>,
        previous: &Step,
        source_rates: &[f64],
        t_start: f64,
        t_end: f64,
        macro_dt: f64,
        substeps: usize,
        macro_controls: StepControls,
        courant_scale: f64,
        book_withdrawals: bool,
        partition: &Partition,
    ) -> Result<Result<MacroStepResult, Dropped>, String> {
        let mesh = &area.mesh;
        let len_a = partition.active_cells.len();
        let fine_dt = macro_dt / (substeps as f64);
        let theta = macro_controls.theta;
        let implicit_f = theta * fine_dt;
        let explicit_f = (1.0 - theta) * fine_dt;

        let booked: Vec<bool> = (partition.boundary_faces.iter())
            .map(|&face| self.booked(forcing, face, book_withdrawals))
            .collect();

        // Reuse or build the compact fine subdomain solver on A = F U B.
        let p_fine = crate::prof::phase("dw.multirate_fine");
        let reuse = self
            .cached_fine
            .as_ref()
            .is_some_and(|c| c.active_cells == partition.active_cells);
        if reuse {
            self.stats.fine_symbolic_reuses += 1;
        } else {
            self.stats.fine_symbolic_rebuilds += 1;
            self.cached_fine = Some(FineSubdomainSolver::build(
                mesh,
                partition,
                engine.solver_name(),
            )?);
        }
        let fine_solver = self.cached_fine.as_mut().expect("fine solver built");

        forcing.copy_normal_gradients(&mut self.grad_overlay);

        let n_int = partition.interior_faces.len();
        let n_if = partition.interface_faces.len();
        let n_bc = partition.boundary_faces.len();
        let n_eval = partition.eval_faces.len();
        let n_slow_border = partition.slow_border_cells.len();

        let mut stage_a: Vec<f64> = partition
            .active_cells
            .iter()
            .map(|&c| previous.stage[c])
            .collect();
        let mut stage_a_prev = stage_a.clone();
        let mut eval_terms = vec![FaceTerm::Closed; n_eval];
        let mut eval_areas = vec![0.0_f64; n_eval];
        let mut boundary_volume = MacroBoundaryVolume::default();
        // The worst fine row, and the most that all of them can add to the volume error.
        let mut worst = WorstResidual::default();
        let mut allowed_ft3 = 0.0;

        // Flux registers across Gamma = partial(A, S), and what each slow border cell can still
        // give: its volume, its rain in the macro-step and what the register brought it.
        let mut flux_reg_slow = vec![0.0_f64; n_slow_border];
        let mut slow_avail_vol: Vec<f64> = partition
            .slow_border_cells
            .iter()
            .map(|&cell| {
                let v0 = cell_storage(
                    area.tables.cell_volume.curve(cell),
                    f64::from(mesh.cells[cell].surface_area),
                    previous.stage[cell],
                )
                .0;
                v0 + macro_dt * source_rates[cell].max(0.0)
            })
            .collect();
        // `sum_m dt * c_f` over each slow border cell's interface faces, at the conductances used.
        let mut slow_exchange = vec![0.0_f64; n_slow_border];
        let mut slow_max_out = vec![0.0_f64; n_slow_border];
        let mut slow_out_scale = vec![1.0_f64; n_slow_border];
        let mut step_dvol_slow = vec![0.0_f64; n_slow_border];
        let mut raw_if_conductance = vec![0.0_f64; n_if];

        // External boundary volumes on boundary faces touching A.
        let mut ext_bc_vol_a = vec![0.0_f64; n_bc];
        let mut last_int_q = vec![0.0_f64; n_int];
        let mut last_if_q = vec![0.0_f64; n_if];

        // Scratch vectors for the compact |A|-cell Casulli Newton solve.
        let mut target = vec![0.0_f64; len_a];
        let mut pressure_diag = vec![0.0_f64; len_a];
        let mut rhs = vec![0.0_f64; len_a];
        let mut delta = vec![0.0_f64; len_a];
        let mut pressure = vec![0.0_f64; len_a];
        let mut residual_area = vec![0.0_f64; len_a];
        let diagonal = &fine_solver.matrix.pattern.row_ptr[..len_a];
        let fine_max_iters = macro_controls.max_iterations.max(MULTIRATE_ITERATIONS);

        for sub in 0..substeps {
            // The first sub-step refreshes its terms too: `forcing` holds the stage boundaries at
            // the end of the macro-step. A flow hydrograph keeps that end value in every sub-step.
            let t_sub = if sub + 1 == substeps {
                t_end
            } else {
                t_start + ((sub + 1) as f64) * fine_dt
            };
            let local_index = &partition.local_index;
            let prev_stage = &previous.stage;
            forcing.refresh_subset_terms(
                |cell| {
                    let loc = local_index[cell];
                    if loc != usize::MAX {
                        stage_a_prev[loc]
                    } else {
                        prev_stage[cell]
                    }
                },
                t_sub,
                &partition.eval_faces,
                &partition.grad_faces,
                &self.boundary_lookup,
                &mut self.grad_overlay,
                &mut eval_terms,
                &mut eval_areas,
            );

            // Save unscaled interface conductances so we can retry with a tighter positivity
            // cap only on the rare draining-bank sub-steps that actually exceed slow_avail_vol.
            for (k, c_out) in raw_if_conductance.iter_mut().enumerate() {
                *c_out = match eval_terms[n_int + k] {
                    FaceTerm::Interior { conductance } if conductance > 0.0 => conductance,
                    _ => 0.0,
                };
            }

            // First estimate of the cap from the actual head drop (z_s - z_f) rather than the
            // pessimistic (z_s - z_min_f), which would throttle steep wet hillslopes for nothing.
            // The check after the solve is the one that holds V_j(z^n) + dT*s_j + R_j >= 0.
            slow_max_out.fill(0.0);
            slow_out_scale.fill(1.0);
            for (k, iface) in partition.interface_faces.iter().enumerate() {
                let c = raw_if_conductance[k];
                if c > 0.0 {
                    let z_s = previous.stage[iface.slow_cell];
                    let drop = z_s - stage_a_prev[iface.fine_local];
                    if drop > 0.0 {
                        slow_max_out[iface.slow_slot] += fine_dt * c * drop;
                    }
                }
            }
            for slot in 0..n_slow_border {
                if slow_avail_vol[slot] <= 0.0 {
                    slow_out_scale[slot] = 0.0;
                    if slow_max_out[slot] > 0.0 {
                        self.stats.positivity_caps_applied += 1;
                    }
                } else if slow_max_out[slot] > slow_avail_vol[slot] {
                    slow_out_scale[slot] =
                        (slow_avail_vol[slot] / slow_max_out[slot]).clamp(0.0, 1.0);
                    self.stats.positivity_caps_applied += 1;
                }
            }

            let (mut sub_worst, mut sub_allowed) = (WorstResidual::default(), 0.0);
            for attempt in 0..3 {
                // Assemble compact |A|-cell SPD M-matrix and RHS target.
                fine_solver.matrix.values.fill(0.0);
                pressure_diag.fill(0.0);
                for (i_loc, &cell) in partition.active_cells.iter().enumerate() {
                    let v_prev = cell_storage(
                        area.tables.cell_volume.curve(cell),
                        f64::from(mesh.cells[cell].surface_area),
                        stage_a_prev[i_loc],
                    )
                    .0;
                    target[i_loc] = v_prev + fine_dt * source_rates[cell];
                }

                // 1. Interior A x A faces.
                for (k, &face) in partition.interior_faces.iter().enumerate() {
                    if let FaceTerm::Interior { conductance } = eval_terms[k]
                        && conductance > 0.0
                    {
                        let [a, b] = mesh.faces[face].cells;
                        let la = partition.local_index[a];
                        let lb = partition.local_index[b];
                        let w = implicit_f * conductance;
                        fine_solver.matrix.values[fine_solver.interior_slots[k]] -= w;
                        pressure_diag[la] += w;
                        pressure_diag[lb] += w;
                        if explicit_f != 0.0 {
                            let vol =
                                explicit_f * conductance * (stage_a_prev[la] - stage_a_prev[lb]);
                            target[la] -= vol;
                            target[lb] += vol;
                        }
                    }
                }

                // 2. Interface Gamma = A x S faces (coupled to z^n on S, with the cap).
                for (k, iface) in partition.interface_faces.iter().enumerate() {
                    let raw_c = raw_if_conductance[k];
                    if raw_c > 0.0 {
                        let z_s = previous.stage[iface.slow_cell];
                        let z_min_f = f64::from(mesh.cells[iface.fine_cell].minimum_elevation);
                        let c = if z_s > z_min_f {
                            raw_c * slow_out_scale[iface.slow_slot]
                        } else {
                            raw_c
                        };
                        eval_terms[n_int + k] = FaceTerm::Interior { conductance: c };
                        if c > 0.0 {
                            let w = implicit_f * c;
                            let lf = iface.fine_local;
                            pressure_diag[lf] += w;
                            target[lf] += w * z_s;
                            if explicit_f != 0.0 {
                                target[lf] -= explicit_f * c * (stage_a_prev[lf] - z_s);
                            }
                        }
                    }
                }

                // 3. External boundary faces touching A.
                for (k, &face) in partition.boundary_faces.iter().enumerate() {
                    let Some((cell, sign)) = mesh.boundary_cell(face) else {
                        continue;
                    };
                    let lf = partition.local_index[cell];
                    match eval_terms[n_int + n_if + k] {
                        FaceTerm::Closed => {}
                        FaceTerm::Stage {
                            conductance,
                            elevation,
                        } if conductance > 0.0 => {
                            let w = implicit_f * conductance;
                            pressure_diag[lf] += w;
                            target[lf] += w * elevation;
                            if explicit_f != 0.0 {
                                target[lf] -=
                                    explicit_f * conductance * (stage_a_prev[lf] - elevation);
                            }
                        }
                        FaceTerm::Flux { discharge } => {
                            target[lf] -= fine_dt * f64::from(sign) * discharge;
                        }
                        _ => {}
                    }
                }

                // Casulli Newton iteration on the compact |A|-cell system.
                stage_a.copy_from_slice(&stage_a_prev);
                for iter in 0..=fine_max_iters {
                    for (i_loc, &cell) in partition.active_cells.iter().enumerate() {
                        let (vol, wet_area) = cell_storage(
                            area.tables.cell_volume.curve(cell),
                            f64::from(mesh.cells[cell].surface_area),
                            stage_a[i_loc],
                        );
                        rhs[i_loc] = target[i_loc] - vol;
                        let bed = f64::from(mesh.cells[cell].minimum_elevation);
                        let slope = if stage_a[i_loc] < bed {
                            DRAINED_SLOPE_FRACTION * wet_area
                        } else {
                            wet_area
                        };
                        let diag = slope + pressure_diag[i_loc];
                        fine_solver.matrix.values[diagonal[i_loc]] = if diag == 0.0 {
                            f64::from(mesh.cells[cell].surface_area)
                        } else {
                            diag
                        };
                        residual_area[i_loc] = wet_area
                            .max(RESIDUAL_AREA_FRACTION * f64::from(mesh.cells[cell].surface_area));
                    }
                    pressure_product(&fine_solver.matrix, &pressure_diag, &stage_a, &mut pressure);
                    for (r, p) in rhs.iter_mut().zip(&pressure) {
                        *r -= p;
                    }
                    sub_worst = WorstResidual::of(&rhs, &residual_area);
                    let row = sub_worst.cell;
                    sub_worst.cell = partition.active_cells[row];
                    let rows = (0..len_a).map(|i| BalanceRow {
                        residual: rhs[i],
                        area: residual_area[i],
                        conductance: pressure_diag[i],
                        stage: stage_a[i],
                    });
                    let allowed = solved_rows(rows, iter, macro_controls.volume_tolerance);
                    if let Some(allowed) = allowed {
                        sub_allowed = allowed;
                        break;
                    }
                    // No flux has left this sub-step yet, and without a solution none will.
                    if iter == fine_max_iters {
                        return Ok(Err(Dropped::Unsolved(format!(
                            "fine sub-step {} of {substeps} did not converge: cell {}, residual {} \
                             ft^3, stage {} ft",
                            sub + 1,
                            sub_worst.cell,
                            rhs[row],
                            stage_a[row]
                        ))));
                    }
                    self.stats.factored_rows += len_a as u64;
                    let solved = fine_solver.solver.factor_solve_analyzed(
                        &fine_solver.matrix,
                        &rhs,
                        &mut delta,
                    );
                    let reason = match solved {
                        Err(error) => Some(error.to_string()),
                        Ok(()) => delta.iter().position(|dz| !dz.is_finite()).map(|row| {
                            format!("cell {}: no stage correction", partition.active_cells[row])
                        }),
                    };
                    if let Some(reason) = reason {
                        return Ok(Err(Dropped::Unsolved(format!(
                            "fine sub-step {} of {substeps}: {reason}",
                            sub + 1
                        ))));
                    }
                    for (z, dz) in stage_a.iter_mut().zip(&delta) {
                        *z += dz;
                    }
                }

                // Check what every slow border cell has left before committing.
                step_dvol_slow.fill(0.0);
                for (k, iface) in partition.interface_faces.iter().enumerate() {
                    if let FaceTerm::Interior { conductance } = eval_terms[n_int + k]
                        && conductance > 0.0
                    {
                        let z_s = previous.stage[iface.slow_cell];
                        let lf = iface.fine_local;
                        let q_fine_to_slow = conductance
                            * (theta * (stage_a[lf] - z_s)
                                + (1.0 - theta) * (stage_a_prev[lf] - z_s));
                        step_dvol_slow[iface.slow_slot] += fine_dt * q_fine_to_slow;
                    }
                }
                let mut need_retry = false;
                for slot in 0..n_slow_border {
                    let next_avail = slow_avail_vol[slot] + step_dvol_slow[slot];
                    if next_avail < -1e-12 && slow_out_scale[slot] > 0.0 {
                        need_retry = true;
                        self.stats.positivity_caps_applied += 1;
                        if attempt == 0 {
                            let extracted = (-step_dvol_slow[slot]).max(1e-30);
                            slow_out_scale[slot] *=
                                (0.98 * slow_avail_vol[slot].max(0.0) / extracted).clamp(0.0, 0.98);
                        } else {
                            // Unconditional safe fallback: zero remaining outflow from drained cell.
                            slow_out_scale[slot] = 0.0;
                        }
                    }
                }
                if !need_retry || attempt == 2 {
                    break;
                }
            }

            worst.include(sub_worst);
            allowed_ft3 += sub_allowed;

            // Add the interface fluxes to the registers BEFORE flooring stage_a: these are the
            // terms of the balance that was solved.
            for (k, iface) in partition.interface_faces.iter().enumerate() {
                if let FaceTerm::Interior { conductance } = eval_terms[n_int + k]
                    && conductance > 0.0
                {
                    let z_s = previous.stage[iface.slow_cell];
                    let lf = iface.fine_local;
                    let q_fine_to_slow = conductance
                        * (theta * (stage_a[lf] - z_s) + (1.0 - theta) * (stage_a_prev[lf] - z_s));
                    let dvol = fine_dt * q_fine_to_slow;
                    slow_exchange[iface.slow_slot] += fine_dt * conductance;
                    flux_reg_slow[iface.slow_slot] += dvol;
                    slow_avail_vol[iface.slow_slot] += dvol;
                    if sub + 1 == substeps {
                        last_if_q[k] = iface.orientation * q_fine_to_slow;
                    }
                }
            }

            // Track last-substep discharge on A x A interior faces.
            if sub + 1 == substeps {
                for (k, &face) in partition.interior_faces.iter().enumerate() {
                    if let FaceTerm::Interior { conductance } = eval_terms[k]
                        && conductance > 0.0
                    {
                        let [a, b] = mesh.faces[face].cells;
                        let la = partition.local_index[a];
                        let lb = partition.local_index[b];
                        last_int_q[k] = conductance
                            * (theta * (stage_a[la] - stage_a[lb])
                                + (1.0 - theta) * (stage_a_prev[la] - stage_a_prev[lb]));
                    }
                }
            }

            // Add up the external boundary volume on boundary faces touching A.
            for (k, &face) in partition.boundary_faces.iter().enumerate() {
                let Some((cell, sign)) = mesh.boundary_cell(face) else {
                    continue;
                };
                let lf = partition.local_index[cell];
                let q_out = match eval_terms[n_int + n_if + k] {
                    FaceTerm::Closed => 0.0,
                    FaceTerm::Stage {
                        conductance,
                        elevation,
                    } => {
                        conductance
                            * (theta * (stage_a[lf] - elevation)
                                + (1.0 - theta) * (stage_a_prev[lf] - elevation))
                    }
                    FaceTerm::Flux { discharge } => f64::from(sign) * discharge,
                    FaceTerm::Interior { .. } => 0.0,
                };
                ext_bc_vol_a[k] += fine_dt * q_out;
                if booked[k] {
                    boundary_volume.cross(fine_dt * q_out);
                }
            }

            // Floor fine stages at cell minimum elevation (no volume change, since V = 0
            // for z <= z_min) and advance sub-step state.
            for (i_loc, &cell) in partition.active_cells.iter().enumerate() {
                let z_min = f64::from(mesh.cells[cell].minimum_elevation);
                if stage_a[i_loc] < z_min {
                    stage_a[i_loc] = z_min;
                }
            }
            stage_a_prev.copy_from_slice(&stage_a);
        }
        drop(p_fine);

        // The partition estimated the exchange from the start-of-step conductances and wetted
        // areas. Hold the bound for the ones the step used: first at the start-of-step areas,
        // which a falling stage only lowers, then at the end stages. A register that takes more
        // than the slow cell holds drops the split too: a fast cell that drains below its bed
        // draws on a lower one, dry or not.
        let (terms, prepared) = forcing.prepared_terms();
        let past_limit = |end: &[f64]| -> Vec<usize> {
            let border = partition.slow_border_cells.iter();
            border
                .zip(slow_exchange.iter().zip(&slow_avail_vol))
                .filter(|&(&cell, (&exchange, &volume))| {
                    let active = |other: usize| partition.is_active[other];
                    let stages = [previous.stage[cell], end[cell]];
                    let (_, capacity) =
                        exchange_capacity(area, terms, active, cell, stages, macro_dt, theta);
                    exchange > EXCHANGE_LIMIT * capacity || volume < -1e-12
                })
                .map(|(&cell, _)| cell)
                .collect()
        };
        let stiff_cells = past_limit(&previous.stage);
        if !stiff_cells.is_empty() {
            return Ok(Err(Dropped::Interface(stiff_cells)));
        }

        // Step 2: Advance slow bulk S once over macro_dt, injecting the flux register R_j.
        let mut fine_end_stage = previous.stage.clone();
        for (i_loc, &cell) in partition.active_cells.iter().enumerate() {
            fine_end_stage[cell] = stage_a[i_loc];
        }
        let slow_flux_pairs: Vec<(usize, f64)> = partition
            .slow_border_cells
            .iter()
            .zip(&flux_reg_slow)
            .map(|(&cell, &vol)| (cell, vol))
            .collect();

        let step = engine.step_coarse_with_flux_register(
            &previous.stage,
            &fine_end_stage,
            &partition.is_active,
            &slow_flux_pairs,
            terms,
            source_rates,
            macro_controls,
            Some(prepared),
        );
        let solve = engine.coarse_solve();
        self.stats.count_rows(solve);
        let mut combined = match step {
            Ok(step) => step,
            Err(reason) => return Ok(Err(Dropped::Unsolved(reason))),
        };

        let stiff_cells = past_limit(&combined.stage);
        if !stiff_cells.is_empty() {
            self.stats.late_interface_retries += 1;
            return Ok(Err(Dropped::Interface(stiff_cells)));
        }
        let error = match volume_error(
            area,
            [&previous.stage, &combined.stage],
            source_rates,
            macro_dt,
            ext_bc_vol_a.iter().sum::<f64>()
                + solve.outward.iter().map(|&(_, volume)| volume).sum::<f64>(),
            allowed_ft3 + solve.allowed_ft3,
        ) {
            Ok(error) => error,
            Err(reason) => return Ok(Err(Dropped::Unsolved(reason))),
        };
        worst.include(solve.worst);
        self.stats.accept(worst, error);
        combined.maximum_volume_residual = worst.volume_ft3;
        self.stats.multirate_split_steps += 1;
        self.stats.total_fine_substeps += substeps;
        self.stats.sum_fast_cells += partition.fast_count as u64;
        self.stats.sum_buffer_cells += partition.buffer_count as u64;
        self.stats.sum_absorbed_cells += partition.absorbed_count as u64;
        self.stats.sum_active_cells += len_a as u64;
        self.stats.max_active_cells = self.stats.max_active_cells.max(len_a);
        self.prev_fast.copy_from_slice(&partition.is_fast);

        // Overwrite fine/interface/A-boundary face discharges in the combined step.
        for (k, &face) in partition.interior_faces.iter().enumerate() {
            combined.discharge[face] = last_int_q[k];
        }
        for (k, iface) in partition.interface_faces.iter().enumerate() {
            combined.discharge[iface.face] = last_if_q[k];
        }
        for (k, &face) in partition.boundary_faces.iter().enumerate() {
            if let Some((_, sign)) = mesh.boundary_cell(face) {
                combined.discharge[face] = f64::from(sign) * (ext_bc_vol_a[k] / macro_dt);
            }
        }

        // Evaluate end-of-step global fine-scaled Courant consistently with single-rate DW.
        let fine_courant = forcing.visit_face_courants(
            fine_dt,
            &combined.discharge,
            None,
            courant_scale,
            |_, _| {},
        );

        for &(face, outward) in &solve.outward {
            if self.booked(forcing, face, book_withdrawals) {
                boundary_volume.cross(outward);
            }
        }
        engine.record_worst_residual(worst);

        Ok(Ok(MacroStepResult {
            state: combined,
            fine_courant,
            boundary_volume,
        }))
    }
}

/// The boundary volumes of a ratio-1 step, booked as the default path books them.
fn standard_boundary_volume(
    forcing: &FaceForcing<'_>,
    previous: &Step,
    current: &Step,
    sample_time: f64,
    step: StepControls,
    book_withdrawals: bool,
) -> MacroBoundaryVolume {
    let mut bv = MacroBoundaryVolume::default();
    forcing.visit_boundary_volume(
        previous,
        current,
        sample_time,
        step,
        book_withdrawals,
        |outward| bv.cross(outward),
    );
    bv
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::{BoundaryFace, BoundaryKind, BoundaryLine};
    use crate::geometry::FlowArea;
    use crate::htab::{HydraulicTables, Tables, cell_storage};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};
    use fast_unsteady_linalg::LinearSolver;

    /// Build a synthetic 1D-strip 2D `FlowArea` of `n` rectangular cells with configurable
    /// per-cell widths, bed elevations, and optional right-end normal-depth outlet.
    fn synthetic_strip(widths: &[f64], beds: &[f64], height: f64, manning_n: f32) -> FlowArea {
        assert_eq!(widths.len(), beds.len());
        synthetic_rows(widths, &[(height, manning_n)], |i, _| beds[i])
    }

    /// Strips side by side, one per `(height, Manning's n)` in `rows`, joined along their length.
    /// Cell `(i, j)` is `j * nx + i`; row `j` runs from face `j * (nx + 1)` to `j * (nx + 1) + nx`.
    fn synthetic_rows(
        widths: &[f64],
        rows: &[(f64, f32)],
        bed: impl Fn(usize, usize) -> f64,
    ) -> FlowArea {
        let (nx, ny) = (widths.len(), rows.len());
        let n = nx * ny;
        let edges = |sizes: &mut dyn Iterator<Item = f64>| {
            let mut at = vec![0.0_f64];
            for size in sizes {
                at.push(at[at.len() - 1] + size);
            }
            at
        };
        let x = edges(&mut widths.iter().copied());
        let y = edges(&mut rows.iter().map(|row| row.0));
        let face_points: Vec<[f64; 2]> = x
            .iter()
            .flat_map(|&x| y.iter().map(move |&y| [x, y]))
            .collect();
        let node = |i: usize, j: usize| i * (ny + 1) + j;
        let cell = |i: usize, j: usize| j * nx + i;

        let mut faces = Vec::new();
        for (j, row) in rows.iter().enumerate() {
            for i in 0..=nx {
                let (left, right) = (i.max(1) - 1, i.min(nx - 1));
                faces.push(Face {
                    cells: [
                        if i == 0 { n + 2 * j } else { cell(left, j) },
                        if i == nx {
                            n + 2 * j + 1
                        } else {
                            cell(right, j)
                        },
                    ],
                    points: [node(i, j), node(i, j + 1)],
                    unit_normal: [1.0, 0.0],
                    length: row.0 as f32,
                    minimum_elevation: bed(left, j).max(bed(right, j)) as f32,
                });
            }
        }
        let across = faces.len();
        for j in 1..ny {
            for (i, &width) in widths.iter().enumerate() {
                faces.push(Face {
                    cells: [cell(i, j - 1), cell(i, j)],
                    points: [node(i + 1, j), node(i, j)],
                    unit_normal: [0.0, 1.0],
                    length: width as f32,
                    minimum_elevation: bed(i, j - 1).max(bed(i, j)) as f32,
                });
            }
        }

        let mut cell_faces = Vec::new();
        let mut cells = Vec::new();
        let mut push_cell = |flist: &[(usize, i32)], center: [f64; 2], bed: f64, area: f64| {
            let start = cell_faces.len();
            cell_faces.extend(
                flist
                    .iter()
                    .map(|&(face, orientation)| OrientedFace { face, orientation }),
            );
            cells.push(Cell {
                center,
                minimum_elevation: bed as f32,
                surface_area: area as f32,
                faces: start..cell_faces.len(),
            });
        };
        let middle = |edges: &[f64], k: usize| 0.5 * (edges[k] + edges[k + 1]);
        for (j, row) in rows.iter().enumerate() {
            for (i, &width) in widths.iter().enumerate() {
                let west = j * (nx + 1) + i;
                let mut flist = vec![(west, -1)];
                if j > 0 {
                    flist.push((across + cell(i, j - 1), -1));
                }
                flist.push((west + 1, 1));
                if j + 1 < ny {
                    flist.push((across + cell(i, j), 1));
                }
                push_cell(
                    &flist,
                    [middle(&x, i), middle(&y, j)],
                    bed(i, j),
                    width * row.0,
                );
            }
        }
        // Left and right ghost cells.
        for (j, row) in rows.iter().enumerate() {
            let (first, last) = (widths[0], widths[nx - 1]);
            let west = j * (nx + 1);
            push_cell(
                &[(west, 1)],
                [-0.5 * first, middle(&y, j)],
                bed(0, j),
                first * row.0,
            );
            push_cell(
                &[(west + nx, -1)],
                [x[nx] + 0.5 * last, middle(&y, j)],
                bed(nx - 1, j),
                last * row.0,
            );
        }
        let mesh = Mesh::with_edge_vectors(cells, faces, face_points, n, cell_faces);

        // Cell volume tables: linear V(z) = surface_area * (z - bed) up to bed + 100 ft.
        let mut cv_ranges = Vec::with_capacity(n + 2 * ny);
        let mut cv_values = Vec::with_capacity(n * 2);
        for cell in &mesh.cells[..n] {
            let start = cv_values.len();
            let b = cell.minimum_elevation;
            cv_values.push([b, 0.0]);
            cv_values.push([b + 100.0, 100.0 * cell.surface_area]);
            cv_ranges.push(start..cv_values.len());
        }
        cv_ranges.extend(vec![cv_values.len()..cv_values.len(); 2 * ny]);

        // Face area tables: rectangular cross-section as wide as the face, with the roughness of
        // the rougher row.
        let mut fa_ranges = Vec::with_capacity(mesh.faces.len());
        let mut fa_values = Vec::with_capacity(mesh.faces.len() * 3);
        for (index, f) in mesh.faces.iter().enumerate() {
            let start = fa_values.len();
            let (inv, w) = (f.minimum_elevation, f.length);
            let manning_n = if index < across {
                rows[index / (nx + 1)].1
            } else {
                let below = (index - across) / nx;
                rows[below].1.max(rows[below + 1].1)
            };
            fa_values.push([inv, 0.0, 0.0, manning_n]);
            fa_values.push([inv + 1.0, w, w + 2.0, manning_n]);
            fa_values.push([inv + 100.0, 100.0 * w, w + 200.0, manning_n]);
            fa_ranges.push(start..fa_values.len());
        }

        let tables = HydraulicTables {
            cell_volume: std::sync::Arc::new(Tables {
                ranges: cv_ranges,
                values: cv_values,
            }),
            face_area: std::sync::Arc::new(Tables {
                ranges: fa_ranges,
                values: fa_values,
            }),
            face_memo: Default::default(),
        };
        FlowArea::new("synthetic_strip".to_owned(), mesh, tables)
    }

    fn total_volume(area: &FlowArea, stage: &[f64]) -> f64 {
        stage
            .iter()
            .enumerate()
            .map(|(i, &z)| {
                cell_storage(
                    area.tables.cell_volume.curve(i),
                    f64::from(area.mesh.cells[i].surface_area),
                    z,
                )
                .0
            })
            .sum()
    }

    fn test_solver() -> Box<dyn LinearSolver> {
        #[cfg(feature = "faer")]
        {
            crate::dw::faer_solver()
        }
        #[cfg(not(feature = "faer"))]
        {
            crate::dw::amg_solver()
        }
    }

    /// (a) Mass conservation (`< 1e-13` relative error with solves to `1e-11` ft) across
    /// closed-basin and forced rainfall + normal-depth outflow runs for `M = 4, 8` and
    /// `theta = 1.0, 0.6`.
    #[test]
    fn multirate_flux_register_exact_mass_conservation() {
        let mut beds = vec![0.0; 24];
        for (i, b) in beds.iter_mut().enumerate() {
            *b = 5.0 - 0.15 * (i as f64);
        }
        let boundaries = vec![BoundaryLine {
            name: "Outlet".to_owned(),
            faces: vec![BoundaryFace {
                index: 24,
                fraction: 1.0,
            }],
            kind: BoundaryKind::NormalDepth {
                energy_slope: 0.002,
            },
        }];

        // 24 cells: a narrow high-Courant core (cells 4..9, dx=10 ft) between wide slow floodplain
        // cells. The exchange with cells of 2000 ft stays below `EXCHANGE_SELECT`. With cells of
        // 200 ft and M = 8 it does not, and `A` would outgrow its share of the mesh: every one of
        // the 6 macro-steps runs as fine steps.
        for &(plain, theta, ratio, with_outlet, fallback_steps) in &[
            (2000.0, 1.0, 4, false, 0),
            (2000.0, 1.0, 8, false, 0),
            (2000.0, 0.6, 4, false, 0),
            (2000.0, 1.0, 4, true, 0),
            (2000.0, 1.0, 8, true, 0),
            (200.0, 1.0, 8, false, 6),
            (200.0, 1.0, 8, true, 6),
        ] {
            let mut widths = vec![plain; 24];
            widths[4..9].fill(10.0);
            let area = synthetic_strip(&widths, &beds, 50.0, 0.03);
            let bcs: &[BoundaryLine] = if with_outlet { &boundaries } else { &[] };
            let mut engine = DiffusionWave::new(&area, test_solver()).unwrap();
            let mut forcing = FaceForcing::new(&area, bcs).unwrap();
            let mut ws = MultirateWorkspace::new(&area, &forcing, ratio);

            // Initial non-uniform stage mound on the narrow channel + wet floodplain.
            let mut stage: Vec<f64> = area.mesh.cells[..24]
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let b = f64::from(c.minimum_elevation);
                    if (2..12).contains(&i) {
                        b + 4.0
                    } else if i < 18 {
                        b + 1.0
                    } else {
                        b
                    }
                })
                .collect();
            let initial_vol = total_volume(&area, &stage);
            let sources: Vec<f64> = area.mesh.cells[..24]
                .iter()
                .map(|c| 1e-4 * f64::from(c.surface_area))
                .collect();

            // Prime initial discharge with a small warm step so Courant velocities are live.
            let controls = StepControls {
                seconds: 2.0,
                theta,
                stage_tolerance: 1e-11,
                volume_tolerance: 1e-11,
                max_iterations: 40,
                native_iteration_cap: false,
                native_partial_structure_seeds: false,
            };
            forcing
                .update_with_ramp(&stage, 2.0, 1.0, None, theta * 2.0, &[])
                .unwrap();
            let (terms, prep) = forcing.prepared_terms();
            let mut state = engine
                .step_weighted(&stage, terms, &sources, controls, Some(prep), None)
                .unwrap();
            stage.clone_from(&state.stage);
            let mut cum_in = 0.0;
            let mut cum_out = 0.0;
            let mut cum_src = 0.0;
            let start_after_prime = total_volume(&area, &stage);
            let _ = initial_vol;

            let config = ScreeningConfig {
                ratio,
                macro_dt_seconds: None,
                courant_scale: 1.0,
                buffer_rings: 1,
                max_fast_fraction: 0.75,
            };
            let macro_dt = 8.0 * (ratio as f64);
            let mut t = 2.0;
            for _ in 0..6 {
                let res = ws
                    .step_macro(
                        &area,
                        &mut engine,
                        &mut forcing,
                        &state,
                        &sources,
                        t,
                        t + macro_dt,
                        macro_dt,
                        ratio,
                        controls,
                        2.0, // triggers split cleanly on narrow dx=10 ft core while keeping dx=2000 ft floodplain slow
                        1.0,
                        true,
                        config,
                    )
                    .unwrap();
                cum_in += res.boundary_volume.inflow_ft3;
                cum_out += res.boundary_volume.outflow_ft3;
                cum_src += sources.iter().sum::<f64>() * macro_dt;
                state = res.state;
                t += macro_dt;
            }
            assert_eq!(
                (ws.stats.fine_fallback_steps, ws.stats.unsolved_macro_steps),
                (fallback_steps, 0),
                "{}",
                ws.stats.summary_line()
            );
            let end_vol = total_volume(&area, &state.stage);
            let expected = start_after_prime + cum_src + cum_in - cum_out;
            let denom = start_after_prime + cum_src + cum_in;
            let rel_err = (end_vol - expected).abs() / denom;
            assert!(
                rel_err < 1e-13,
                "volume not conserved (theta={theta}, ratio={ratio}, outlet={with_outlet}): \
                 end={end_vol}, expected={expected}, rel_err={rel_err:.3e}"
            );
        }
    }

    /// (b) Positivity / zero negative depth on rapidly draining buffer & slow border cells.
    #[test]
    fn multirate_coupled_buffer_preserves_positivity_on_steep_draining_bank() {
        // Steep bank drop: high shallow slow cells (0..6, bed=10 ft, depth=0.05 ft) draining
        // rapidly into a deep narrow fast channel (cells 6..10, bed=0 ft, dx=5 ft) and dry
        // downstream cells (10..20, bed=0 ft).
        let mut widths = vec![50.0; 20];
        for w in &mut widths[6..10] {
            *w = 5.0;
        }
        let mut beds = vec![0.0; 20];
        for (i, b) in beds[0..6].iter_mut().enumerate() {
            // Gently sloped shallow bank (bed ~10.0..10.1 ft) draining into bed=0 channel.
            *b = 10.1 - 0.02 * (i as f64);
        }
        let area = synthetic_strip(&widths, &beds, 20.0, 0.025);
        let mut engine = DiffusionWave::new(&area, test_solver()).unwrap();
        let mut forcing = FaceForcing::new(&area, &[]).unwrap();
        let ratio = 8;
        let mut ws = MultirateWorkspace::new(&area, &forcing, ratio);

        let mut stage: Vec<f64> = area.mesh.cells[..20]
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let b = f64::from(c.minimum_elevation);
                if i < 6 {
                    b + 0.05 // very shallow bank cells prone to negative-volume over-extraction!
                } else if i == 6 {
                    b + 1.0
                } else {
                    b
                }
            })
            .collect();
        let sources = vec![0.0; 20];
        let controls = StepControls {
            seconds: 1.0,
            theta: 1.0,
            stage_tolerance: 1e-11,
            volume_tolerance: 1e-11,
            max_iterations: 40,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        forcing
            .update_with_ramp(&stage, 1.0, 1.0, None, 1.0, &[])
            .unwrap();
        let (terms, prep) = forcing.prepared_terms();
        let mut state = engine
            .step_weighted(&stage, terms, &sources, controls, Some(prep), None)
            .unwrap();
        stage.clone_from(&state.stage);
        let v_start = total_volume(&area, &stage);

        let config = ScreeningConfig {
            ratio,
            macro_dt_seconds: None,
            courant_scale: 1.0,
            buffer_rings: 1,
            max_fast_fraction: 0.85,
        };
        let macro_dt = 24.0;
        let mut t = 1.0;
        for step_idx in 0..8 {
            let res = ws
                .step_macro(
                    &area,
                    &mut engine,
                    &mut forcing,
                    &state,
                    &sources,
                    t,
                    t + macro_dt,
                    macro_dt,
                    ratio,
                    controls,
                    0.5,
                    1.0,
                    true,
                    config,
                )
                .unwrap();
            for (cell, (&z, geom)) in res
                .state
                .stage
                .iter()
                .zip(&area.mesh.cells[..20])
                .enumerate()
            {
                let z_min = f64::from(geom.minimum_elevation);
                assert!(
                    z >= z_min,
                    "step {step_idx} cell {cell}: stage {z} < bed {z_min}"
                );
                let v = cell_storage(
                    area.tables.cell_volume.curve(cell),
                    f64::from(geom.surface_area),
                    z,
                )
                .0;
                assert!(v >= 0.0, "step {step_idx} cell {cell}: negative volume {v}");
            }
            state = res.state;
            t += macro_dt;
        }

        let v_end = total_volume(&area, &state.stage);
        let rel_err = (v_end - v_start).abs() / v_start;
        assert!(
            rel_err < 1e-13,
            "the draining bank broke mass conservation: v_start={v_start}, v_end={v_end}, rel_err={rel_err:.3e}"
        );
    }

    /// (c) Default mode untouched: ratio `M = 1` matches standard `DiffusionWave::step_weighted`
    /// bit for bit, and unset screening flags return `None`.
    #[test]
    fn ratio_one_matches_standard_step_bitwise() {
        let widths = vec![50.0; 12];
        let beds: Vec<f64> = (0..12).map(|i| 2.0 - 0.1 * (i as f64)).collect();
        let area = synthetic_strip(&widths, &beds, 25.0, 0.035);
        let stage: Vec<f64> = beds.iter().map(|&b| b + 1.5).collect();
        let sources = vec![0.5; 12];
        let controls = StepControls {
            seconds: 10.0,
            theta: 1.0,
            stage_tolerance: 0.01,
            volume_tolerance: 0.01,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };

        let mut eng_std = DiffusionWave::new(&area, test_solver()).unwrap();
        let mut frc_std = FaceForcing::new(&area, &[]).unwrap();
        frc_std
            .update_with_ramp(&stage, 10.0, 1.0, None, 10.0, &[])
            .unwrap();
        let (terms, prep) = frc_std.prepared_terms();
        let std_step = eng_std
            .step_weighted(&stage, terms, &sources, controls, Some(prep), None)
            .unwrap();

        let mut eng_mr = DiffusionWave::new(&area, test_solver()).unwrap();
        let mut frc_mr = FaceForcing::new(&area, &[]).unwrap();
        let mut ws = MultirateWorkspace::new(&area, &frc_mr, 1);
        let prev = Step {
            stage: stage.clone(),
            discharge: vec![0.0; area.mesh.faces.len()],
            iterations: 0,
            maximum_volume_residual: 0.0,
        };
        let mr_step = ws
            .step_macro(
                &area,
                &mut eng_mr,
                &mut frc_mr,
                &prev,
                &sources,
                0.0,
                10.0,
                10.0,
                1,
                controls,
                1.5,
                1.0,
                true,
                ScreeningConfig {
                    ratio: 1,
                    ..ScreeningConfig::default()
                },
            )
            .unwrap()
            .state;

        assert_eq!(std_step.stage.len(), mr_step.stage.len());
        for (a, b) in std_step.stage.iter().zip(&mr_step.stage) {
            assert_eq!(a.to_bits(), b.to_bits(), "M=1 stage must be bitwise equal");
        }
        for (a, b) in std_step.discharge.iter().zip(&mr_step.discharge) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "M=1 discharge must be bitwise equal"
            );
        }
    }

    fn still(area: &FlowArea, stage: Vec<f64>) -> Step {
        Step {
            stage,
            discharge: vec![0.0; area.mesh.faces.len()],
            iterations: 0,
            maximum_volume_residual: 0.0,
        }
    }

    /// `steps` macro-steps of `seconds` from `state` at `Max Courant = 1`, with `tolerance` on
    /// stage and volume. The step reads the previous discharge only for the Courant numbers, so
    /// `fast` can name the fast cells of every step. Returns the end state, the volume (ft^3) that
    /// came in through the boundaries, and the telemetry.
    fn march(
        area: &FlowArea,
        boundaries: &[BoundaryLine],
        mut state: Step,
        fast: Option<&[usize]>,
        [seconds, theta, tolerance]: [f64; 3],
        steps: usize,
        config: ScreeningConfig,
    ) -> (Step, f64, MultirateStats) {
        let controls = StepControls {
            seconds,
            theta,
            stage_tolerance: tolerance,
            volume_tolerance: tolerance,
            max_iterations: 40,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let sources = vec![0.0; state.stage.len()];
        let mut engine = DiffusionWave::new(area, test_solver()).unwrap();
        let mut forcing = FaceForcing::new(area, boundaries).unwrap();
        let mut ws = MultirateWorkspace::new(area, &forcing, config.ratio);
        let mut gained = 0.0;
        for step in 0..steps {
            if let Some(fast) = fast {
                for (q, face) in state.discharge.iter_mut().zip(&area.mesh.faces) {
                    let inside = face.cells.iter().all(|cell| fast.contains(cell));
                    *q = if inside { 1e9 } else { 0.0 };
                }
            }
            let t = step as f64 * seconds;
            let result = ws
                .step_macro(
                    area,
                    &mut engine,
                    &mut forcing,
                    &state,
                    &sources,
                    t,
                    t + seconds,
                    seconds,
                    config.ratio,
                    controls,
                    1.0,
                    1.0,
                    true,
                    config,
                )
                .unwrap();
            gained += result.boundary_volume.inflow_ft3 - result.boundary_volume.outflow_ft3;
            state = result.state;
            forcing.accept_flow_stages();
        }
        (state, gained, ws.stats)
    }

    /// Potential energy of the water: the integral of `z dV`, summed over the cells (ft^4).
    fn potential_energy(area: &FlowArea, stage: &[f64]) -> f64 {
        let cell_energy = |(cell, &stage): (usize, &f64)| -> f64 {
            let curve = area.tables.cell_volume.curve(cell).windows(2);
            let parts = curve.map(|part| {
                let [[from, below], [to, above]] = [part[0], part[1]].map(|v| v.map(f64::from));
                let top = stage.clamp(from, to);
                0.5 * (above - below) / (to - from) * (top * top - from * from)
            });
            parts.sum()
        };
        stage.iter().enumerate().map(cell_energy).sum()
    }

    /// The wetted area at the start holds for a rising stage and the mean area on the way down for
    /// a falling one. The coarse faces take their share when `theta < 1`.
    #[test]
    fn exchange_capacity_follows_the_volume_curve_and_theta() {
        // Cell 1 is slow, cell 0 active: `dT * c` is 20 ft^2 across the interface and 30 behind it.
        let mut area = synthetic_strip(&[1.0; 3], &[0.0; 3], 100.0, 0.03);
        let face = |conductance| FaceTerm::Interior { conductance };
        let terms = [FaceTerm::Closed, face(2.0), face(3.0), FaceTerm::Closed];
        let capacity = |area: &FlowArea, stages, theta| {
            exchange_capacity(area, &terms, |cell| cell == 0, 1, stages, 10.0, theta)
        };
        assert_eq!(capacity(&area, [2.0, 3.0], 1.0), (20.0, 100.0));
        let coupled = 100.0 * (100.0 / 107.5);
        assert_eq!(capacity(&area, [2.0, 3.0], 0.5), (20.0, coupled));
        // 10 ft^2 wet up to 1 ft, then 100 ft^2.
        let tables = std::sync::Arc::make_mut(&mut area.tables.cell_volume);
        tables.ranges = vec![0..3; 3];
        tables.values = vec![[0.0, 0.0], [1.0, 10.0], [2.0, 110.0]];
        assert_eq!(capacity(&area, [0.5, 2.0], 1.0), (20.0, 10.0));
        assert_eq!(capacity(&area, [2.0, 0.5], 1.0), (20.0, 70.0));
    }

    /// A deviation from a level pool must never gain energy, whatever the exchange across the
    /// fast/slow interface. Below the engine's gradient floor the conductances are constant, so the
    /// step is linear. Without the bound the deviation grows once `dT * c / A_slow` passes 7.0 on
    /// the strip, 2.0 beside a thin channel and 1.26 between two fast regions.
    #[test]
    fn a_stiff_interface_does_not_amplify_a_level_pool_deviation() {
        let strip: Vec<f64> = (0..24)
            .map(|i| if (4..9).contains(&i) { 10.0 } else { 200.0 })
            .collect();
        // Widths, fast cells, buffer rings, and the slow cell and face that define the exchange.
        let cases = [
            (&strip[..], &[4, 5, 6, 7, 8][..], 1, 2, 3),
            (&[200.0, 5.0, 5.0, 200.0], &[1, 2], 0, 0, 1),
            (&[100.0, 100.0, 100.0], &[0, 1], 0, 2, 2),
            (&[50.0, 50.0, 100.0, 50.0, 50.0], &[0, 1, 3, 4], 0, 2, 2),
        ];
        for (widths, fast, buffer_rings, slow, face) in cases {
            let n = widths.len();
            // Water at rest at stage 0, 1e-4 ft deep.
            let area = synthetic_strip(widths, &vec![-1e-4; n], 50.0, 1.0);
            let mut forcing = FaceForcing::new(&area, &[]).unwrap();
            forcing
                .update_with_ramp(&vec![0.0; n], 1.0, 1.0, None, 1.0, &[])
                .unwrap();
            let FaceTerm::Interior { conductance } = forcing.terms()[face] else {
                panic!("the pool is wet at face {face}");
            };
            let surface = |cell: usize| f64::from(area.mesh.cells[cell].surface_area);
            let energy =
                |stage: &[f64]| -> f64 { (0..n).map(|i| surface(i) * stage[i] * stage[i]).sum() };
            // Every third cell high, the others low, about a zero mean volume.
            let high = |i: usize| if i % 3 == slow % 3 { 2e-16 } else { -1e-16 };
            let mean = (0..n).map(|i| surface(i) * high(i)).sum::<f64>()
                / (0..n).map(surface).sum::<f64>();
            let start: Vec<f64> = (0..n).map(|i| high(i) - mean).collect();
            for (theta, ratio) in [(1.0, 4), (1.0, 3), (0.6, 4), (0.6, 3)] {
                let config = ScreeningConfig {
                    ratio,
                    buffer_rings,
                    max_fast_fraction: 1.0,
                    ..ScreeningConfig::default()
                };
                for lambda in [0.5, 1.5, 2.5, 5.0, 12.0, 60.0] {
                    let seconds = lambda * surface(slow) / conductance;
                    let (end, _, stats) = march(
                        &area,
                        &[],
                        still(&area, start.clone()),
                        Some(fast),
                        [seconds, theta, 1e-18],
                        40,
                        config,
                    );
                    let (before, after) = (energy(&start), energy(&end.stage));
                    assert!(
                        after <= before,
                        "{n} cells, theta={theta}, ratio={ratio}, lambda={lambda}: \
                         deviation energy {before:.2e} grew to {after:.2e}"
                    );
                    assert_eq!(stats.multirate_split_steps, 40);
                }
            }
        }
    }

    /// Water that reaches a dry slow cell within the macro-step: the interface is closed at the
    /// start, so only the check after the sub-steps sees the exchange. Without it that cell takes
    /// nearly all the water and stands far higher than the mound did. In the longest step the water
    /// passes the next partition too, and the retries end in fine steps.
    #[test]
    fn a_spill_into_a_dry_slow_cell_gains_no_energy() {
        let widths = [100.0, 20.0, 20.0, 20.0, 200.0];
        for (seconds, fallback_steps) in [(40.0, 0), (160.0, 0), (640.0, 1)] {
            let mut start = vec![0.0; widths.len()];
            let area = synthetic_strip(&widths, &start, 50.0, 0.03);
            start[0] = 4.0;
            let config = ScreeningConfig {
                ratio: 4,
                max_fast_fraction: 1.0,
                ..ScreeningConfig::default()
            };
            let (end, _, stats) = march(
                &area,
                &[],
                still(&area, start.clone()),
                Some(&[0, 1]),
                [seconds, 1.0, 1e-10],
                1,
                config,
            );
            let telemetry = stats.summary_line();
            let (before, after) = (total_volume(&area, &start), total_volume(&area, &end.stage));
            assert!(
                (after - before).abs() < 1e-9 * before,
                "{before} -> {after}"
            );
            assert!(
                potential_energy(&area, &end.stage) <= potential_energy(&area, &start),
                "{seconds} s: {:?}, {telemetry}",
                end.stage
            );
            assert!(stats.interface_retries > 0, "{seconds} s: {telemetry}");
            assert_eq!(stats.late_interface_retries, 0, "{seconds} s: {telemetry}");
            assert_eq!(stats.interface_fallback_steps, fallback_steps);
        }
    }

    /// A slow cell that falls into the narrow part of its volume curve: its wetted area carries the
    /// exchange at the start of the step but not on the way down, which only the check after the
    /// coarse solve sees. Without it the cell ends at 0.26 ft beside a pool at 0.95 ft.
    #[test]
    fn a_slow_cell_that_falls_into_a_slot_gains_no_energy() {
        let mut area = synthetic_strip(&[200.0, 200.0, 100.0], &[0.0; 3], 50.0, 0.03);
        // Below 1 ft the slow cell has a tenth of its area.
        let tables = std::sync::Arc::make_mut(&mut area.tables.cell_volume);
        tables.ranges = vec![0..2, 0..2, 2..5];
        tables.values = vec![
            [0.0, 0.0],
            [10.0, 1e5],
            [0.0, 0.0],
            [1.0, 500.0],
            [10.0, 45_500.0],
        ];
        let start = vec![0.9, 0.9, 1.1];
        let config = ScreeningConfig {
            ratio: 4,
            buffer_rings: 0,
            max_fast_fraction: 1.0,
            ..ScreeningConfig::default()
        };
        let (end, _, stats) = march(
            &area,
            &[],
            still(&area, start.clone()),
            Some(&[0, 1]),
            [10.0, 1.0, 1e-10],
            1,
            config,
        );
        let telemetry = stats.summary_line();
        assert!(
            potential_energy(&area, &end.stage) <= potential_energy(&area, &start),
            "{:?}, {telemetry}",
            end.stage
        );
        let retries = (stats.interface_retries, stats.late_interface_retries);
        assert_eq!(retries, (1, 1), "{telemetry}");
    }

    /// A cell that runs dry within a step gives the water it held, no more. Both solves have to meet
    /// its balance, and a fast cell that drains below its bed must not draw on a lower dry one.
    #[test]
    fn a_draining_cell_gives_only_the_water_it_held() {
        let (stairs, steep, ridge) = ([2.0, 1.0, 0.0], [4.0, 2.0, 0.0], [1.0, 2.0, 0.0]);
        for (case, first, beds, depths, fast, buffer_rings, retries) in [
            ("fast", 50.0, stairs, [2.0, 0.0, 0.0], &[0, 1, 2][..], 1, 0),
            ("slow", 50.0, steep, [0.5, 0.0, 0.0], &[], 1, 0),
            (
                "fast above dry",
                2000.0,
                ridge,
                [0.0, 2.0, 0.0],
                &[1, 2],
                0,
                1,
            ),
        ] {
            let area = synthetic_strip(&[first, 50.0, 1000.0], &beds, 50.0, 0.03);
            let start: Vec<f64> = beds.iter().zip(depths).map(|(z, h)| z + h).collect();
            let config = ScreeningConfig {
                ratio: 4,
                buffer_rings,
                max_fast_fraction: 1.0,
                ..ScreeningConfig::default()
            };
            let (end, _, stats) = march(
                &area,
                &[],
                still(&area, start.clone()),
                Some(fast),
                [640.0, 1.0, 1e-9],
                1,
                config,
            );
            let (before, after) = (total_volume(&area, &start), total_volume(&area, &end.stage));
            let telemetry = stats.summary_line();
            assert!(
                (after - before).abs() < 1e-7 * before,
                "{case}: {before} -> {after} ft3, {telemetry}"
            );
            // Neither the balance check nor the second look at the interface had to step in.
            assert_eq!(stats.interface_retries, retries, "{case}: {telemetry}");
            assert_eq!(
                stats.late_interface_retries + stats.unsolved_macro_steps + stats.halved_steps,
                0,
                "{case}: {telemetry}"
            );
        }
    }

    /// Steady flow in a channel between two flood plains stays steady. Without the bound the plains
    /// swing against each other until they are feet off.
    #[test]
    fn a_steady_compound_channel_stays_steady() {
        let (columns, dx, slope) = (6, 50.0, 0.001);
        let rows = [0.10, 0.10, 0.035, 0.10, 0.10].map(|n| (50.0, n));
        let area = synthetic_rows(&vec![dx; columns], &rows, |i, j| {
            100.0 - slope * dx * i as f64 - if j == 2 { 6.0 } else { 0.0 }
        });
        let boundaries = [
            BoundaryLine {
                name: "In".to_owned(),
                faces: vec![BoundaryFace {
                    index: 2 * (columns + 1),
                    fraction: 1.0,
                }],
                kind: BoundaryKind::Flow {
                    series: crate::boundary::Hydrograph::from_points(
                        vec![0.0, 1000.0],
                        vec![2100.0, 2100.0],
                    ),
                    energy_slope: slope,
                },
            },
            BoundaryLine {
                name: "Out".to_owned(),
                faces: (0..rows.len())
                    .map(|j| BoundaryFace {
                        index: j * (columns + 1) + columns,
                        fraction: 1.0 / rows.len() as f64,
                    })
                    .collect(),
                kind: BoundaryKind::NormalDepth {
                    energy_slope: slope,
                },
            },
        ];
        let run = |start: Step, seconds: f64, ratio: usize, steps: usize| {
            let config = ScreeningConfig {
                ratio,
                max_fast_fraction: 1.0,
                ..ScreeningConfig::default()
            };
            let controls = [seconds, 1.0, 1e-9];
            march(&area, &boundaries, start, None, controls, steps, config)
        };
        let level =
            (0..columns * rows.len()).map(|cell| 102.0 - slope * dx * (cell % columns) as f64);
        let (steady, ..) = run(still(&area, level.collect()), 60.0, 1, 300);
        let (before, stage) = (total_volume(&area, &steady.stage), steady.stage.clone());
        let (end, gained, stats) = run(steady, 32.0, 4, 100);
        let drift = (stage.iter().zip(&end.stage))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(drift < 1e-6, "drift {drift} ft, {}", stats.summary_line());
        let error = total_volume(&area, &end.stage) - before - gained;
        assert!(error.abs() < 1e-9 * before, "volume error {error} ft^3");
    }

    /// Two equal cells whose storage slope grows tenfold at 1 ft each get 12 ft^3, so nothing flows
    /// between them and both end at 1.07 ft. With a large conductance the slope is a small part of
    /// the matrix diagonal, and a factor kept from below 1 ft cannot see it change.
    #[test]
    fn coarse_solve_refactors_when_a_storage_slope_jumps() {
        let area = kinked_cells(2, 10.0, [10.0, 110.0]);
        for conductance in [0.0, 100.0, 2000.0, 20000.0] {
            let (step, _) = whole_mesh_step(&area, conductance, 12.0, 1e-9, 40)
                .unwrap_or_else(|e| panic!("conductance {conductance}: {e}"));
            for stage in &step.stage {
                assert!(
                    (stage - 1.07).abs() < 1e-9,
                    "conductance {conductance}: stages {:?}, not 1.07 ft",
                    step.stage
                );
            }
        }
    }

    /// A strip of `count` cells, 10 ft by `height`, with the volume `at_1_ft` and `at_2_ft` (ft^3).
    fn kinked_cells(count: usize, height: f64, [at_1_ft, at_2_ft]: [f32; 2]) -> FlowArea {
        let mut area = synthetic_strip(&vec![10.0; count], &vec![0.0; count], height, 0.03);
        let volumes = std::sync::Arc::make_mut(&mut area.tables.cell_volume);
        volumes.ranges = vec![0..3; count];
        volumes.ranges.extend([3..3, 3..3]);
        volumes.values = vec![[0.0, 0.0], [1.0, at_1_ft], [2.0, at_2_ft]];
        area
    }

    /// One second of the whole mesh from a level 0.5 ft, with the same `inflow` (ft^3/s) into both
    /// cells of `area`.
    fn whole_mesh_step(
        area: &FlowArea,
        conductance: f64,
        inflow: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(Step, CoarseSolve), String> {
        let between = if conductance == 0.0 {
            FaceTerm::Closed
        } else {
            FaceTerm::Interior { conductance }
        };
        let controls = StepControls {
            seconds: 1.0,
            theta: 1.0,
            volume_tolerance: tolerance,
            stage_tolerance: tolerance,
            max_iterations,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let mut engine = DiffusionWave::new(area, test_solver()).unwrap();
        let step = engine.step_coarse_with_flux_register(
            &[0.5; 2],
            &[0.5; 2],
            &[false; 2],
            &[],
            &[FaceTerm::Closed, between, FaceTerm::Closed],
            &[inflow; 2],
            controls,
            None,
        )?;
        Ok((step, engine.coarse_solve().clone()))
    }

    /// A solve can stop just below the tolerance it is given, with a kept factor above all. So that a
    /// loose one of the plan does not open the water balance, the solves go on to 1e-6 ft, also past
    /// a low iteration limit of the plan.
    #[test]
    fn solves_go_well_past_a_loose_tolerance() {
        // Both cells fill from 0.5 to 1.36 ft, past a kink where the factor is kept.
        let area = kinked_cells(2, 1000.0, [1e4, 2.4e4]);
        let volume = 2.0 * 1.5e4;
        for max_iterations in [40, 6] {
            let (step, solve) = whole_mesh_step(&area, 100.0, 1e4, 0.01, max_iterations).unwrap();
            assert_eq!(solve.factored_rows, 2, "the factor is kept");
            assert!(step.iterations > 6, "{} corrections", step.iterations);
            assert!(solve.worst.depth_ft < 1e-6, "{:?}", solve.worst);
            assert!(solve.worst.depth_ft > 1e-8, "{:?}", solve.worst);
            let error = total_volume(&area, &step.stage) - volume;
            assert!(error.abs() < 2.0 * 1.4e4 * 1e-6, "{error} ft^3");
            assert!(solve.allowed_ft3 >= error.abs(), "{error} ft^3");
        }
        // A split so short that its interface is not stiff. The last sub-step takes the fast cells
        // 0.01 ft past the kink, where the first correction leaves 0.004 ft.
        let area = kinked_cells(6, 1000.0, [1e4, 2.4e4]);
        let previous = seeded(&area, vec![0.5; 6], &[1]);
        let limits = [1e-6, 1.0, 0.01];
        let config = ScreeningConfig {
            max_fast_fraction: 0.5,
            ..ScreeningConfig::default()
        };
        let (_, stats) = one_step(&area, &[], &previous, &[5.1e9; 6], limits, 2, config).unwrap();
        assert_eq!(stats.multirate_split_steps, 1, "{}", stats.summary_line());
        assert!(
            stats.worst_residual.depth_ft < 1e-6,
            "{}",
            stats.summary_line()
        );
    }

    /// Rain on a deep pool with stiff faces, beside a dry bank. The digits of a stage end before a
    /// residual of 1e-6 ft does. A solve is done there, for the fast cells of a split and for the
    /// whole mesh alike: it must not go on to its iteration limit, drop the split or cut the step.
    /// A plan that asks for more than the digits hold is refused.
    #[test]
    fn rounding_on_a_deep_pool_does_not_stop_a_step() {
        let mut widths = [10.0; 14];
        widths[..6].copy_from_slice(&[10.0, 13.0, 17.0, 11.0, 19.0, 7.0]);
        let beds: Vec<f64> = (0..14)
            .map(|i| if i < 6 { 900.0 } else { 1000.0 })
            .collect();
        let area = synthetic_strip(&widths, &beds, 10.0, 0.03);
        let start: Vec<f64> = beds.iter().map(|&bed| bed.max(990.1)).collect();
        // One step of the whole mesh, and a split with the pool in its fast part: fast faces,
        // sub-steps, seconds, single and split steps taken, rows for one correction of each solve.
        let cases = [
            (&[][..], 1, 10.0, [1, 0], 14),
            (&[2, 4][..], 4, 40.0, [0, 1], 4 * 6),
        ];
        for (fast, substeps, seconds, taken, rows) in cases {
            let previous = seeded(&area, start.clone(), fast);
            let mut rain = [0.0; 14];
            for (rate, width) in rain[..6].iter_mut().zip(widths) {
                *rate = 0.001 * 10.0 * width / seconds;
            }
            let run = |tolerance| {
                let limits = [seconds, 1.0, tolerance];
                let config = ScreeningConfig::default();
                one_step(&area, &[], &previous, &rain, limits, substeps, config)
            };
            let (end, stats) = run(0.01).unwrap();
            let telemetry = stats.summary_line();
            let steps = [stats.coarse_only_steps, stats.multirate_split_steps];
            assert_eq!(steps, taken, "{telemetry}");
            let corrected = stats.factored_rows + stats.back_solved_rows;
            assert!(corrected <= 3 * rows, "{telemetry}");
            assert!(
                stats.worst_residual.depth_ft > 1e-5,
                "rounding is below the aim: {telemetry}"
            );
            for stage in &end.state.stage[..6] {
                assert!((stage - 990.101).abs() < 2e-4, "{:?}", end.state.stage);
            }
            let refused = run(1e-9).err().expect("no digits left for 1e-9 ft");
            assert!(refused.contains("does not solve in steps of"), "{refused}");
        }
    }

    /// At rest but for `fast` faces, whose discharge puts their cells in the fast set.
    fn seeded(area: &FlowArea, stage: Vec<f64>, fast: &[usize]) -> Step {
        let mut state = still(area, stage);
        for &face in fast {
            state.discharge[face] = 1e12;
        }
        state
    }

    /// One macro-step from time 0 in `substeps` parts at `Max Courant = 1`, with `tolerance` on
    /// stage and volume.
    fn one_step(
        area: &FlowArea,
        boundaries: &[BoundaryLine],
        previous: &Step,
        sources: &[f64],
        [seconds, theta, tolerance]: [f64; 3],
        substeps: usize,
        config: ScreeningConfig,
    ) -> Result<(MacroStepResult, MultirateStats), String> {
        let controls = StepControls {
            seconds,
            theta,
            stage_tolerance: tolerance,
            volume_tolerance: tolerance,
            max_iterations: 40,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let mut engine = DiffusionWave::new(area, test_solver()).unwrap();
        let mut forcing = FaceForcing::new(area, boundaries)
            .unwrap()
            .with_theta(theta);
        let mut ws = MultirateWorkspace::new(area, &forcing, config.ratio);
        let result = ws.step_macro(
            area,
            &mut engine,
            &mut forcing,
            previous,
            sources,
            0.0,
            seconds,
            seconds,
            substeps,
            controls,
            1.0,
            1.0,
            true,
            config,
        )?;
        // The iteration record shows the worst row of the whole macro-step, too.
        let worst = ws.stats.worst_residual;
        let recorded = engine.diagnostics().residual;
        assert_eq!(recorded, (worst.depth_ft as f32, worst.cell as i32));
        assert_eq!(result.state.maximum_volume_residual, worst.volume_ft3);
        Ok((result, ws.stats))
    }

    /// A boundary line on the west end of a strip.
    fn west(kind: BoundaryKind) -> [BoundaryLine; 1] {
        [BoundaryLine {
            name: "West".to_owned(),
            faces: vec![BoundaryFace {
                index: 0,
                fraction: 1.0,
            }],
            kind,
        }]
    }

    /// Whatever path a macro-step takes, the boundary volumes it books and the rain are what the
    /// cells gained. A normal-depth outlet runs at one rate for the whole step, so its volume must
    /// not be blended with the previous discharge when `theta < 1`.
    #[test]
    fn booked_boundary_volumes_close_the_balance_on_every_path() {
        let area = synthetic_strip(&[1000.0; 16], &[0.0; 16], 25.0, 0.035);
        let start: Vec<f64> = (0..16).map(|i| 1.0 + 0.01 * i as f64).collect();
        let rain = [0.002; 16];
        let series =
            |from, to| crate::boundary::Hydrograph::from_points(vec![0.0, 10.0], vec![from, to]);
        let lines = [
            west(BoundaryKind::NormalDepth {
                energy_slope: 0.001,
            }),
            west(BoundaryKind::Flow {
                series: series(1.0, 2.0),
                energy_slope: 0.001,
            }),
            west(BoundaryKind::Stage {
                series: series(1.2, 1.5),
                use_initial_stage: false,
            }),
        ];
        // Fast face, sub-steps, largest active part, and the steps taken: one, split, fine.
        let paths: [(&[usize], usize, f64, [usize; 3]); 5] = [
            (&[], 4, 0.45, [1, 0, 0]),
            (&[], 1, 0.45, [1, 0, 0]),
            (&[8], 4, 0.45, [0, 1, 0]),
            (&[1], 4, 0.45, [0, 1, 0]),
            (&[1], 4, 0.0, [0, 0, 1]),
        ];
        for (line, theta) in lines.iter().flat_map(|line| [(line, 0.6), (line, 1.0)]) {
            for (fast, substeps, max_fast_fraction, taken) in paths {
                let previous = seeded(&area, start.clone(), fast);
                let config = ScreeningConfig {
                    max_fast_fraction,
                    ..ScreeningConfig::default()
                };
                let limits = [4.0, theta, 1e-10];
                let (end, stats) =
                    one_step(&area, line, &previous, &rain, limits, substeps, config).unwrap();
                let steps = [
                    stats.coarse_only_steps,
                    stats.multirate_split_steps,
                    stats.fine_fallback_steps,
                ];
                assert_eq!(steps, taken, "{}", stats.summary_line());
                let gained = total_volume(&area, &end.state.stage) - total_volume(&area, &start);
                let booked = end.boundary_volume.inflow_ft3 - end.boundary_volume.outflow_ft3
                    + 4.0 * rain.iter().sum::<f64>();
                assert!(
                    (gained - booked).abs() < 1e-7,
                    "{:?}, theta {theta}, path {taken:?}: gained {gained} ft^3, booked {booked}",
                    line[0].kind
                );
            }
        }
    }

    /// A stage boundary that moves within the macro-step: every fine sub-step reads it at its own
    /// end, the first one too, and water that comes in and leaves again counts on both sides. Fine
    /// steps of the whole mesh are the reference.
    #[test]
    fn sub_steps_follow_a_stage_boundary_that_moves() {
        let area = synthetic_strip(&[1000.0; 16], &[0.0; 16], 25.0, 0.035);
        let start = (0..16).map(|i| 1.0 + 0.01 * i as f64).collect();
        let previous = seeded(&area, start, &[1]);
        // The stage at 0 to 4 s, for four sub-steps of 1 s.
        for levels in [
            [1.0, 1.5, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.5, 0.5, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.5],
        ] {
            let hours = (0..5).map(|second| second as f32 / 3600.0).collect();
            let line = west(BoundaryKind::Stage {
                series: crate::boundary::Hydrograph::from_points(hours, levels.to_vec()),
                use_initial_stage: false,
            });
            let run = |max_fast_fraction| {
                let config = ScreeningConfig {
                    max_fast_fraction,
                    ..ScreeningConfig::default()
                };
                let limits = [4.0, 1.0, 1e-10];
                one_step(&area, &line, &previous, &[0.0; 16], limits, 4, config).unwrap()
            };
            let ((split, taken), (fine, fallen)) = (run(0.45), run(0.0));
            assert_eq!(
                (taken.multirate_split_steps, fallen.fine_fallback_steps),
                (1, 1)
            );
            let volumes = |step: &MacroStepResult| {
                let MacroBoundaryVolume {
                    inflow_ft3,
                    outflow_ft3,
                } = step.boundary_volume;
                [inflow_ft3, outflow_ft3]
            };
            let (split, fine) = (volumes(&split), volumes(&fine));
            assert!(
                split.iter().zip(&fine).all(|(a, b)| (a - b).abs() < 1e-5),
                "{levels:?}: in and out {split:?} ft^3, with fine steps {fine:?}"
            );
        }
    }

    /// A full-mesh step answers for the cells that run dry in it, on the fine-step path and in a
    /// macro-step cut to one step. The default solver leaves the balance of a dry cell out: its
    /// steps make between 1,418 and 2,217 ft^3 of the 1,000 in these strips.
    #[test]
    fn full_mesh_steps_keep_the_water_of_draining_cells() {
        for (first, beds, seconds) in [
            (1000.0, [3.0, 2.0, 1.0], 64.0),
            (200.0, [0.0, 2.0, 3.0], 128.0),
        ] {
            let area = synthetic_strip(&[first, 10.0, 1000.0], &beds, 50.0, 0.03);
            let start = vec![beds[0], beds[1] + 2.0, beds[2]];
            let before = total_volume(&area, &start);
            for (fast, substeps) in [(&[1, 2][..], 4), (&[][..], 1)] {
                let previous = seeded(&area, start.clone(), fast);
                let config = ScreeningConfig {
                    max_fast_fraction: 0.0,
                    ..ScreeningConfig::default()
                };
                let limits = [seconds, 1.0, 1e-9];
                let (end, stats) =
                    one_step(&area, &[], &previous, &[0.0; 3], limits, substeps, config).unwrap();
                assert_eq!(stats.multirate_split_steps, 0);
                let after = total_volume(&area, &end.state.stage);
                assert!(
                    (after - before).abs() < 1e-7 * before,
                    "beds {beds:?}, {substeps} steps: {before} -> {after} ft^3"
                );
            }
        }
    }

    /// An outlet that would take more than its cells hold within one sub-step. That balance has no
    /// solution, so the step is dropped before it posts a flux, and shorter ones are taken until
    /// each has one. Kept instead, the split exports 2,412 ft^3 of the 1,000 and reports no residual.
    #[test]
    fn an_outlet_takes_no_more_water_than_there_is() {
        let mut beds = [3.0; 12];
        beds[10..].fill(0.0);
        let area = synthetic_strip(&[10.0; 12], &beds, 50.0, 0.03);
        let mut outlet = west(BoundaryKind::NormalDepth { energy_slope: 0.01 });
        outlet[0].faces[0].index = 12;
        let start: Vec<f64> = beds.iter().map(|z| z.max(1.0)).collect();
        let fine = "step to 0.0111 h: fine sub-step 1 of 4 did not converge: cell";
        let whole = "step to 0.0111 h: DW coarse multirate volume balance did not converge: cell";
        // Fast face, sub-steps, seconds, the steps dropped (macro-steps, then full-mesh ones), and
        // why the first one was.
        for (fast, substeps, seconds, dropped, reason) in [
            (&[11][..], 4, 4.0, [0, 0], ""),
            (&[11], 4, 40.0, [1, 2], fine),
            (&[], 4, 40.0, [1, 2], whole),
            (&[], 1, 40.0, [0, 4], whole),
        ] {
            let previous = seeded(&area, start.clone(), fast);
            for theta in [0.6, 1.0] {
                let limits = [seconds, theta, 1e-9];
                let config = ScreeningConfig::default();
                let (end, stats) = one_step(
                    &area, &outlet, &previous, &[0.0; 12], limits, substeps, config,
                )
                .unwrap();
                let case = format!(
                    "{fast:?} {seconds} s, theta {theta}: {}",
                    stats.summary_line()
                );
                let left = total_volume(&area, &end.state.stage);
                let error = 1000.0 - left - end.boundary_volume.outflow_ft3;
                assert!(error.abs() < 1e-6, "{error} ft^3 lost, {case}");
                assert_eq!(
                    [stats.unsolved_macro_steps, stats.halved_steps],
                    dropped,
                    "{case}"
                );
                assert_eq!(stats.dropped_rows > 0, dropped != [0, 0], "{case}");
                let first = stats.first_unsolved.unwrap_or_default();
                let named = [10, 11].map(|cell| format!("{reason} {cell}, residual"));
                assert!(
                    reason.is_empty() || named.iter().any(|text| first.starts_with(text)),
                    "{first}"
                );
                // The dry cells solve exactly, so in a split this is the residual of the fine rows.
                assert!(end.state.maximum_volume_residual > 0.0, "{case}");
                assert!(stats.worst_residual.cell >= 10, "{case}");
            }
        }
    }

    /// No step is short enough to take water from a dry cell that none can reach. Every path ends in
    /// an error that names the cell, not in a result.
    #[test]
    fn a_balance_without_a_solution_stops_the_run() {
        let area = synthetic_strip(&[50.0; 6], &[0.0, 0.0, 0.0, 9.0, 0.0, 0.0], 50.0, 0.03);
        let start = vec![1.0, 1.0, 1.0, 9.0, 0.0, 0.0];
        let sink = [0.0, 0.0, 0.0, 0.0, 0.0, -0.5];
        // The sink in the slow part of a split, in a single step and in fine steps of the mesh.
        for (fast, substeps, max_fast_fraction) in [
            (&[1][..], 4, 0.9),
            (&[], 4, 0.9),
            (&[1], 4, 0.0),
            (&[], 1, 0.9),
        ] {
            let previous = seeded(&area, start.clone(), fast);
            let config = ScreeningConfig {
                max_fast_fraction,
                ..ScreeningConfig::default()
            };
            let limits = [8.0, 1.0, 1e-9];
            let step = one_step(&area, &[], &previous, &sink, limits, substeps, config);
            let error = step.err().expect("no step balances the sink");
            assert!(
                error.contains("does not solve") && error.contains("cell 5"),
                "{error}"
            );
        }
    }

    /// Volume tables that start 1 ft below the bed. A cell that drains into that part is raised to
    /// its bed afterwards, which makes water although every solve met its tolerance.
    #[test]
    fn water_made_after_the_solve_is_not_accepted() {
        let mut area = synthetic_strip(&[10.0, 100.0, 1000.0], &[2.0, 1.0, 0.0], 50.0, 0.03);
        let tables = std::sync::Arc::make_mut(&mut area.tables.cell_volume);
        for cell in 0..3 {
            let first = tables.ranges[cell].start;
            tables.values[first][0] -= 1.0;
        }
        // A steady inflow at the lower end: a dropped step must not leave it in the books.
        let mut inflow = west(BoundaryKind::Flow {
            series: crate::boundary::Hydrograph::from_points(vec![0.0, 1.0], vec![0.5, 0.5]),
            energy_slope: 0.001,
        });
        inflow[0].faces[0].index = 3;
        let start = vec![2.5, 1.0, 0.0];
        let before = total_volume(&area, &start);
        // Fast face, sub-steps, largest active part, and the steps dropped as above. The cell that
        // drains is a fast one, a slow one, or in a step of the whole mesh.
        for (fast, substeps, max_fast_fraction, dropped) in [
            (&[1][..], 4, 0.9, [1, 2]),
            (&[2], 4, 0.9, [1, 2]),
            (&[], 4, 0.9, [1, 2]),
            (&[1], 4, 0.0, [0, 2]),
            (&[], 1, 0.9, [0, 4]),
        ] {
            let previous = seeded(&area, start.clone(), fast);
            let config = ScreeningConfig {
                buffer_rings: 0,
                max_fast_fraction,
                ..ScreeningConfig::default()
            };
            let limits = [256.0, 1.0, 1e-9];
            let (end, stats) = one_step(
                &area, &inflow, &previous, &[0.0; 3], limits, substeps, config,
            )
            .unwrap();
            let after = total_volume(&area, &end.state.stage);
            assert_eq!(end.boundary_volume.inflow_ft3, 128.0);
            assert!(
                (after - before - 128.0).abs() < 1e-6,
                "{before} -> {after} ft^3"
            );
            let telemetry = stats.summary_line();
            assert_eq!(
                [stats.unsolved_macro_steps, stats.halved_steps],
                dropped,
                "{telemetry}"
            );
            let reason = stats.first_unsolved.unwrap();
            assert!(reason.contains("the water balance is off by"), "{reason}");
        }
    }

    /// Fine steps on the fallback path are the steps of a run without sub-steps, bit for bit: the
    /// same times, starts and boundary volumes. The inflow line has two faces, whose shares depend
    /// on the flow stage kept from the step before.
    #[test]
    fn fine_fallback_steps_are_single_steps() {
        let rows = [(30.0, 0.03), (50.0, 0.06)];
        let area = synthetic_rows(&[100.0; 8], &rows, |_, j| 0.5 * j as f64);
        let line = [BoundaryLine {
            name: "In".to_owned(),
            faces: [0, 9]
                .map(|index| BoundaryFace {
                    index,
                    fraction: 1.0,
                })
                .to_vec(),
            kind: BoundaryKind::Flow {
                series: crate::boundary::Hydrograph::from_points(
                    vec![0.0, 0.01],
                    vec![90.0, 190.0],
                ),
                energy_slope: 0.001,
            },
        }];
        let start: Vec<f64> = (0..16).map(|cell| 1.0 + 0.1 * (cell % 8) as f64).collect();
        let run = |fast, seconds, steps, max_fast_fraction| {
            let config = ScreeningConfig {
                max_fast_fraction,
                ..ScreeningConfig::default()
            };
            let limits = [seconds, 0.75, 1e-9];
            march(
                &area,
                &line,
                still(&area, start.clone()),
                Some(fast),
                limits,
                steps,
                config,
            )
        };
        let (single, gained, _) = run(&[], 8.0, 4, 0.45);
        let (fine, gained_fine, stats) = run(&[2, 3], 32.0, 1, 0.0);
        assert_eq!(stats.fine_fallback_steps, 1);
        assert_eq!((gained, single.stage), (gained_fine, fine.stage));
        assert_eq!(single.discharge, fine.discharge);
    }

    /// The partition of a step of `seconds` with the cells of the fast faces of `previous` and the
    /// `forced` ones in the active part.
    fn split_for(
        area: &FlowArea,
        forcing: &FaceForcing<'_>,
        previous: &Step,
        [seconds, theta]: [f64; 2],
        forced: &[usize],
    ) -> Box<Partition> {
        let n = previous.stage.len();
        let kind = select_partition(
            area,
            forcing,
            previous,
            theta,
            seconds,
            1.0,
            1.0,
            &[],
            0,
            n,
            forced,
        );
        let PartitionKind::Split(split) = kind else {
            panic!("no split");
        };
        split
    }

    /// One split step straight from the kernel, which neither takes in cells nor tries again. Its
    /// partition is the one for a step 1000 times shorter, so no interface counts as stiff.
    fn split_step(
        area: &FlowArea,
        start: &[f64],
        [fast, forced]: [&[usize]; 2],
        [seconds, theta, tolerance]: [f64; 3],
        substeps: usize,
    ) -> Result<(Step, MultirateStats), Dropped> {
        let previous = seeded(area, start.to_vec(), fast);
        let mut engine = DiffusionWave::new(area, test_solver()).unwrap();
        let mut forcing = FaceForcing::new(area, &[]).unwrap().with_theta(theta);
        forcing
            .update_with_ramp(start, seconds, 1.0, None, theta * seconds, &[])
            .unwrap();
        let partition = split_for(area, &forcing, &previous, [0.001 * seconds, theta], forced);
        let controls = StepControls {
            seconds,
            theta,
            stage_tolerance: tolerance,
            volume_tolerance: tolerance,
            max_iterations: 40,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let mut ws = MultirateWorkspace::new(area, &forcing, substeps);
        let step = ws.run_fluxreg_split_step(
            area,
            &mut engine,
            &mut forcing,
            &previous,
            &vec![0.0; start.len()],
            0.0,
            seconds,
            seconds,
            substeps,
            controls,
            1.0,
            true,
            &partition,
        );
        step.unwrap().map(|step| (step.state, ws.stats))
    }

    /// Two slow plains with one active cell between them, level but for a tiny opposite deviation.
    /// A step multiplies it by `1 - X / A`: a split just below `X = 2 A` is kept, and one just above
    /// it, which would gain energy, is dropped. The partition takes the plains in from `X = A`.
    #[test]
    fn a_split_is_kept_up_to_the_stability_limit_and_not_past_it() {
        // Behind a dry ridge, cells 4 and 5 hold the fast face that a split needs.
        let depth = 1.0 / 1024.0;
        let beds = [-depth, -depth, -depth, 1.0, -depth, -depth];
        let area = synthetic_strip(&[100.0; 6], &beds, 100.0, 0.03);
        let start = [1e-11, 0.0, -1e-11, 1.0, 0.0, 0.0];
        let mut forcing = FaceForcing::new(&area, &[]).unwrap();
        forcing
            .update_with_ramp(&start, 1.0, 1.0, None, 1.0, &[])
            .unwrap();
        let FaceTerm::Interior { conductance } = forcing.terms()[1] else {
            panic!("the plains are wet");
        };
        let seconds = |exchange: f64| exchange * 1e4 / conductance;
        let previous = seeded(&area, start.to_vec(), &[5]);
        for (theta, substeps) in [(1.0, 4), (0.6, 3), (1.0, 2)] {
            let step = |exchange| {
                let limits = [seconds(exchange), theta, 1e-16];
                split_step(&area, &start, [&[5], &[1]], limits, substeps)
            };
            let (end, _) = step(1.998).unwrap();
            let gain = (end.stage[0] - end.stage[2]) / 2e-11;
            assert!((gain + 0.998).abs() < 1e-4, "theta {theta}: gain {gain}");
            let dropped = step(2.002).err();
            assert!(
                matches!(&dropped, Some(Dropped::Interface(cells)) if cells == &[0, 2]),
                "theta {theta}: {dropped:?}"
            );
            for (exchange, active) in [(0.999, &[1, 4, 5][..]), (1.001, &[0, 1, 2, 4, 5])] {
                let limits = [seconds(exchange), theta];
                let split = split_for(&area, &forcing, &previous, limits, &[1]);
                assert_eq!(
                    split.active_cells, active,
                    "theta {theta}, X = {exchange} A"
                );
            }
        }
    }

    /// A thin bank that runs dry into a channel. It cannot give more than it holds, so its
    /// conductance is cut down, and the exchange that counts is the one with the cut. With the full
    /// conductance it would be 40 times the wetted area, and the split would be dropped for nothing.
    #[test]
    fn a_capped_exchange_counts_as_it_is_applied() {
        let area = synthetic_strip(&[10.0, 100.0, 100.0], &[2.0, 0.0, 0.0], 20.0, 0.03);
        let start = [3.0, 0.5, 0.5];
        let mut forcing = FaceForcing::new(&area, &[]).unwrap();
        forcing
            .update_with_ramp(&start, 1.0, 1.0, None, 1.0, &[])
            .unwrap();
        let FaceTerm::Interior { conductance } = forcing.terms()[1] else {
            panic!("the bank is wet");
        };
        let seconds = 1024.0;
        assert!(seconds * conductance > 40.0 * 200.0);
        let limits = [seconds, 1.0, 1e-9];
        let (end, stats) = split_step(&area, &start, [&[2], &[]], limits, 4).unwrap();
        assert!(stats.positivity_caps_applied > 0);
        for (stage, level) in end.stage.iter().zip([2.0, 0.55, 0.55]) {
            assert!((stage - level).abs() < 1e-6, "{:?}", end.stage);
        }
    }
}
