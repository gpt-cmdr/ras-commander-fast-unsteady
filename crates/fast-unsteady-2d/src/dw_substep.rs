//! Experimental refine-downwards diffusion wave. NOT HEC-RAS parity.
//!
//! A trial owns its stages, discharges, rain cursor and boundary memory until
//! every piece succeeds. Only the initial coarse solve uses the native grid
//! selection. A cut here is a prescribed volume, never a pressure coupling.

use super::regions::RegionRun;
use super::{AreaRun, BoundaryKind, Model, RainState, Step, StepControls};
use crate::dw::{FaceTerm, face_discharge};
use crate::forcing::{FaceForcing, VolumeLimit, limited_withdrawal, other_face_inflow};
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use crate::infiltration::PatchLoss;
use crate::mesh::Mesh;
use crate::pieces::Span;
use crate::precipitation::PatchRain;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

pub const KEY: &str = "solver.dw_local_substep";
pub const DIFFERENCE: &str = "Experimental local time refinement toward a time-converged diffusion wave. NOT HEC-RAS parity.";
pub const TOL_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_TOL_FT";
pub const COUNT_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_M";
pub const RINGS_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_RINGS";
pub const FRACTION_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_MAX_FRACTION";
pub const CONVERGENCE_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_CONVERGENCE";
pub const FULL_CLOSURE_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_FULL_CLOSURE";
pub const ESTIMATOR_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_ESTIMATOR";
pub const CUT_GUARD_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_CUT_GUARD";
pub const CUT_ACTION_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_CUT_ACTION";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutGuard {
    Full,
    WetDry,
    Off,
}

impl CutGuard {
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::WetDry => "wet_dry",
            Self::Off => "off",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutAction {
    Drop,
    Keep,
}

impl CutAction {
    pub fn name(self) -> &'static str {
        match self {
            Self::Drop => "drop",
            Self::Keep => "keep",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Estimator {
    Stage,
    Hydraulic,
}

impl Estimator {
    pub fn name(self) -> &'static str {
        match self {
            Self::Stage => "stage",
            Self::Hydraulic => "hydraulic",
        }
    }

    fn rate(self, area: &FlowArea, i: usize, start: f64, end: f64, excess: f64, dt: f64) -> f64 {
        match self {
            Self::Stage => (end - start) / dt,
            Self::Hydraulic => {
                let change = storage(area, i, end).0 - storage(area, i, start).0;
                (change - excess) / (f64::from(area.mesh.cells[i].surface_area) * dt)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Convergence {
    Roundoff,
    Volume,
}

impl Convergence {
    pub fn name(self) -> &'static str {
        match self {
            Self::Roundoff => "roundoff",
            Self::Volume => "volume",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub tol_ft: f64,
    pub count: usize,
    pub rings: usize,
    pub max_fraction: f64,
    pub estimator: Estimator,
    pub full_closure: bool,
    pub convergence: Convergence,
    pub cut_guard: CutGuard,
    pub cut_action: CutAction,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            tol_ft: 0.003,
            count: 8,
            rings: 2,
            max_fraction: 0.05,
            estimator: Estimator::Stage,
            full_closure: true,
            convergence: Convergence::Roundoff,
            cut_guard: CutGuard::Full,
            cut_action: CutAction::Drop,
        }
    }
}

impl Config {
    /// Called only for an explicit grant. Settings alone never activate refinement.
    pub fn from_env() -> Result<Self, String> {
        fn setting<T: std::str::FromStr>(name: &str, default: T) -> Result<T, String> {
            match std::env::var(name) {
                Err(std::env::VarError::NotPresent) => Ok(default),
                Ok(v) if v.is_empty() => Ok(default),
                Ok(v) => v.parse().map_err(|_| format!("invalid {name}")),
                Err(_) => Err(format!("invalid {name}")),
            }
        }
        let defaults = Self::default();
        Self {
            tol_ft: setting(TOL_ENV, defaults.tol_ft)?,
            count: setting(COUNT_ENV, defaults.count)?,
            rings: setting(RINGS_ENV, defaults.rings)?,
            max_fraction: setting(FRACTION_ENV, defaults.max_fraction)?,
            cut_guard: match std::env::var(CUT_GUARD_ENV).as_deref() {
                Err(std::env::VarError::NotPresent) => defaults.cut_guard,
                Ok("full") => CutGuard::Full,
                Ok("wet_dry") => CutGuard::WetDry,
                Ok("off") => CutGuard::Off,
                _ => return Err(format!("{CUT_GUARD_ENV} must be full, wet_dry or off")),
            },
            cut_action: match std::env::var(CUT_ACTION_ENV).as_deref() {
                Err(std::env::VarError::NotPresent) => defaults.cut_action,
                Ok("drop") => CutAction::Drop,
                Ok("keep") => CutAction::Keep,
                _ => return Err(format!("{CUT_ACTION_ENV} must be drop or keep")),
            },
            convergence: match setting(CONVERGENCE_ENV, defaults.convergence.name().to_owned())?
                .as_str()
            {
                "roundoff" => Convergence::Roundoff,
                "volume" => Convergence::Volume,
                _ => return Err(format!("{CONVERGENCE_ENV} must be roundoff or volume")),
            },
            full_closure: match setting(FULL_CLOSURE_ENV, u8::from(defaults.full_closure))? {
                0 => false,
                1 => true,
                _ => return Err(format!("{FULL_CLOSURE_ENV} must be 0 or 1")),
            },
            estimator: match setting(ESTIMATOR_ENV, defaults.estimator.name().to_owned())?.as_str()
            {
                "stage" => Estimator::Stage,
                "hydraulic" => Estimator::Hydraulic,
                _ => return Err(format!("{ESTIMATOR_ENV} must be stage or hydraulic")),
            },
        }
        .checked()
    }

    fn checked(self) -> Result<Self, String> {
        if !(self.tol_ft.is_finite() && self.tol_ft > 0.0) {
            return Err(format!("{TOL_ENV} must be finite and positive"));
        }
        if !(2..=64).contains(&self.count) || !self.count.is_power_of_two() {
            return Err(format!("{COUNT_ENV} must be a power of two from 2 to 64"));
        }
        if !(2..=64).contains(&self.rings) {
            return Err(format!("{RINGS_ENV} must be between 2 and 64"));
        }
        if !(self.max_fraction > 0.0 && self.max_fraction <= 1.0) {
            return Err(format!("{FRACTION_ENV} must be in (0, 1]"));
        }
        Ok(self)
    }
}

impl Model {
    pub(crate) fn check_substep(&self) -> Result<(), String> {
        let mut gaps = Vec::new();
        if self.areas.len() != 1 {
            gaps.push("multiple flow areas");
        }
        if self.areas.iter().any(|area| area.step.theta != 1.0) {
            gaps.push("theta other than 1");
        }
        if !self.same_mesh_links.is_empty() {
            gaps.push("same-mesh connections");
        }
        if !self.mesh_links.is_empty() {
            gaps.push("two-mesh connections");
        }
        if self.pool_connection.is_some() {
            gaps.push("storage-area connections");
        }
        if !self.bridges.is_empty() || self.bridge_trial || !self.bridge_structure_cells.is_empty()
        {
            gaps.push("2D bridges");
        }
        if self.internal_lines.iter().any(|lines| !lines.is_empty()) {
            gaps.push("internal boundary lines");
        }
        if self
            .infiltration
            .iter()
            .flatten()
            .any(|loss| !loss.is_curve_number())
        {
            gaps.push("unsupported infiltration method (only SCS curve number is supported)");
        }
        if self.evapotranspiration.is_some() {
            gaps.push("evapotranspiration");
        }
        if self.restart.is_some() {
            gaps.push("restart input");
        }
        if !gaps.is_empty() {
            return Err(format!("{KEY} excludes {}", gaps.join(", ")));
        }
        Ok(())
    }
}

#[derive(Debug)]
enum Rejection {
    Budget,
    UnsafeBorder,
    FailedSolve(String),
    FrontAtCut,
    Closure(String),
}

impl From<String> for Rejection {
    fn from(error: String) -> Self {
        Self::FailedSolve(error)
    }
}

impl std::fmt::Display for Rejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Budget => "patch exceeds cell budget",
            Self::UnsafeBorder => "cannot clear unsafe border within budget",
            Self::FailedSolve(error) | Self::Closure(error) => error,
            Self::FrontAtCut => "wetting, drying or head reversal reached the cut",
        })
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct DropCounts {
    pub budget: u64,
    pub unsafe_border: u64,
    pub failed_solve: u64,
    pub front_at_cut: u64,
    pub closure: u64,
}

impl DropCounts {
    fn add(&mut self, reason: Rejection, count: u64) {
        let slot = match reason {
            Rejection::Budget => &mut self.budget,
            Rejection::UnsafeBorder => &mut self.unsafe_border,
            Rejection::FailedSolve(_) => &mut self.failed_solve,
            Rejection::FrontAtCut => &mut self.front_at_cut,
            Rejection::Closure(_) => &mut self.closure,
        };
        *slot += count;
    }

    fn total(self) -> u64 {
        self.budget + self.unsafe_border + self.failed_solve + self.front_at_cut + self.closure
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub steps: u64,
    pub full_fallbacks: u64,
    pub dropped_clusters: u64,
    pub dropped_clusters_by_reason: DropCounts,
    pub part_widened_retries: u64,
    pub part_widened_recovered: u64,
    pub cut_hazard_counts: CutHazardCounts,
    pub cut_hazard_accepted_parts: u64,
    pub cut_hazard_accepted_clusters: u64,
    pub max_local_residual_ft: f64,
    pub coarse_steps: u64,
    pub coarse_outer_iterations: u64,
    pub coarse_outer_on_unrefined: u64,
    pub coarse_outer_on_refined: u64,
    pub coarse_inner_iterations: u64,
    pub coarse_inner_on_unrefined: u64,
    pub coarse_inner_on_refined: u64,
    pub fine_substep_solves: u64,
    pub fine_substep_solves_discarded: u64,
    pub widened_steps: u64,
    pub substep_seconds: f64,
    pub substep_forcing_seconds: f64,
    pub substep_assembly_seconds: f64,
    pub substep_solve_seconds: f64,
    pub substep_closure_copy_seconds: f64,
    /// Error marks before the buffer, over all accepted computation intervals.
    pub marked_cell_fraction_mean: f64,
    pub marked_cell_fraction_max: f64,
    pub largest_count: usize,
    pub fraction_mean: f64,
    pub fraction_max: f64,
    /// Sum of absolute storage minus net input over refined intervals (ft³).
    pub mass_closure_ft3: f64,
    pub run_volume_error_ft3: f64,
    pub run_volume_error_acft: f64,
    pub run_volume_error_percent: f64,
    pub unrefined_coarse_balance_error_ft3: f64,
    pub unrefined_coarse_balance_abs_ft3: f64,
}

impl Stats {
    fn record_coarse(&mut self, diagnostic: super::AreaIteration, refined: bool) {
        let outer = diagnostic.outer as u64;
        let inner = diagnostic.inner as u64;
        self.coarse_outer_iterations += outer;
        self.coarse_inner_iterations += inner;
        if refined {
            self.coarse_outer_on_refined += outer;
            self.coarse_inner_on_refined += inner;
        } else {
            self.coarse_outer_on_unrefined += outer;
            self.coarse_inner_on_unrefined += inner;
        }
    }

    pub(super) fn unrefined_balance(
        &mut self,
        area: &FlowArea,
        before: &Step,
        after: &Step,
        net_in: f64,
    ) {
        let change: f64 = before
            .stage
            .iter()
            .zip(&after.stage)
            .enumerate()
            .map(|(i, (&a, &b))| storage(area, i, b).0 - storage(area, i, a).0)
            .sum();
        let error = change - net_in;
        self.unrefined_coarse_balance_error_ft3 += error;
        self.unrefined_coarse_balance_abs_ft3 += error.abs();
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Copy,
    Forcing,
    Assembly,
    Solve,
}

/// A single running clock partitions the time, including discarded attempts.
struct Timer {
    started: Instant,
    last: Instant,
    phase: Phase,
    elapsed: [Duration; 4],
}

impl Timer {
    fn new() -> Self {
        let started = Instant::now();
        Self {
            started,
            last: started,
            phase: Phase::Copy,
            elapsed: [Duration::ZERO; 4],
        }
    }

    fn switch(&mut self, next: Phase) {
        let now = Instant::now();
        self.elapsed[self.phase as usize] += now - self.last;
        self.phase = next;
        self.last = now;
    }

    fn finish(mut self, stats: &mut Stats) {
        self.switch(Phase::Copy);
        stats.substep_closure_copy_seconds += self.elapsed[Phase::Copy as usize].as_secs_f64();
        stats.substep_forcing_seconds += self.elapsed[Phase::Forcing as usize].as_secs_f64();
        stats.substep_assembly_seconds += self.elapsed[Phase::Assembly as usize].as_secs_f64();
        stats.substep_solve_seconds += self.elapsed[Phase::Solve as usize].as_secs_f64();
        stats.substep_seconds += self.started.elapsed().as_secs_f64();
        // Account for rounding when summing independent floating-point counters.
        stats.substep_seconds = stats.substep_seconds.max(
            stats.substep_forcing_seconds
                + stats.substep_assembly_seconds
                + stats.substep_solve_seconds
                + stats.substep_closure_copy_seconds,
        );
    }
}

pub(super) struct Refiner<'a> {
    config: Config,
    scratch: Option<Trial<'a>>,
    local: Vec<usize>,
    rates: Vec<f64>,
    errors: Vec<f64>,
    seen: Vec<bool>,
    depth: Vec<usize>,
    dropped: Vec<bool>,
    inside: Vec<bool>,
    previous_rate: Vec<f64>,
    pub(super) perimeter: Option<Vec<[f64; 3]>>,
}

fn storage(area: &FlowArea, cell: usize, z: f64) -> (f64, f64) {
    cell_storage(
        area.tables.cell_volume.curve(cell),
        f64::from(area.mesh.cells[cell].surface_area),
        z,
    )
}

fn other(mesh: &Mesh, face: usize, cell: usize) -> usize {
    let [a, b] = mesh.faces[face].cells;
    if cell == a { b } else { a }
}

#[derive(Default)]
struct Region {
    inside: Vec<bool>,
    cells: Vec<usize>,
    marked: usize,
    widened: bool,
    admitted: u64,
    // One representative per admitted raw cluster, even if buffers overlap.
    seeds: Vec<usize>,
    budget: usize,
    lines: Vec<Vec<usize>>,
    at_cell: HashMap<usize, Vec<usize>>,
    dropped: DropCounts,
}

impl Region {
    fn full(n: usize) -> Self {
        Self {
            inside: vec![true; n],
            cells: (0..n).collect(),
            ..Self::default()
        }
    }
}

#[derive(Default)]
struct Part {
    cells: Vec<usize>,
    admitted_clusters: u64,
}

impl Region {
    /// Assign owners through interior faces and atomic lines. Keep the
    /// selection order within each part so another part cannot perturb its
    /// row order. Reuse the ring-depth buffer and the one mesh-wide mask.
    fn parts(&self, mesh: &Mesh, owner: &mut [usize]) -> Vec<Part> {
        let mut parts = Vec::new();
        let mut lines = HashSet::new();
        let mut stack = Vec::new();
        owner.fill(0);
        for &seed in &self.cells {
            if owner[seed] != 0 {
                continue;
            }
            parts.push(Part::default());
            stack.push(seed);
            while let Some(i) = stack.pop() {
                if owner[i] != 0 {
                    continue;
                }
                owner[i] = parts.len();
                for entry in mesh.cell_faces(i) {
                    let j = other(mesh, entry.face, i);
                    if j < owner.len() && self.inside[j] && owner[j] == 0 {
                        stack.push(j);
                    }
                }
                if let Some(ids) = self.at_cell.get(&i) {
                    for &line in ids {
                        if lines.insert(line) {
                            stack.extend_from_slice(&self.lines[line]);
                        }
                    }
                }
            }
        }
        for &i in &self.cells {
            parts[owner[i] - 1].cells.push(i);
        }
        for &seed in &self.seeds {
            parts[owner[seed] - 1].admitted_clusters += 1;
        }
        debug_assert_eq!(
            parts.iter().map(|p| p.admitted_clusters).sum::<u64>(),
            self.admitted
        );
        parts
    }

    /// Plan all additions before touching the mask or ownership. A failed
    /// expansion leaves the running trial intact for the diagnostic keep mode.
    fn widening(
        &self,
        border: &Border<'_>,
        offending: &[usize],
        owner: &[usize],
        blocked: &[bool],
        free: usize,
    ) -> Option<Vec<usize>> {
        if free == 0 {
            return None;
        }
        let id = owner[self.cells[0]];
        let mesh = &border.area.mesh;
        let mut queue: VecDeque<_> = offending.iter().map(|&i| (i, 0)).collect();
        let mut extra = Vec::new();
        let mut added = HashSet::new();
        let mut lines = HashSet::new();
        while !queue.is_empty() {
            let first = extra.len();
            while let Some((i, _)) = queue.pop_front() {
                if owner[i] == id || !added.insert(i) {
                    continue;
                }
                if extra.len() == free || blocked[i] || owner[i] != 0 {
                    return None;
                }
                // Even adjacency would couple two parts through an interior face.
                for entry in mesh.cell_faces(i) {
                    let j = other(mesh, entry.face, i);
                    if j < owner.len() && owner[j] != 0 && owner[j] != id {
                        return None;
                    }
                }
                extra.push(i);
                if let Some(ids) = self.at_cell.get(&i) {
                    for &line in ids {
                        if lines.insert(line) {
                            queue.extend(self.lines[line].iter().map(|&cell| (cell, 0)));
                        }
                    }
                }
            }
            // As in selection, only new rows can expose a new cut. Every
            // pass consumes budget or terminates, including on cyclic lines.
            for &i in &extra[first..] {
                border.expand_unsafe_border(
                    |j| self.inside[j] || added.contains(&j),
                    i,
                    &mut queue,
                );
            }
        }
        (!extra.is_empty()).then_some(extra)
    }

    fn add_cells(&mut self, extra: Vec<usize>, owner: &mut [usize]) {
        let id = owner[self.cells[0]];
        for i in extra {
            owner[i] = id;
            self.inside[i] = true;
            self.cells.push(i);
        }
    }
}

/// Connected components of the raw marks, before adding any buffers.
/// The lowest cell index breaks ties between equal peaks.
fn clusters(mesh: &Mesh, errors: &[f64], tol: f64, seen: &mut [bool]) -> Vec<(f64, Vec<usize>)> {
    seen.fill(false);
    let mut groups = Vec::new();
    for (seed, &error) in errors.iter().enumerate() {
        if seen[seed] || error <= tol {
            continue;
        }
        let mut peak = error;
        let mut cells = vec![seed];
        seen[seed] = true;
        let mut pos = 0;
        while pos < cells.len() {
            let i = cells[pos];
            pos += 1;
            for entry in mesh.cell_faces(i) {
                let j = other(mesh, entry.face, i);
                if j < seen.len() && !seen[j] && errors[j] > tol {
                    seen[j] = true;
                    peak = peak.max(errors[j]);
                    cells.push(j);
                }
            }
        }
        groups.push((peak, cells));
    }
    groups.sort_unstable_by(|(a, x), (b, y)| b.total_cmp(a).then_with(|| x[0].cmp(&y[0])));
    groups
}

/// Each fine piece counts each triggered condition at most once across its faces.
#[derive(Default, Clone, Copy, Debug)]
pub struct CutHazardCounts {
    pub cell_wet_dry: u64,
    pub face_open_close: u64,
    pub opposing_start_head: u64,
    pub opposing_end_head: u64,
}

#[derive(Default, Clone, Copy)]
struct CutHazard(u8);

impl CutHazard {
    const CELL: u8 = 1;
    const FACE: u8 = 2;
    const START: u8 = 4;
    const END: u8 = 8;

    fn any(self) -> bool {
        self.0 != 0
    }

    fn record(self, counts: &mut CutHazardCounts) {
        counts.cell_wet_dry += u64::from(self.0 & Self::CELL != 0);
        counts.face_open_close += u64::from(self.0 & Self::FACE != 0);
        counts.opposing_start_head += u64::from(self.0 & Self::START != 0);
        counts.opposing_end_head += u64::from(self.0 & Self::END != 0);
    }
}

/// Positive discharge runs from a to b. Only the two head tests depend
/// on the transferred volume. An opening ridge matters even at zero Q.
fn cut_hazard(
    area: &FlowArea,
    face: usize,
    start: &[f64],
    end: impl Fn(usize) -> f64,
    volume: f64,
    tolerance: f64,
    guard: CutGuard,
) -> CutHazard {
    if guard == CutGuard::Off {
        return CutHazard::default();
    }
    let mesh = &area.mesh;
    let [a, b] = mesh.faces[face].cells;
    let invert = f64::from(mesh.faces[face].minimum_elevation);
    let changes_wetness = |i: usize| {
        let bed = f64::from(mesh.cells[i].minimum_elevation);
        (start[i] > bed) != (end(i) > bed)
    };
    let mut flags = 0;
    if changes_wetness(a) || changes_wetness(b) {
        flags |= CutHazard::CELL;
    }
    if (start[a].max(start[b]) > invert) != (end(a).max(end(b)) > invert) {
        flags |= CutHazard::FACE;
    }
    if guard == CutGuard::WetDry {
        return CutHazard(flags);
    }
    let opposing =
        |head: f64| (volume > 0.0 && head < -tolerance) || (volume < 0.0 && head > tolerance);
    let before = opposing(start[a] - start[b]);
    let after = opposing(end(a) - end(b));
    if (before || after)
        && volume.abs()
            > 0.01
                * storage(area, a, start[a])
                    .0
                    .min(storage(area, b, start[b]).0)
    {
        if before {
            flags |= CutHazard::START;
        }
        if after {
            flags |= CutHazard::END;
        }
    }
    CutHazard(flags)
}

struct Border<'a> {
    area: &'a FlowArea,
    stage_tolerance: f64,
    start: &'a [f64],
    coarse: &'a Step,
    dt: f64,
    config: Config,
}

struct Selection<'a> {
    border: Border<'a>,
    budget: usize,
    errors: &'a [f64],
    lines: Vec<Vec<usize>>,
    at_cell: HashMap<usize, Vec<usize>>,
    // Largest remaining ring depth already propagated from each cell, plus
    // one (zero means unseen). Shared by overlapping buffers.
    depth: &'a mut [usize],
    dropped: &'a mut [bool],
}

impl Border<'_> {
    // Sum outward faces before testing coverage. Two individually affordable
    // cuts on one cell can still overdraw that cell together.
    fn expand_unsafe_border(
        &self,
        inside: impl Fn(usize) -> bool,
        i: usize,
        queue: &mut VecDeque<(usize, usize)>,
    ) {
        let mesh = &self.area.mesh;
        let mut outward = 0.0;
        let mut exchange = 0.0;
        let mut divergence = 0.0;
        for entry in mesh.cell_faces(i) {
            let j = other(mesh, entry.face, i);
            let v = f64::from(entry.orientation) * self.coarse.discharge[entry.face] * self.dt;
            divergence += v;
            if j >= mesh.physical_cell_count || inside(j) {
                continue;
            }
            // Compare both sides at the coarse endpoint. The exterior
            // stage held for the forcing stencil is from a different time.
            if cut_hazard(
                self.area,
                entry.face,
                self.start,
                |cell| self.coarse.stage[cell],
                self.coarse.discharge[entry.face] * self.dt,
                self.stage_tolerance,
                self.config.cut_guard,
            )
            .any()
            {
                queue.push_back((j, 0));
            }
            outward += v.max(0.0);
            exchange += v.abs();
        }
        if exchange == 0.0 {
            return;
        }
        let volume = storage(self.area, i, self.start[i]).0;
        if outward / self.config.count as f64 >= volume
            || exchange > 0.5 * volume
            || divergence.abs() > 0.25 * volume
        {
            for entry in mesh.cell_faces(i) {
                let j = other(mesh, entry.face, i);
                if j < mesh.physical_cell_count && !inside(j) {
                    queue.push_back((j, 0));
                }
            }
        }
    }
}

impl Selection<'_> {
    /// Grow a candidate in place. Shared cells cost nothing. On rejection
    /// roll back exactly the additions and any increased buffer depths.
    fn admit(&mut self, region: &mut Region, seeds: &[usize]) -> Result<(), Rejection> {
        let mesh = &self.border.area.mesh;
        let checkpoint = region.cells.len();
        let mut check = checkpoint;
        let mut widened = false;
        let mut undo = Vec::new();
        let mut included = HashSet::new();
        let mut queue: VecDeque<_> = seeds
            .iter()
            .map(|&i| (i, self.border.config.rings))
            .collect();
        loop {
            while let Some((i, mut rings)) = queue.pop_front() {
                if i >= region.inside.len() {
                    continue;
                }
                // A buffer that reaches another seed covers that whole
                // connected component, never a fragment of a dropped one.
                if self.errors[i] > self.border.config.tol_ft {
                    rings = self.border.config.rings;
                }
                if self.depth[i] > rings {
                    continue;
                }
                if !region.inside[i] {
                    if region.cells.len() == self.budget || self.dropped[i] {
                        for j in region.cells.drain(checkpoint..) {
                            region.inside[j] = false;
                        }
                        for (j, depth) in undo.into_iter().rev() {
                            self.depth[j] = depth;
                        }
                        return Err(if widened {
                            Rejection::UnsafeBorder
                        } else {
                            Rejection::Budget
                        });
                    }
                    region.inside[i] = true;
                    region.cells.push(i);
                    // The first buffer ring reaches lines adjacent to a
                    // mark. A later buffer or safety extension may also
                    // touch a line. In every case include it atomically.
                    if let Some(lines) = self.at_cell.get(&i) {
                        for &line in lines {
                            if !included.insert(line) {
                                continue;
                            }
                            for &j in &self.lines[line] {
                                queue.push_back((j, self.border.config.rings));
                            }
                        }
                    }
                }
                undo.push((i, self.depth[i]));
                self.depth[i] = rings + 1;
                if rings > 0 {
                    for entry in mesh.cell_faces(i) {
                        queue.push_back((other(mesh, entry.face, i), rings - 1));
                    }
                }
            }
            // Adding cells can only remove cut faces from previously safe
            // rows. Test just the new rows, widening only offenders.
            while check < region.cells.len() {
                let i = region.cells[check];
                check += 1;
                self.border
                    .expand_unsafe_border(|j| region.inside[j], i, &mut queue);
                widened |= !queue.is_empty();
            }
            if queue.is_empty() {
                region.widened |= widened;
                return Ok(());
            }
        }
    }
}

impl Refiner<'_> {
    pub(super) fn new(config: Config) -> Self {
        Self {
            config,
            scratch: None,
            local: Vec::new(),
            rates: Vec::new(),
            errors: Vec::new(),
            seen: Vec::new(),
            depth: Vec::new(),
            dropped: Vec::new(),
            inside: Vec::new(),
            previous_rate: Vec::new(),
            perimeter: None,
        }
    }

    fn select(
        &mut self,
        model: &Model,
        start: &[f64],
        coarse: &Step,
        dt: f64,
        rates: &[f64],
    ) -> Region {
        let area = &model.geometry.areas[0];
        let mesh = &area.mesh;
        // No preceding accepted slope on the first interval.
        let errors = &mut self.errors;
        errors.clear();
        errors.extend(
            rates
                .iter()
                .zip(&self.previous_rate)
                .map(|(rate, old)| (rate - old).abs() * dt * 0.5),
        );
        if !errors.iter().any(|&e| e > self.config.tol_ft) {
            return Region::default();
        }
        let active = start
            .iter()
            .enumerate()
            .filter(|&(i, z)| z.max(coarse.stage[i]) > f64::from(mesh.cells[i].minimum_elevation))
            .count();
        let n = start.len();
        self.depth.resize(n, 0);
        self.depth.fill(0);
        self.seen.resize(n, false);
        self.dropped.resize(n, false);
        self.dropped.fill(false);
        self.inside.resize(n, false);
        self.inside.fill(false);
        let mut selection = Selection {
            border: Border {
                area,
                stage_tolerance: model.areas[0].step.stage_tolerance,
                start,
                coarse,
                dt,
                config: self.config,
            },
            budget: (active as f64 * self.config.max_fraction).ceil() as usize,
            errors,
            lines: Vec::new(),
            at_cell: HashMap::new(),
            depth: &mut self.depth,
            dropped: &mut self.dropped,
        };
        for (idx, line) in model.boundaries[0].iter().enumerate() {
            let mut cells = Vec::new();
            for face in &line.faces {
                if let Some((i, _)) = mesh.boundary_cell(face.index) {
                    selection.at_cell.entry(i).or_default().push(idx);
                    cells.push(i);
                }
            }
            selection.lines.push(cells);
        }
        let mut region = Region {
            inside: std::mem::take(&mut self.inside),
            ..Region::default()
        };
        for (_, seeds) in clusters(mesh, errors, self.config.tol_ft, &mut self.seen) {
            region.marked += seeds.len();
            if !region.inside[seeds[0]]
                && let Err(reason) = selection.admit(&mut region, &seeds)
            {
                region.dropped.add(reason, 1);
                for i in seeds {
                    selection.dropped[i] = true;
                }
            } else {
                region.admitted += 1;
                region.seeds.push(seeds[0]);
            }
        }
        region.budget = selection.budget;
        region.lines = selection.lines;
        region.at_cell = selection.at_cell;
        region
    }
}

/// Local indices in the compact upper triangle. Only interior faces have
/// off-diagonals. Multiple faces between the same cells share one slot.
struct Edge {
    face: usize,
    row: usize,
    sign: f64,
    neighbor: Option<(usize, usize)>,
}

struct Grid<'a> {
    region: &'a Region,
    matrix: CsrMatrix,
    local: &'a [usize],
    timer: &'a mut Timer,
    rhs: Vec<f64>,
    delta: Vec<f64>,
    target: Vec<f64>,
    edges: Vec<Edge>,
    border: Vec<f64>,
    cut_faces: Vec<usize>,
    max_depth_residual: (f64, i32),
    solver: Box<dyn LinearSolver>,
    one_shot: bool,
}

impl<'a> Grid<'a> {
    fn new(
        run: &AreaRun<'_>,
        region: &'a Region,
        coarse: &Step,
        (dt, m): (f64, usize),
        full_closure: bool,
        local: &'a mut [usize],
        timer: &'a mut Timer,
    ) -> Result<Self, String> {
        timer.switch(Phase::Assembly);
        let mesh = &run.geometry.mesh;
        let n = region.cells.len();

        for (row, &cell) in region.cells.iter().enumerate() {
            local[cell] = row;
        }
        let mut pattern = CsrPattern {
            n,
            row_ptr: vec![0],
            col_idx: Vec::new(),
        };
        let mut edges = Vec::new();
        let mut border = vec![0.0; n];
        let mut cut_faces = Vec::new();
        let mut columns = Vec::new();
        for (row, &cell) in region.cells.iter().enumerate() {
            pattern.col_idx.push(row);
            columns.clear();
            for entry in mesh.cell_faces(cell) {
                let face = entry.face;
                let sign = f64::from(entry.orientation);
                let j = other(mesh, face, cell);
                match local.get(j).copied() {
                    None => edges.push(Edge {
                        face,
                        row,
                        sign,
                        neighbor: None,
                    }),
                    Some(_) if !region.inside[j] => {
                        cut_faces.push(face);
                        // Exactly the coarse volume, divided by a power of two.
                        border[row] -= sign * (coarse.discharge[face] * dt) / m as f64;
                    }
                    Some(col) if col > row => columns.push((col, face, entry.orientation)),
                    _ => {}
                }
            }
            columns.sort_unstable();
            for &(col, face, orientation) in &columns {
                if pattern.col_idx.last() != Some(&col) {
                    pattern.col_idx.push(col);
                }
                edges.push(Edge {
                    face,
                    row,
                    sign: f64::from(orientation),
                    neighbor: Some((col, pattern.col_idx.len() - 1)),
                });
            }
            pattern.row_ptr.push(pattern.col_idx.len());
        }
        timer.switch(Phase::Solve);
        let mut solver = run.engine.refinement_solver()?;
        // Reproduce the original local solve order in whole-mesh diagnostics.
        // A one-shot solve may split components using the current nonzero
        // values. Full retries have always reused the symbolic analysis.
        let one_shot = full_closure && n != mesh.physical_cell_count;
        if !one_shot {
            solver.analyze(&pattern).map_err(|e| e.to_string())?;
        }
        timer.switch(Phase::Assembly);
        let matrix = CsrMatrix {
            values: vec![0.0; pattern.nnz()],
            pattern,
        };
        Ok(Self {
            region,
            matrix,
            local,
            timer,
            rhs: vec![0.0; n],
            delta: vec![0.0; n],
            target: vec![0.0; n],
            edges,
            border,
            cut_faces,
            max_depth_residual: (0.0, -1),
            solver,
            one_shot,
        })
    }

    /// Storage is piecewise linear. Newton's matrix is the storage slope
    /// plus the pressure Laplacian, with coefficients frozen at piece start.
    /// Recompute the actual balance after every solve, including dry cells.
    fn solve(
        &mut self,
        area: &FlowArea,
        state: &mut Step,
        (terms, limits): (&[FaceTerm], &[VolumeLimit]),
        rates: &[f64],
        (controls, convergence): (StepControls, Convergence),
        reference: &mut [f64],
    ) -> Result<(), String> {
        let dt = controls.seconds;
        let cells = &self.region.cells;
        self.timer.switch(Phase::Assembly);
        let (rhs, delta, target) = (&mut self.rhs, &mut self.delta, &mut self.target);
        for (row, &i) in cells.iter().enumerate() {
            target[row] = storage(area, i, state.stage[i]).0 + rates[i] * dt + self.border[row];
        }
        let diag = &self.matrix.pattern.row_ptr;
        let mut correction = 0.0_f64;
        for it in 0..=controls.max_iterations {
            self.matrix.values.fill(0.0);
            for (row, &i) in cells.iter().enumerate() {
                let (volume, slope) = storage(area, i, state.stage[i]);
                rhs[row] = target[row] - volume;
                self.matrix.values[diag[row]] = slope;
            }
            for edge in &self.edges {
                let term = terms[edge.face];
                let q = face_discharge(&area.mesh, &state.stage, edge.face, term);
                state.discharge[edge.face] = q;
                let v = edge.sign * q * dt;
                let weight = match term {
                    FaceTerm::Interior { conductance } | FaceTerm::Stage { conductance, .. } => {
                        dt * conductance
                    }
                    _ => 0.0,
                };
                rhs[edge.row] -= v;
                self.matrix.values[diag[edge.row]] += weight;
                if let Some((col, slot)) = edge.neighbor {
                    rhs[col] += v;
                    self.matrix.values[diag[col]] += weight;
                    self.matrix.values[slot] -= weight;
                }
            }
            // Re-evaluate R2 after assembling the current face flows.
            // Other-face inflow includes the prescribed coarse Q on cuts.
            for limit in limits {
                let incoming =
                    other_face_inflow(&area.mesh, limit.cell, limit.face, &state.discharge);
                let q = limit.sign * limited_withdrawal(limit.wanted, limit.volume_rate, incoming);
                let old = std::mem::replace(&mut state.discharge[limit.face], q);
                rhs[self.local[limit.cell]] -= dt * limit.sign * (q - old);
            }
            let mut balanced = true;
            let mut residual = 0.0_f64;
            let mut depth_residual = (0.0, -1);
            for (row, &i) in cells.iter().enumerate() {
                let z = state.stage[i];
                let surface = f64::from(area.mesh.cells[i].surface_area);
                let scale = (z.abs().max(1.0) * self.matrix.values[diag[row]]).max(surface);
                let roundoff = 32.0 * f64::EPSILON * scale;
                let error = rhs[row].abs();
                if !error.is_finite()
                    || !z.is_finite()
                    || z < f64::from(area.mesh.cells[i].minimum_elevation)
                {
                    return Err(format!("invalid or below-bed trial in cell {i}"));
                }
                balanced &= (convergence == Convergence::Volume || error <= roundoff)
                    && error <= controls.volume_tolerance * surface;
                residual = residual.max(error);
                crate::dw::update_maximum(&mut depth_residual, error / surface, i);
            }
            if balanced && correction <= controls.stage_tolerance {
                if depth_residual.0 > self.max_depth_residual.0 || self.max_depth_residual.1 < 0 {
                    self.max_depth_residual = depth_residual;
                }
                state.maximum_volume_residual = state.maximum_volume_residual.max(residual);
                return Ok(());
            }
            if it == controls.max_iterations {
                break;
            }
            self.timer.switch(Phase::Solve);
            // Count attempts even when this solve or a later guard rejects the trial.
            state.iterations += 1;
            if self.one_shot {
                self.solver
                    .analyze_and_factor_solve(&self.matrix, rhs, delta)
            } else {
                self.solver.factor_solve_analyzed(&self.matrix, rhs, delta)
            }
            .map_err(|e| e.to_string())?;
            self.timer.switch(Phase::Assembly);
            correction = 0.0;
            for (row, &i) in cells.iter().enumerate() {
                reference[i] = state.stage[i];
                state.stage[i] += delta[row];
                correction = correction.max(delta[row].abs());
            }
        }
        Err("implicit volume solve did not converge".into())
    }
}

enum Observer {
    Line(usize, f64),
    Perimeter(usize, f64),
}

/// Integrated changes to the two directions of flow. Netting first would
/// lose a flow reversal on a calibration perimeter.
#[derive(Default)]
struct FaceDelta {
    face: usize,
    positive: f64,
    negative: f64,
}

impl FaceDelta {
    fn add(&mut self, fine: f64, coarse: f64, dt: f64) {
        self.positive += (fine.max(0.0) - coarse.max(0.0)) * dt;
        self.negative += ((-fine).max(0.0) - (-coarse).max(0.0)) * dt;
    }
}

struct Trial<'a> {
    state: Step,
    reference: Vec<f64>,
    forcing: FaceForcing<'a>,
    rain: Option<PatchRain>,
    loss: Option<PatchLoss<'a>>,
    depths: Vec<f64>,
    rates: Vec<f64>,
    inflow: f64,
    outflow: f64,
    rain_volume: f64,
    excess: Vec<f64>,
    withdrawn: f64,
    max_depth_residual: (f64, i32),
    mass_error: f64,
    observers: HashMap<usize, Vec<Observer>>,
    deltas: Vec<FaceDelta>,
    offending: Vec<usize>,
    hazards: CutHazard,
    reference_volumes: Vec<f64>,
    perimeter: Option<Vec<[f64; 3]>>,
}

impl<'a> Trial<'a> {
    fn new(run: &AreaRun<'a>, model: &Model) -> Result<Self, String> {
        let n = run.geometry.mesh.physical_cell_count;
        let mut observers = HashMap::<usize, Vec<Observer>>::new();
        if let Some(regions) = &model.calibration {
            for (face, i, sign) in regions.refinement_faces() {
                observers
                    .entry(face)
                    .or_default()
                    .push(Observer::Perimeter(i, sign));
            }
        }
        if let Some(locations) = run.reference {
            for (i, line) in locations.lines.iter().enumerate() {
                for (face, sign) in line.signed_faces() {
                    observers
                        .entry(face)
                        .or_default()
                        .push(Observer::Line(i, sign));
                }
            }
        }
        Ok(Self {
            state: Step {
                stage: vec![0.0; n],
                discharge: vec![0.0; run.geometry.mesh.faces.len()],
                iterations: 0,
                maximum_volume_residual: 0.0,
            },
            reference: vec![0.0; n],
            forcing: run.forcing.refinement_trial()?,
            rain: None,
            loss: None,
            depths: vec![0.0; n],
            rates: vec![0.0; n],
            inflow: 0.0,
            outflow: 0.0,
            rain_volume: 0.0,
            excess: vec![0.0; n],
            withdrawn: 0.0,
            max_depth_residual: (0.0, -1),
            mass_error: 0.0,
            observers,
            deltas: Vec::new(),
            offending: Vec::new(),
            hazards: CutHazard::default(),
            reference_volumes: vec![0.0; run.reference.map_or(0, |r| r.lines.len())],
            perimeter: None,
        })
    }

    /// One coarse baseline for the interval plus deltas on accepted faces.
    fn finish_outputs(&mut self, interval: &Interval<'_, '_>, deltas: &[FaceDelta]) {
        let coarse = &interval.coarse.discharge;
        let dt = interval.span.seconds;
        if let Some(locations) = interval.run.reference {
            self.reference_volumes.fill(0.0);
            locations.accumulate_volumes(&mut self.reference_volumes, coarse, dt);
        }
        self.perimeter = interval.model.calibration.as_ref().map(|regions| {
            let mut run = RegionRun::start(regions);
            run.step_swe(coarse, (&[], &[]), dt);
            run.totals()
        });
        for d in deltas {
            for observer in &self.observers[&d.face] {
                match *observer {
                    Observer::Line(i, sign) => {
                        self.reference_volumes[i] += sign * (d.positive - d.negative)
                    }
                    Observer::Perimeter(i, sign) => {
                        let row = &mut self.perimeter.as_mut().unwrap()[i];
                        let (inflow, outflow) = if sign > 0.0 {
                            (d.negative, d.positive)
                        } else {
                            (d.positive, d.negative)
                        };
                        row[0] += inflow;
                        row[1] += outflow;
                    }
                }
            }
        }
    }

    /// Read the fine flows on selected lines or the retained coarse
    /// flows on the complement. Every line belongs to just one clock.
    fn book_lines(&mut self, model: &Model, coarse: Option<&Step>, dt: f64) {
        let mesh = &model.geometry.areas[0].mesh;
        let selected = self.forcing.refinement_lines();
        let lines = &model.boundaries[0];
        let discharge = &coarse.unwrap_or(&self.state).discharge;
        let count = if coarse.is_some() {
            lines.len()
        } else {
            selected.len()
        };
        for j in 0..count {
            let line = if coarse.is_some() {
                if selected.binary_search(&j).is_ok() {
                    continue;
                }
                &lines[j]
            } else {
                &lines[selected[j]]
            };
            for face in &line.faces {
                let (_, sign) = mesh.boundary_cell(face.index).unwrap();
                let v = f64::from(sign) * discharge[face.index] * dt;
                if v < 0.0 {
                    self.inflow -= v;
                } else if matches!(line.kind, BoundaryKind::Flow { .. }) {
                    self.withdrawn += v;
                } else {
                    self.outflow += v;
                }
            }
        }
    }

    fn finish_balance(
        &mut self,
        interval: &Interval<'_, '_>,
        region: &Region,
        exterior_rain: f64,
        full_closure: bool,
    ) -> Result<f64, String> {
        let dt = interval.span.seconds;
        if full_closure {
            // Match the original whole-mesh ledger bit for bit. Start with
            // the fine rain and add each exterior cell in mesh order.
            for (i, &inside) in region.inside.iter().enumerate() {
                if !inside {
                    self.rain_volume += interval.run.sources[i] * dt;
                }
            }
            self.book_lines(interval.model, Some(interval.coarse), dt);
            self.closure(interval, region, 0.0, true)
        } else {
            // Each accepted part passed its own cut-inclusive check.
            let error = self.mass_error;
            if region.cells.len() != region.inside.len() {
                self.rain_volume += exterior_rain.max(0.0);
            }
            self.book_lines(interval.model, Some(interval.coarse), dt);
            Ok(error)
        }
    }

    fn closure(
        &self,
        interval: &Interval<'_, '_>,
        region: &Region,
        cut: f64,
        whole: bool,
    ) -> Result<f64, String> {
        let area = interval.run.geometry;
        let mut held = 0.0;
        let mut change = 0.0;
        let count = if whole {
            region.inside.len()
        } else {
            region.cells.len()
        };
        for row in 0..count {
            let i = if whole { row } else { region.cells[row] };
            let start = storage(area, i, interval.run.state.stage[i]).0;
            let end = if region.inside[i] {
                self.state.stage[i]
            } else {
                interval.coarse.stage[i]
            };
            held += start;
            change += storage(area, i, end).0 - start;
        }
        let moved = self.inflow + self.outflow + self.withdrawn + self.rain_volume + cut.abs();
        let error =
            (change - (self.rain_volume + self.inflow - self.outflow - self.withdrawn + cut)).abs();
        if !error.is_finite() || error > 1e-11 * (held + moved).max(1.0) {
            return Err(format!("volume imbalance of {error} ft³"));
        }
        Ok(error)
    }
}

struct Interval<'a, 'b> {
    model: &'b Model,
    run: &'b AreaRun<'a>,
    coarse: &'b Step,
    span: Span,
    rain_hours: [f64; 2],
    rain: Option<&'b RainState>,
}

impl<'a> Interval<'a, '_> {
    #[cfg(all(test, feature = "faer"))]
    fn trial(&self, region: &Region, config: Config) -> Result<Trial<'a>, Rejection> {
        let mut trial = Trial::new(self.run, self.model)?;
        let mut local = vec![0; self.run.state.stage.len()];
        self.trial_into(
            region,
            &mut trial,
            &mut local,
            &mut Timer::new(),
            config,
            |_, _| false,
        )?;
        trial.mass_error = trial
            .finish_balance(self, region, 0.0, true)
            .map_err(Rejection::Closure)?;
        let deltas = std::mem::take(&mut trial.deltas);
        trial.finish_outputs(self, &deltas);
        Ok(trial)
    }

    fn trial_into(
        &self,
        region: &Region,
        trial: &mut Trial<'a>,
        local: &mut [usize],
        timer: &mut Timer,
        config: Config,
        mut retry_cut: impl FnMut(CutHazard, &[usize]) -> bool,
    ) -> Result<(), Rejection> {
        let m = config.count;
        timer.switch(Phase::Copy);
        let run = self.run;
        let area = run.geometry;
        let dt = self.span.seconds / m as f64;
        let controls = StepControls {
            seconds: dt,
            ..run.controls
        };
        trial.state.iterations = 0;
        trial.state.maximum_volume_residual = 0.0;
        trial.inflow = 0.0;
        trial.outflow = 0.0;
        trial.withdrawn = 0.0;
        trial.rain_volume = 0.0;
        trial.hazards = CutHazard::default();
        trial.deltas.clear();
        trial
            .forcing
            .prepare_refinement(&run.forcing, &region.cells, &region.inside);
        for &i in &region.cells {
            trial.state.stage[i] = run.state.stage[i];
            trial.depths[i] = 0.0;
            trial.excess[i] = 0.0;
            trial.rates[i] = 0.0;
        }
        // The exterior endpoint of a cut is held at z^n. Cuts also supply
        // previous flow to withdrawal limits. All other incident flows are
        // overwritten by the compact assembly before they are read.
        for &f in trial.forcing.refinement_faces() {
            for i in area.mesh.faces[f].cells {
                if region.inside.get(i) == Some(&false) {
                    trial.state.stage[i] = run.state.stage[i];
                    trial.state.discharge[f] = self.coarse.discharge[f];
                }
            }
        }
        let precipitation = self.model.rain_for_area(0);
        trial.rain = precipitation
            .map(|(rain, stencil)| {
                rain.refinement_trial(
                    stencil,
                    self.rain.ok_or("missing rain snapshot")?,
                    &region.cells,
                )
            })
            .transpose()?;
        trial.loss = run
            .loss
            .as_ref()
            .map(|loss| loss.refinement_trial(&region.cells));
        let mut grid = Grid::new(
            run,
            region,
            self.coarse,
            (self.span.seconds, m),
            config.full_closure,
            local,
            timer,
        )?;
        // The compact edges contain each solved face once and no cut.
        if !trial.observers.is_empty() {
            for edge in &grid.edges {
                if trial.observers.contains_key(&edge.face) {
                    trial.deltas.push(FaceDelta {
                        face: edge.face,
                        ..Default::default()
                    });
                }
            }
        }
        let [start_hours, end_hours] = self.rain_hours;
        let mut begin = start_hours;
        for k in 1..=m {
            let end = if k == m {
                self.span.end
            } else {
                self.span.start + dt * k as f64
            };
            let hours = if k == m {
                end_hours
            } else {
                start_hours + dt * k as f64 / 3600.0
            };
            grid.timer.switch(Phase::Forcing);
            if let Some((rain, _)) = precipitation {
                let patch = trial.rain.as_mut().unwrap();
                rain.refinement_rates(patch, begin, hours, dt)?;
                for (&i, &rate) in region.cells.iter().zip(&patch.rates) {
                    if !rate.is_finite() || rate < 0.0 {
                        return Err(Rejection::FailedSolve("invalid rain rate".into()));
                    }
                    trial.depths[i] += rate * ((hours - begin) * 3600.0);
                }
                if let Some(loss) = &mut trial.loss {
                    loss.route(&region.cells, dt, &mut patch.rates);
                }
                for (&i, &rate) in region.cells.iter().zip(&patch.rates) {
                    trial.rates[i] = rate * f64::from(area.mesh.cells[i].surface_area);
                    trial.excess[i] += trial.rates[i] * dt;
                    trial.rain_volume += trial.rates[i] * dt;
                }
            }
            begin = hours;
            // The gradient stencils use mesh indices. Evaluate them with the
            // exterior at z^n. No cut conductance enters the local matrix.
            trial
                .forcing
                .update_with_ramp(&trial.state.stage, end, 1.0, None, dt, &[])?;
            let previous = if k == 1 {
                &run.state.discharge
            } else {
                &trial.state.discharge
            };
            let limits = trial.forcing.limit_withdrawals(previous, dt, &trial.rates);
            let (terms, _) = trial.forcing.prepared_terms();
            for &i in &region.cells {
                trial.reference[i] = trial.state.stage[i];
            }
            grid.solve(
                area,
                &mut trial.state,
                (terms, &limits),
                &trial.rates,
                (controls, config.convergence),
                &mut trial.reference,
            )?;
            grid.timer.switch(Phase::Copy);
            // A front can cross and recede during the interval, invisible
            // to a test of the coarse endpoints alone.
            let mut piece = CutHazard::default();
            trial.offending.clear();
            for &face in &grid.cut_faces {
                // Match the fine endpoint in time without changing the
                // z^n stencil or the prescribed coarse Neumann volume.
                let hazard = cut_hazard(
                    area,
                    face,
                    &run.state.stage,
                    |i| {
                        if region.inside[i] {
                            trial.state.stage[i]
                        } else if k == m {
                            self.coarse.stage[i]
                        } else {
                            let start = run.state.stage[i];
                            start + (k as f64 / m as f64) * (self.coarse.stage[i] - start)
                        }
                    },
                    self.coarse.discharge[face] * dt,
                    controls.stage_tolerance,
                    config.cut_guard,
                );
                if hazard.any() {
                    piece.0 |= hazard.0;
                    let [a, b] = area.mesh.faces[face].cells;
                    trial.offending.push(if region.inside[a] { b } else { a });
                }
            }
            if piece.any() {
                trial.hazards.0 |= piece.0;
                // Always try a feasible widening first. Otherwise keep can
                // continue from this exact piece without replaying any flux.
                if retry_cut(piece, &trial.offending) || config.cut_action == CutAction::Drop {
                    return Err(Rejection::FrontAtCut);
                }
            }
            trial.book_lines(self.model, None, dt);
            for delta in &mut trial.deltas {
                delta.add(
                    trial.state.discharge[delta.face],
                    self.coarse.discharge[delta.face],
                    dt,
                );
            }
            trial.forcing.accept_flow_stages();
        }
        let cut = grid.border.iter().sum::<f64>() * m as f64;
        // No other part's residual or storage scale can mask this one.
        // A full-grid safety retry has no cut and is checked once at the end.
        trial.mass_error = if config.full_closure && region.cells.len() == region.inside.len() {
            0.0
        } else {
            trial
                .closure(self, region, cut, false)
                .map_err(Rejection::Closure)?
        };
        trial.max_depth_residual = grid.max_depth_residual;
        Ok(())
    }
}

type PartLoss<'a> = (std::ops::Range<usize>, PatchLoss<'a>);

/// The large cell and face arrays remain in Trial. Only data that a later
/// solve resets, and the accepted rows, need staging until whole closure.
#[derive(Default)]
struct Accepted<'a> {
    cells: Vec<usize>,
    admitted_clusters: u64,
    recovered: u64,
    hazard_parts: u64,
    hazard_clusters: u64,
    losses: Vec<PartLoss<'a>>,
    forcing: crate::forcing::AcceptedForcing,
    rain: Option<PatchRain>,
    deltas: Vec<FaceDelta>,
    iterations: usize,
    maximum_volume_residual: f64,
    max_depth_residual: (f64, i32),
    inflow: f64,
    outflow: f64,
    rain_volume: f64,
    withdrawn: f64,
    mass_error: f64,
}

impl<'a> Accepted<'a> {
    fn collect(&mut self, trial: &mut Trial<'a>, cells: &[usize], clusters: u64, retried: bool) {
        let start = self.cells.len();
        self.cells.extend_from_slice(cells);
        self.admitted_clusters += clusters;
        self.recovered += u64::from(retried);
        if trial.hazards.any() {
            self.hazard_parts += 1;
            self.hazard_clusters += clusters;
        }
        if let Some(loss) = trial.loss.take() {
            self.losses.push((start..self.cells.len(), loss));
        }
        if self.rain.is_none() {
            self.rain = trial.rain.take();
        }
        trial.forcing.save_part(&mut self.forcing);
        self.deltas.append(&mut trial.deltas);
        self.iterations += trial.state.iterations;
        self.maximum_volume_residual = self
            .maximum_volume_residual
            .max(trial.state.maximum_volume_residual);
        if start == 0 || trial.max_depth_residual.0 > self.max_depth_residual.0 {
            self.max_depth_residual = trial.max_depth_residual;
        }
        self.inflow += trial.inflow;
        self.outflow += trial.outflow;
        self.withdrawn += trial.withdrawn;
        self.rain_volume += trial.rain_volume;
        self.mass_error += trial.mass_error;
    }
}

struct Attempts<'s, 'a> {
    trial: &'s mut Trial<'a>,
    local: &'s mut [usize],
    timer: &'s mut Timer,
    stats: &'s mut Stats,
    config: Config,
}

impl<'a> Attempts<'_, 'a> {
    fn local_parts(
        &mut self,
        interval: &Interval<'a, '_>,
        region: &mut Region,
        owner: &mut [usize],
        blocked: &mut [bool],
        mut exterior_rain: f64,
    ) -> Option<Vec<PartLoss<'a>>> {
        let border = Border {
            area: interval.run.geometry,
            start: &interval.run.state.stage,
            stage_tolerance: interval.run.controls.stage_tolerance,
            coarse: interval.coarse,
            dt: interval.span.seconds,
            config: self.config,
        };
        let mut free = region.budget - region.cells.len();
        let mut accepted = Accepted::default();
        for part in region.parts(&border.area.mesh, owner) {
            region.cells = part.cells;
            let original = region.cells.len();
            let mut retried = false;
            loop {
                let mut widening = None;
                let mut may_widen = !retried;
                let result = interval.trial_into(
                    region,
                    self.trial,
                    self.local,
                    self.timer,
                    self.config,
                    |piece, offending| {
                        piece.record(&mut self.stats.cut_hazard_counts);
                        if may_widen {
                            may_widen = false;
                            widening = region.widening(&border, offending, owner, blocked, free);
                        }
                        widening.is_some()
                    },
                );
                let Err(reason) = result else {
                    free -= region.cells.len() - original;
                    accepted.collect(self.trial, &region.cells, part.admitted_clusters, retried);
                    break;
                };
                self.stats.fine_substep_solves_discarded += self.trial.state.iterations as u64;
                if let Some(extra) = widening {
                    region.add_cells(extra, owner);
                    self.stats.part_widened_retries += 1;
                    retried = true;
                    continue;
                }
                self.stats
                    .dropped_clusters_by_reason
                    .add(reason, part.admitted_clusters);
                free += original;
                for (row, &i) in region.cells.iter().enumerate() {
                    region.inside[i] = false;
                    owner[i] = 0;
                    // Keep the original rejected patch coarse. A provisional
                    // widening has no claim on its unused neighbors.
                    if row < original {
                        blocked[i] = true;
                    }
                }
                break;
            }
        }
        if accepted.cells.is_empty() {
            return None;
        }
        region.cells = accepted.cells;
        let trial = &mut self.trial;
        trial.forcing.restore_parts(accepted.forcing);
        trial.rain = accepted.rain;
        trial.state.iterations = accepted.iterations;
        trial.state.maximum_volume_residual = accepted.maximum_volume_residual;
        trial.max_depth_residual = accepted.max_depth_residual;
        trial.inflow = accepted.inflow;
        trial.outflow = accepted.outflow;
        trial.withdrawn = accepted.withdrawn;
        trial.rain_volume = accepted.rain_volume;
        trial.mass_error = accepted.mass_error;
        if !self.config.full_closure {
            for &i in &region.cells {
                exterior_rain -= interval.run.sources[i] * interval.span.seconds;
            }
        }
        match trial.finish_balance(interval, region, exterior_rain, self.config.full_closure) {
            Ok(error) => trial.mass_error = error,
            Err(error) => {
                self.stats.fine_substep_solves_discarded += accepted.iterations as u64;
                self.stats
                    .dropped_clusters_by_reason
                    .add(Rejection::Closure(error), accepted.admitted_clusters);
                return None;
            }
        }
        trial.finish_outputs(interval, &accepted.deltas);
        self.stats.part_widened_recovered += accepted.recovered;
        self.stats.cut_hazard_accepted_parts += accepted.hazard_parts;
        self.stats.cut_hazard_accepted_clusters += accepted.hazard_clusters;
        Some(accepted.losses)
    }

    /// A marked, unconverged coarse piece cannot supply any frozen cuts.
    fn full_retry(
        &mut self,
        interval: &Interval<'a, '_>,
        region: &Region,
    ) -> Result<usize, String> {
        let mut count = self.config.count;
        loop {
            let result = interval
                .trial_into(
                    region,
                    self.trial,
                    self.local,
                    self.timer,
                    Config {
                        count,
                        ..self.config
                    },
                    |_, _| false,
                )
                .and_then(|()| {
                    self.trial
                        .finish_balance(interval, region, 0.0, self.config.full_closure)
                        .map_err(Rejection::Closure)
                });
            match result {
                Ok(error) => {
                    self.trial.mass_error = error;
                    let deltas = std::mem::take(&mut self.trial.deltas);
                    self.trial.finish_outputs(interval, &deltas);
                    self.trial.deltas = deltas;
                    return Ok(count);
                }
                Err(reason) => {
                    self.stats.fine_substep_solves_discarded += self.trial.state.iterations as u64;
                    if count >= self.config.count << crate::pieces::REDO_HALVINGS {
                        return Err(format!(
                            "{KEY}: full mesh failed in {count} pieces at {} s: {reason}",
                            interval.span.end
                        ));
                    }
                    count *= 2;
                }
            }
        }
    }
}

impl<'a> Refiner<'a> {
    /// Return true when this interval's volumes were booked on the fine
    /// clock. A false return leaves the coarse state and normal booking alone.
    pub(super) fn refine(
        &mut self,
        model: &Model,
        run: &mut AreaRun<'a>,
        coarse: &mut Step,
        span: Span,
        rain_hours: [f64; 2],
        rain: Option<&RainState>,
    ) -> Result<bool, String> {
        // record_refinement replaces the engine's last iteration record.
        let diagnostic = run.diagnostics();
        let refined = self.refine_piece(model, run, coarse, span, rain_hours, rain)?;
        run.output
            .substep
            .get_or_insert_default()
            .record_coarse(diagnostic, refined);
        Ok(refined)
    }

    fn refine_piece(
        &mut self,
        model: &Model,
        run: &mut AreaRun<'a>,
        coarse: &mut Step,
        span: Span,
        rain_hours: [f64; 2],
        rain: Option<&RainState>,
    ) -> Result<bool, String> {
        let n = run.state.stage.len();
        let diagnostic = run.diagnostics();
        let converged = diagnostic.status >= 0
            && f64::from(diagnostic.residual.0.abs()) <= run.controls.volume_tolerance
            && f64::from(diagnostic.correction.0.abs()) <= run.controls.stage_tolerance;
        let estimator = self.config.estimator;
        let rate = |i: usize, end: f64, excess: f64| {
            estimator.rate(
                run.geometry,
                i,
                run.state.stage[i],
                end,
                excess,
                span.seconds,
            )
        };
        let mut rates = std::mem::take(&mut self.rates);
        rates.clear();
        let mut coarse_rain = 0.0;
        for i in 0..n {
            let source = run.sources[i] * span.seconds;
            coarse_rain += source;
            rates.push(rate(i, coarse.stage[i], source));
        }
        let mut region = self.select(model, &run.state.stage, coarse, span.seconds, &rates);
        let stats = run.output.substep.get_or_insert_default();
        stats.coarse_steps += 1;
        let share = region.marked as f64 / n as f64;
        stats.marked_cell_fraction_mean +=
            (share - stats.marked_cell_fraction_mean) / stats.coarse_steps as f64;
        stats.marked_cell_fraction_max = stats.marked_cell_fraction_max.max(share);
        if region.marked == 0 {
            self.rates = std::mem::replace(&mut self.previous_rate, rates);
            return Ok(false);
        }
        // An unconverged accepted piece cannot supply frozen cut volumes.
        // Its safety retry covers even clusters outside the local budget.
        if !converged {
            region = Region::full(n);
        }
        stats.widened_steps += u64::from(region.widened);
        stats.dropped_clusters_by_reason.budget += region.dropped.budget;
        stats.dropped_clusters_by_reason.unsafe_border += region.dropped.unsafe_border;
        stats.dropped_clusters = stats.dropped_clusters_by_reason.total();
        let refined = !region.cells.is_empty();
        if refined {
            let mut totals = *stats;
            let mut timer = Timer::new();
            self.local.resize(n, 0);
            if self.scratch.is_none() {
                self.scratch = Some(Trial::new(run, model)?);
            }
            let trial = self.scratch.as_mut().unwrap();
            let interval = Interval {
                model,
                run,
                coarse,
                span,
                rain_hours,
                rain,
            };
            let mut attempts = Attempts {
                trial,
                local: &mut self.local,
                timer: &mut timer,
                stats: &mut totals,
                config: self.config,
            };
            let (count, losses) = if converged {
                (
                    self.config.count,
                    attempts.local_parts(
                        &interval,
                        &mut region,
                        &mut self.depth,
                        &mut self.dropped,
                        coarse_rain,
                    ),
                )
            } else {
                let count = attempts.full_retry(&interval, &region)?;
                let losses = trial
                    .loss
                    .take()
                    .map(|loss| (0..n, loss))
                    .into_iter()
                    .collect();
                (count, Some(losses))
            };
            totals.dropped_clusters = totals.dropped_clusters_by_reason.total();
            let stats = run.output.substep.insert(totals);
            let Some(losses) = losses else {
                timer.finish(stats);
                self.inside = region.inside;
                self.rates = std::mem::replace(&mut self.previous_rate, rates);
                return Ok(false);
            };
            for &i in &region.cells {
                rates[i] = rate(i, trial.state.stage[i], trial.excess[i]);
            }
            stats.steps += 1;
            stats.fine_substep_solves += trial.state.iterations as u64;
            stats.max_local_residual_ft =
                stats.max_local_residual_ft.max(trial.max_depth_residual.0);
            stats.largest_count = stats.largest_count.max(count);
            stats.full_fallbacks += u64::from(!converged);
            let fraction = region.cells.len() as f64 / n as f64;
            stats.fraction_mean += (fraction - stats.fraction_mean) / stats.steps as f64;
            stats.fraction_max = stats.fraction_max.max(fraction);
            stats.mass_closure_ft3 += trial.mass_error;
            run.volume.flux_in += trial.inflow;
            run.volume.flux_out += trial.outflow;
            run.volume.book_withdrawal(trial.withdrawn);
            run.volume.source_volume += trial.rain_volume;
            if let Some((rain, patch)) = run.rain.as_mut().zip(trial.rain.as_ref()) {
                rain.state.adopt_clock(&patch.state);
                for &i in &region.cells {
                    rain.step[i] = trial.depths[i];
                }
            }
            if let Some(loss) = run.loss.as_mut() {
                for (range, fine) in losses {
                    loss.stage_refinement(&fine, &region.cells[range]);
                }
            }
            for &i in &region.cells {
                coarse.stage[i] = trial.state.stage[i];
            }
            for &f in trial.forcing.refinement_faces() {
                coarse.discharge[f] = trial.state.discharge[f];
            }
            coarse.iterations = trial.state.iterations;
            coarse.maximum_volume_residual = trial.state.maximum_volume_residual;
            if let Some(samples) = &mut run.output.reference {
                samples.accept_refined_volumes(&trial.reference_volumes);
            }
            self.perimeter = trial.perimeter.take();
            run.forcing
                .commit_refinement(&trial.forcing, &region.cells, &region.inside);
            run.engine.record_refinement(
                coarse,
                &trial.reference,
                &region.cells,
                fraction,
                trial.max_depth_residual,
            );
            timer.finish(stats);
            self.inside = region.inside;
        }
        self.rates = std::mem::replace(&mut self.previous_rate, rates);
        Ok(refined)
    }
}

#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::*;
    use crate::model::redo_tests::valley;

    fn span() -> Span {
        Span {
            start: 30.0,
            end: 60.0,
            seconds: 30.0,
            share: 1.0,
        }
    }

    #[test]
    fn substep_moving_patch_matches_fresh_cross_slope_forcing() {
        let model = valley("30SEC", true);
        let area = &model.geometry.areas[0];
        let mut coarse = FaceForcing::new(area, &[]).unwrap();
        let mut patch = coarse.refinement_trial().unwrap();
        let mut mismatches = [0; 2];
        // Move two columns east. On the second step the west cut reads
        // tangential normals that belonged to the first patch.
        for (step, left) in [7, 9].into_iter().enumerate() {
            let start: Vec<_> = (0..720)
                .map(|i| {
                    let (x, y) = ((i % 30) as f64, (i / 30) as f64);
                    109.0 - 0.02 * x + (0.03 + step as f64 * 0.04) * y
                })
                .collect();
            coarse.update(&start, 30.0, 1.0).unwrap();
            let cells: Vec<_> = (10..13)
                .flat_map(|y| (left..left + 3).map(move |x| y * 30 + x))
                .collect();
            let mut inside = vec![false; start.len()];
            for &i in &cells {
                inside[i] = true;
            }
            patch.prepare_refinement(&coarse, &cells, &inside);
            let mut full = FaceForcing::new(area, &[]).unwrap();
            let mut stages = start;
            for k in 1..=4 {
                let end = k as f64 * 7.5;
                patch
                    .update_with_ramp(&stages, end, 1.0, None, 7.5, &[])
                    .unwrap();
                full.update_with_ramp(&stages, end, 1.0, None, 7.5, &[])
                    .unwrap();
                let (terms, weights) = patch.prepared_terms();
                let (expected, reference) = full.prepared_terms();
                for &f in patch.refinement_faces() {
                    let (
                        FaceTerm::Interior { conductance: q },
                        FaceTerm::Interior { conductance: r },
                    ) = (terms[f], expected[f])
                    else {
                        panic!("expected wet interior face {f}")
                    };
                    assert_eq!(
                        patch.output_face_stage_exact(f).to_bits(),
                        full.output_face_stage_exact(f).to_bits()
                    );
                    assert_eq!(
                        patch.output_face_area(f).to_bits(),
                        full.output_face_area(f).to_bits()
                    );
                    if q.to_bits() != r.to_bits()
                        || weights.weights[f].to_bits() != reference.weights[f].to_bits()
                        || weights.pressure[f].factor.to_bits()
                            != reference.pressure[f].factor.to_bits()
                    {
                        mismatches[step] += 1;
                    }
                }
                patch.accept_flow_stages();
                full.accept_flow_stages();
                for &i in &cells {
                    stages[i] += 0.001 * (i % 7) as f64;
                }
            }
            coarse.commit_refinement(&patch, &cells, &inside);
        }
        assert_eq!(mismatches, [0, 0], "face term mismatches by patch");
    }

    #[test]
    fn substep_whole_balance_uses_mesh_order_rain_after_patch_checks() {
        let model = valley("30SEC", true);
        let mut run = model
            .start_area(0, 1, crate::dw::faer_solver(), true, None, None)
            .unwrap();
        let n = run.state.stage.len();
        let cell = n / 2;
        let mut region = Region {
            inside: vec![false; n],
            cells: vec![cell],
            ..Region::default()
        };
        region.inside[cell] = true;
        run.state.stage.fill(109.0);
        run.sources.fill(1e-12);
        // Excluding this cell by subtraction would lose the small sources.
        run.sources[cell] = 1e6;
        let coarse = Step {
            stage: run.state.stage.clone(),
            discharge: vec![0.0; run.state.discharge.len()],
            iterations: 0,
            maximum_volume_residual: 0.0,
        };
        let interval = Interval {
            model: &model,
            run: &run,
            coarse: &coarse,
            span: span(),
            rain_hours: [0.0; 2],
            rain: None,
        };
        let mut trial = Trial::new(&run, &model).unwrap();
        trial.state.stage[cell] = coarse.stage[cell];
        // Unchanged storage with a small residual passes only at mesh scale.
        trial.rain_volume = 1e-5;
        let dt = interval.span.seconds;
        let mut expected = trial.rain_volume;
        for (i, &rate) in run.sources.iter().enumerate() {
            if i != cell {
                expected += rate * dt;
            }
        }
        let exterior = run.sources.iter().map(|q| q * dt).sum::<f64>() - run.sources[cell] * dt;
        assert_ne!(expected, trial.rain_volume + exterior);
        assert!(trial.closure(&interval, &region, 0.0, false).is_err());
        let error = trial
            .finish_balance(&interval, &region, exterior, true)
            .unwrap();
        assert_eq!(trial.rain_volume.to_bits(), expected.to_bits());
        assert_eq!(error.to_bits(), expected.to_bits());
    }

    #[test]
    fn substep_hydraulic_removes_a_rain_jump_but_keeps_the_surge() {
        let model = valley("30SEC", true);
        let mut run = model
            .start_area(0, 2, crate::dw::faer_solver(), true, None, None)
            .unwrap();
        let n = run.state.stage.len();
        // From rest, 0.003 ft of excess rain fills just the narrow cell toes.
        // With no hydraulic exchange the stage change exceeds twice tol_ft.
        run.sources.fill(0.003 * 6400.0 / 30.0);
        let rain = run.advance(30.0, 30.0, None, &[]).unwrap();
        let surge = run.advance(60.0, 30.0, None, &[]).unwrap();
        let marks = |step: &Step, estimator: Estimator| {
            let mut refiner = Refiner::new(Config {
                estimator,
                ..Config::default()
            });
            refiner.previous_rate = vec![0.0; n];
            let rates: Vec<_> = (0..n)
                .map(|i| {
                    estimator.rate(
                        run.geometry,
                        i,
                        run.state.stage[i],
                        step.stage[i],
                        run.sources[i] * 30.0,
                        30.0,
                    )
                })
                .collect();
            refiner.select(&model, &run.state.stage, step, 30.0, &rates)
        };
        assert_eq!(marks(&rain, Estimator::Stage).marked, n);
        assert_eq!(marks(&rain, Estimator::Hydraulic).marked, 0);
        let wave = marks(&surge, Estimator::Hydraulic);
        assert!(wave.marked > 0 && wave.marked < n);
    }

    #[test]
    fn substep_budget_selects_the_worst_cluster_and_keeps_distant_line_coarse() {
        use crate::boundary::{BoundaryFace, BoundaryLine, Hydrograph};
        for (seconds, flow) in [
            (0.125, 120.0_f32),
            (0.125, -0.76),
            (1.0, 120.0),
            (1.0, -0.76),
        ] {
            let span = Span {
                start: 60.0 - seconds,
                end: 60.0,
                seconds,
                share: 1.0,
            };
            let mut model = valley("30SEC", true);
            model.precipitation = None;
            model.corrections.bc_withdrawal_volume = true;
            model.boundaries[0][0].kind = BoundaryKind::Flow {
                series: Hydrograph::from_points(vec![0.0, 1.0], vec![flow; 2]),
                energy_slope: 0.001,
            };
            let mesh = &model.geometry.areas[0].mesh;
            let boundary = |cell: usize| {
                mesh.cell_faces(cell)
                    .iter()
                    .find(|entry| mesh.boundary_cell(entry.face).is_some())
                    .unwrap()
                    .face
            };
            let west = 12 * 30;
            let east = 29;
            // A second part of the west line lies beyond the seed's two rings.
            model.boundaries[0][0].faces.push(BoundaryFace {
                index: boundary(west + 4 * 30),
                fraction: 1.0,
            });
            model.boundaries[0].push(BoundaryLine {
                name: "Distant".into(),
                kind: BoundaryKind::Flow {
                    series: Hydrograph::from_points(vec![0.0, 60.0 / 3600.0], vec![0.0, 16.0]),
                    energy_slope: 0.001,
                },
                faces: vec![BoundaryFace {
                    index: boundary(east),
                    fraction: 1.0,
                }],
            });
            let mut run = model
                .start_area(0, 2, crate::dw::faer_solver(), true, None, None)
                .unwrap();
            // A mild water-surface slope gives nonzero transfers on the cuts.
            for (i, z) in run.state.stage.iter_mut().enumerate() {
                *z = 108.0 - (i % 30) as f64 * 0.003 - (i / 30) as f64 * 0.003;
            }
            let mut coarse = run.advance(60.0, span.seconds, None, &[]).unwrap();
            let stage = coarse.stage.clone();
            let discharge = coarse.discharge.clone();
            let mut refiner = Refiner::new(Config {
                max_fraction: 29.0 / 720.0,
                ..Config::default()
            });
            let rates: Vec<_> = stage
                .iter()
                .zip(&run.state.stage)
                .map(|(z, old)| (z - old) / span.seconds)
                .collect();
            refiner.previous_rate = rates.clone();
            // The earlier index loses to a later, worse two-cell cluster.
            refiner.previous_rate[east] += 0.01 / span.seconds;
            refiner.previous_rate[west + 1] += 0.02 / span.seconds;
            refiner.previous_rate[west + 2] += 0.015 / span.seconds;
            let region = refiner.select(&model, &run.state.stage, &coarse, span.seconds, &rates);
            // A one-second step has small opposing heads below the
            // volume threshold. It should keep the same priority and
            // complete line as the shorter step.
            assert_eq!(region.dropped.budget, 1);
            assert_eq!(
                (region.marked, region.admitted, region.dropped.total()),
                (3, 1, 1)
            );
            assert!(region.inside[west + 1] && region.inside[west + 4 * 30]);
            assert!(!region.inside[east] && region.cells.len() <= 29);
            let mut baseline = FaceForcing::new(run.geometry, &model.boundaries[0]).unwrap();
            baseline.sync_stages_of(&run.forcing);
            baseline
                .update_with_ramp(&run.state.stage, 60.0, 1.0, None, span.seconds, &[])
                .unwrap();
            baseline.accept_flow_stages();
            assert!(
                refiner
                    .refine(&model, &mut run, &mut coarse, span, [0.0; 2], None)
                    .unwrap()
            );
            run.forcing.accept_flow_stages();
            let stats = run.output.substep.unwrap();
            assert_eq!(
                (stats.steps, stats.dropped_clusters, stats.full_fallbacks),
                (1, 1, 0)
            );
            assert_ne!(coarse.stage[west], stage[west]);
            for (i, &inside) in region.inside.iter().enumerate() {
                if !inside {
                    assert_eq!(coarse.stage[i].to_bits(), stage[i].to_bits());
                    for entry in mesh.cell_faces(i) {
                        assert_eq!(
                            coarse.discharge[entry.face].to_bits(),
                            discharge[entry.face].to_bits()
                        );
                    }
                }
            }
            let saved = |forcing: &FaceForcing<'_>| {
                let mut writer = crate::checkpoint::Writer::default();
                forcing.save(&mut writer);
                writer.0
            };
            // The checkpoint stores the line count followed by each line's stage.
            assert_eq!(saved(&run.forcing)[16..24], saved(&baseline)[16..24]);
            let held: f64 = (0..720)
                .map(|i| storage(run.geometry, i, run.state.stage[i]).0)
                .sum();
            let change: f64 = coarse
                .stage
                .iter()
                .enumerate()
                .map(|(i, &z)| {
                    storage(run.geometry, i, z).0 - storage(run.geometry, i, run.state.stage[i]).0
                })
                .sum();
            let input = run.volume.flux_in - run.volume.flux_out;
            assert_eq!(run.volume.flux_out > 0.0, flow < 0.0);
            assert!(
                (input - span.seconds * (f64::from(flow) + 16.0)).abs() < 0.001,
                "{input}"
            );
            println!(
                "partial admission relative mass error {}, {stats:?}",
                (change - input).abs() / held
            );
            assert!((change - input).abs() / held < 1e-13);
        }
    }

    #[test]
    fn substep_withdrawal_is_limited_by_storage_and_excess_rain() {
        use crate::boundary::Hydrograph;
        for raining in [false, true] {
            let mut model = valley("30SEC", true);
            model.boundaries[0][0].kind = BoundaryKind::Flow {
                series: Hydrograph::from_points(vec![0.0, 1.0], vec![-100.0; 2]),
                energy_slope: 0.001,
            };
            if !raining {
                model.precipitation = None;
            }
            model.check_substep().unwrap();
            let mut run = model
                .start_area(0, 2, crate::dw::faer_solver(), true, None, None)
                .unwrap();
            let start = run.before_step();
            let hours = [30.0 / 3600.0, 60.0 / 3600.0];
            if let Some(rain) = &model.precipitation {
                run.rain_sources(rain, 0, hours[0], hours[1], 30.0).unwrap();
                for rate in &mut run.sources {
                    *rate *= 6400.0;
                }
            }
            let coarse = run.advance(60.0, 30.0, None, &[]).unwrap();
            let interval = Interval {
                model: &model,
                run: &run,
                coarse: &coarse,
                span: span(),
                rain_hours: hours,
                rain: start.rain.as_ref(),
            };
            let mut patch = Region {
                inside: vec![false; 720],
                cells: vec![360],
                ..Region::default()
            };
            patch.inside[360] = true;
            // The surrounding dry cells wet up under rain. Hold this
            // single-cell patch fixed to test the withdrawal cap itself.
            if raining {
                assert!(matches!(
                    interval.trial(&patch, Config::default()),
                    Err(Rejection::FrontAtCut)
                ));
            }
            let trial = interval
                .trial(
                    &patch,
                    Config {
                        cut_action: CutAction::Keep,
                        ..Config::default()
                    },
                )
                .unwrap();
            assert_eq!(trial.hazards.any(), raining);
            let taken = trial.withdrawn;
            assert_eq!(trial.state.stage[360], run.state.stage[360]);
            assert_eq!(taken, trial.excess[360]);
            assert_eq!(taken > 0.0, raining);
            // Only selected rows in the scratch stage are solved. Check
            // every physical cell of the combined state.
            for (i, &inside) in patch.inside.iter().enumerate() {
                let stage = if inside {
                    trial.state.stage[i]
                } else {
                    coarse.stage[i]
                };
                assert!(stage >= f64::from(run.geometry.mesh.cells[i].minimum_elevation));
            }
        }
    }

    #[test]
    fn substep_unrefined_balance_keeps_the_sign_and_absolute_sum() {
        let model = valley("30SEC", true);
        let area = &model.geometry.areas[0];
        let level = |stage| Step {
            stage: vec![stage; area.mesh.physical_cell_count],
            discharge: vec![],
            iterations: 1,
            maximum_volume_residual: 0.0,
        };
        let low = level(108.0);
        let mut high = level(108.0);
        high.stage[0] += 0.25;
        let volume = storage(area, 0, high.stage[0]).0 - storage(area, 0, low.stage[0]).0;
        let mut stats = Stats::default();
        stats.unrefined_balance(area, &low, &high, volume + 7.0);
        stats.unrefined_balance(area, &high, &low, -volume - 3.0);
        assert_eq!(stats.unrefined_coarse_balance_error_ft3, -4.0);
        assert_eq!(stats.unrefined_coarse_balance_abs_ft3, 10.0);
    }

    // A 9-cell patch around the release and a 13-cell inland diamond.
    // A frozen inlet on the latter raises a wet cell above a low ridge.
    fn two_patches(
        ridge_rate: f64,
        budget: usize,
        full_closure: bool,
        ridges: usize,
    ) -> (Stats, Vec<u64>) {
        let mut model = valley("30SEC", true);
        model.precipitation = None;
        let west = 12 * 30;
        let seed = west + 20;
        let mesh = model.geometry.areas[0].edit().0;
        let n = mesh.physical_cell_count;
        let mut inlets = Vec::new();
        for i in seed + 2..seed + 2 + ridges {
            let edge = mesh
                .cell_faces(i)
                .iter()
                .find(|e| other(mesh, e.face, i) == i + 1)
                .unwrap();
            let (face, sign) = (edge.face, f64::from(edge.orientation));
            mesh.faces[face].minimum_elevation = 108.001;
            inlets.push((face, sign));
        }
        let release = model.boundaries[0][0].faces[0].index;
        let outward = f64::from(mesh.boundary_cell(release).unwrap().1);
        // This line spans both parts. The retained inlet contributes 600
        // cubic feet when dropped, while the clean release supplies 3600.
        model.reference_locations = vec![crate::reference_output::Locations::synthetic(
            "Both patches",
            &[(release, -outward), (inlets[0].0, -inlets[0].1)],
            &[],
        )];
        crate::model::regions::add_valley_region(&mut model);
        let mut run = model
            .start_area(0, 2, crate::dw::faer_solver(), true, None, None)
            .unwrap();
        run.state.stage.fill(108.0);
        run.controls.volume_tolerance = 1e-5;
        let mut coarse = run.advance(30.0, 30.0, None, &[]).unwrap();
        // Isolate the incident Neumann volume and keep both coarse endpoints
        // on the same side of the invert. Only the fine piece opens it.
        coarse.stage.fill(108.0);
        coarse.discharge.fill(0.0);
        for (face, sign) in inlets {
            coarse.discharge[face] = -20.0 * sign;
        }
        let mut refiner = Refiner::new(Config {
            max_fraction: (budget as f64 - 0.5) / n as f64,
            full_closure,
            ..Config::default()
        });
        refiner.previous_rate = vec![0.0; n];
        refiner.previous_rate[west] = 0.01;
        refiner.previous_rate[seed] = ridge_rate;
        let refined = refiner
            .refine(&model, &mut run, &mut coarse, span(), [0.0; 2], None)
            .unwrap();
        let stats = run.output.substep.unwrap();
        assert!(
            refined,
            "clean release patch discarded: {:?}",
            stats.dropped_clusters_by_reason
        );
        assert!(coarse.stage[west] > 108.0);
        assert_eq!(run.volume.flux_in, 3600.0);
        let mut values = coarse.stage;
        values.extend(coarse.discharge);
        values.extend([
            run.volume.flux_in,
            run.volume.flux_out,
            run.volume.withdrawn,
            run.volume.source_volume,
            stats.mass_closure_ft3,
        ]);
        let perimeter = refiner.perimeter.unwrap();
        assert_eq!(perimeter, [[3600.0, 0.0, 0.0]]);
        values.extend(perimeter.into_iter().flatten());
        let reference = &refiner.scratch.unwrap().reference_volumes;
        if stats.part_widened_recovered == 0 {
            assert_eq!(reference, &[4200.0]);
        } else {
            // Once the ridge is interior the frozen inlet disappears.
            assert_eq!(reference, &[3600.0]);
        }
        values.extend(reference);
        (stats, values.into_iter().map(f64::to_bits).collect())
    }

    #[test]
    fn substep_bad_cut_preserves_an_independent_release_bit_for_bit() {
        for full in [false, true] {
            for (budget, ridges, retries) in [(22, 1, 0), (24, 2, 1)] {
                let (_, solo) = two_patches(0.0, budget, full, ridges);
                // Try the failing part both before and after the clean one.
                for rate in [0.02, 0.005] {
                    let (stats, both) = two_patches(rate, budget, full, ridges);
                    assert_eq!(stats.dropped_clusters_by_reason.front_at_cut, 1);
                    assert_eq!(stats.dropped_clusters, 1);
                    assert_eq!(stats.part_widened_retries, retries);
                    assert_eq!(stats.cut_hazard_counts.face_open_close, 1 + retries);
                    assert_eq!(stats.part_widened_recovered, 0);
                    assert_eq!(solo, both);
                }
            }
        }
    }

    #[test]
    fn substep_one_widening_recovers_only_the_offending_part() {
        for full in [false, true] {
            let (stats, _) = two_patches(0.02, 23, full, 1);
            assert_eq!(stats.part_widened_retries, 1);
            assert_eq!(stats.part_widened_recovered, 1);
            assert_eq!(stats.dropped_clusters, 0);
            assert_eq!(stats.cut_hazard_counts.face_open_close, 1);
            assert_eq!(stats.fraction_max, 23.0 / 720.0);
            assert!(stats.fine_substep_solves_discarded > 0);
        }
    }

    #[test]
    fn substep_distant_marks_on_one_boundary_line_form_one_atomic_part() {
        let mut model = valley("30SEC", true);
        let mesh = &model.geometry.areas[0].mesh;
        let n = mesh.physical_cell_count;
        let first = 12 * 30;
        let second = 20 * 30;
        let face = mesh
            .cell_faces(second)
            .iter()
            .find(|e| mesh.boundary_cell(e.face).is_some())
            .unwrap()
            .face;
        model.boundaries[0][0]
            .faces
            .push(crate::boundary::BoundaryFace {
                index: face,
                fraction: 1.0,
            });
        let coarse = Step {
            stage: vec![108.0; n],
            discharge: vec![0.0; mesh.faces.len()],
            iterations: 1,
            maximum_volume_residual: 0.0,
        };
        let mut rates = vec![0.0; n];
        rates[first] = 0.01;
        rates[second] = 0.02;
        let mut refiner = Refiner::new(Config::default());
        refiner.previous_rate = vec![0.0; n];
        let region = refiner.select(&model, &coarse.stage, &coarse, 30.0, &rates);
        let parts = region.parts(mesh, &mut refiner.depth);
        assert_eq!((region.admitted, parts.len()), (2, 1));
        assert_eq!(parts[0].admitted_clusters, 2);
        assert!(parts[0].cells.contains(&first) && parts[0].cells.contains(&second));
        assert!(!region.inside[16 * 30]);
    }

    #[test]
    fn substep_widening_requires_clear_neighbors_and_complete_new_lines() {
        let mut model = valley("30SEC", true);
        let mesh = &model.geometry.areas[0].mesh;
        let n = mesh.physical_cell_count;
        let near = 12 * 30;
        let far = 20 * 30;
        let face = mesh
            .cell_faces(far)
            .iter()
            .find(|e| mesh.boundary_cell(e.face).is_some())
            .unwrap()
            .face;
        model.boundaries[0][0]
            .faces
            .push(crate::boundary::BoundaryFace {
                index: face,
                fraction: 1.0,
            });
        let coarse = Step {
            stage: vec![108.0; n],
            discharge: vec![0.0; mesh.faces.len()],
            iterations: 1,
            maximum_volume_residual: 0.0,
        };
        let config = Config {
            max_fraction: 0.5,
            ..Default::default()
        };
        let border = Border {
            area: &model.geometry.areas[0],
            start: &coarse.stage,
            stage_tolerance: model.areas[0].step.stage_tolerance,
            coarse: &coarse,
            dt: 30.0,
            config,
        };
        let mut rates = vec![0.0; n];
        rates[near + 3] = 0.02;
        rates[near + 9] = 0.01;
        let mut refiner = Refiner::new(config);
        refiner.previous_rate = vec![0.0; n];
        let mut region = refiner.select(&model, &coarse.stage, &coarse, 30.0, &rates);
        let parts = region.parts(mesh, &mut refiner.depth);
        assert_eq!(parts.len(), 2);
        region.cells = parts[0].cells.clone();
        // The one unused column would make the two parts share a face.
        assert!(
            region
                .widening(&border, &[near + 6], &refiner.depth, &refiner.dropped, 10)
                .is_none()
        );
        assert!(!region.inside[near + 6]);
        let extra = region
            .widening(&border, &[near], &refiner.depth, &refiner.dropped, 2)
            .unwrap();
        region.add_cells(extra, &mut refiner.depth);
        assert!(region.inside[near] && region.inside[far]);
        assert_eq!(region.cells.len(), parts[0].cells.len() + 2);
    }

    #[test]
    fn substep_widening_follows_new_unsafe_cuts_or_rolls_back() {
        let mut model = valley("30SEC", true);
        let seed = 12 * 30 + 10;
        let mesh = model.geometry.areas[0].edit().0;
        let n = mesh.physical_cell_count;
        // Entering the first cell exposes an opening ridge. Crossing it
        // exposes a second opening ridge on the far side of the same rise.
        for i in [seed + 1, seed + 2] {
            let f = mesh
                .cell_faces(i)
                .iter()
                .find(|e| other(mesh, e.face, i) == i + 1)
                .unwrap()
                .face;
            mesh.faces[f].minimum_elevation = 108.001;
        }
        let start = vec![108.0; n];
        let mut coarse = Step {
            stage: start.clone(),
            discharge: vec![0.0; mesh.faces.len()],
            iterations: 1,
            maximum_volume_residual: 0.0,
        };
        coarse.stage[seed + 2] += 0.01;
        let border = Border {
            area: &model.geometry.areas[0],
            start: &start,
            coarse: &coarse,
            dt: 30.0,
            stage_tolerance: model.areas[0].step.stage_tolerance,
            config: Config::default(),
        };
        let mut region = Region {
            cells: vec![seed],
            inside: vec![false; n],
            ..Default::default()
        };
        region.inside[seed] = true;
        let mut owner = vec![0; n];
        owner[seed] = 1;
        let mut blocked = vec![false; n];
        let widen = |owner: &[usize], blocked: &[bool], free| {
            region.widening(&border, &[seed + 1], owner, blocked, free)
        };
        assert!(widen(&owner, &blocked, 2).is_none());
        blocked[seed + 3] = true;
        assert!(widen(&owner, &blocked, 3).is_none());
        blocked[seed + 3] = false;
        owner[seed + 4] = 2;
        assert!(widen(&owner, &blocked, 3).is_none());
        owner[seed + 4] = 0;
        assert_eq!(
            widen(&owner, &blocked, 3).unwrap(),
            [seed + 1, seed + 2, seed + 3]
        );
        assert_eq!(region.cells, [seed]);
        assert!(!region.inside[seed + 1..=seed + 3].iter().any(|&set| set));
        assert_eq!(&owner[seed + 1..=seed + 3], &[0; 3]);
    }

    #[test]
    fn substep_cut_keep_finishes_all_pieces_and_only_counts_committed_clusters() {
        let mut model = valley("30SEC", true);
        model.precipitation = None;
        let west = 12 * 30;
        let mesh = model.geometry.areas[0].edit().0;
        let n = mesh.physical_cell_count;
        // A release opens the first cut and, after one retry, the next.
        for i in [west + 2, west + 3] {
            let f = mesh
                .cell_faces(i)
                .iter()
                .find(|e| other(mesh, e.face, i) == i + 1)
                .unwrap()
                .face;
            mesh.faces[f].minimum_elevation = 108.001;
        }
        let attempt = |cut_guard, cut_action, budget: usize, imbalance: bool| {
            let mut run = model
                .start_area(0, 2, crate::dw::faer_solver(), true, None, None)
                .unwrap();
            run.state.stage.fill(108.0);
            run.controls.volume_tolerance = 1e-5;
            let mut coarse = run.advance(30.0, 30.0, None, &[]).unwrap();
            coarse.stage.fill(108.0);
            coarse.discharge.fill(0.0);
            if imbalance {
                // Below the marking threshold, but violates whole-mesh closure.
                coarse.stage[0] += 0.001;
            }
            let mut refiner = Refiner::new(Config {
                cut_guard,
                cut_action,
                max_fraction: (budget as f64 - 0.5) / n as f64,
                ..Config::default()
            });
            // Two disjoint seeds share a single buffered part (14 cells).
            refiner.previous_rate = vec![0.0; n];
            refiner.previous_rate[west] = 0.02;
            refiner.previous_rate[west + 60] = 0.01;
            let accepted = refiner
                .refine(&model, &mut run, &mut coarse, span(), [0.0; 2], None)
                .unwrap();
            let stats = run.output.substep.unwrap();
            assert_eq!(run.volume.flux_in, if accepted { 3600.0 } else { 0.0 });
            stats
        };
        let dropped = attempt(CutGuard::WetDry, CutAction::Drop, 14, false);
        assert_eq!(
            dropped.dropped_clusters_by_reason.front_at_cut, 2,
            "{dropped:?}"
        );
        assert_eq!(dropped.cut_hazard_accepted_parts, 0);
        let off = attempt(CutGuard::Off, CutAction::Drop, 14, false);
        assert_eq!(off.steps, 1);
        assert_eq!(off.cut_hazard_counts.face_open_close, 0);
        assert_eq!(off.cut_hazard_accepted_parts, 0);
        for budget in [14, 15] {
            let stats = attempt(CutGuard::Full, CutAction::Keep, budget, false);
            assert_eq!(
                stats.part_widened_retries,
                (budget - 14) as u64,
                "{stats:?}"
            );
            assert_eq!(stats.steps, 1, "{stats:?}");
            assert_eq!(stats.dropped_clusters, 0);
            assert!(stats.mass_closure_ft3 < 1e-6);
            assert!(stats.cut_hazard_counts.face_open_close > 1);
            assert_eq!(stats.cut_hazard_accepted_parts, 1, "{stats:?}");
            assert_eq!(stats.cut_hazard_accepted_clusters, 2);
        }
        let bad = attempt(CutGuard::WetDry, CutAction::Keep, 14, true);
        assert!(bad.cut_hazard_counts.face_open_close > 0);
        assert_eq!(bad.dropped_clusters_by_reason.closure, 2);
        assert_eq!(
            (
                bad.cut_hazard_accepted_parts,
                bad.cut_hazard_accepted_clusters
            ),
            (0, 0)
        );
    }

    #[test]
    fn substep_moving_wave_compares_heads_at_matching_times() {
        let mut model = valley("30SEC", true);
        model.boundaries[0].clear();
        model.precipitation = None;
        let area = &model.geometry.areas[0];
        let mesh = &area.mesh;
        let n = mesh.physical_cell_count;
        let cell = 12 * 30 + 14;
        let face = mesh
            .cell_faces(cell)
            .iter()
            .find(|e| other(mesh, e.face, cell) == cell + 30)
            .unwrap()
            .face;
        let [a, b] = mesh.faces[face].cells;
        let level = f64::from(mesh.cells[a].minimum_elevation) + 0.33;
        let mut run = model
            .start_area(0, 2, crate::dw::faer_solver(), true, None, None)
            .unwrap();
        run.controls.stage_tolerance = 0.01;
        run.state.stage.fill(level);
        run.state.stage[b] += 0.02;
        let mut trips = Vec::new();
        // Negative Q flows from b to a. During a rise solve a, during
        // a fall solve b, so a stale exterior would oppose Q in both cases.
        for (inside, outside, change) in [(a, b, 0.05), (b, a, -0.05)] {
            let mut patch = Region {
                inside: vec![false; n],
                cells: vec![inside],
                ..Default::default()
            };
            patch.inside[inside] = true;
            let start = &run.state.stage;
            let volume = (storage(area, inside, start[inside] + change).0
                - storage(area, inside, start[inside]).0)
                .abs();
            assert!(
                volume / 8.0
                    > 0.01
                        * storage(area, a, start[a])
                            .0
                            .min(storage(area, b, start[b]).0)
            );
            for reversal in [false, true] {
                let mut coarse = Step {
                    stage: start.clone(),
                    discharge: vec![0.0; mesh.faces.len()],
                    iterations: 1,
                    maximum_volume_residual: 0.0,
                };
                coarse.stage[inside] += change;
                if !reversal {
                    coarse.stage[outside] += change;
                }
                coarse.discharge[face] = -volume / span().seconds;
                let config = Config::default();
                let border = Border {
                    area,
                    start,
                    coarse: &coarse,
                    stage_tolerance: run.controls.stage_tolerance,
                    dt: span().seconds,
                    config,
                };
                let mut extra = VecDeque::new();
                border.expand_unsafe_border(|j| patch.inside[j], inside, &mut extra);
                let interval = Interval {
                    model: &model,
                    run: &run,
                    coarse: &coarse,
                    span: span(),
                    rain_hours: [0.0; 2],
                    rain: None,
                };
                let mut trial = Trial::new(&run, &model).unwrap();
                let result = interval.trial_into(
                    &patch,
                    &mut trial,
                    &mut vec![0; n],
                    &mut Timer::new(),
                    config,
                    |_, _| false,
                );
                assert!(
                    result.is_ok() || matches!(result, Err(Rejection::FrontAtCut)),
                    "{result:?}"
                );
                // The guard must never change the stage used by the forcing stencil.
                assert_eq!(
                    trial.state.stage[outside].to_bits(),
                    start[outside].to_bits()
                );
                if result.is_ok() {
                    assert!((trial.state.stage[inside] - coarse.stage[inside]).abs() < 1e-10);
                }
                trips.push((extra.iter().any(|&(i, _)| i == outside), trial.hazards.0));
            }
        }
        let safe = (false, 0);
        let reversed = (true, CutHazard::END);
        assert_eq!(trips, [safe, reversed, safe, reversed]);
    }

    #[test]
    fn substep_wet_cut_widens_for_crest_crossings_and_opposing_heads() {
        let mut model = valley("30SEC", true);
        model.boundaries[0].clear();
        let seed = 12 * 30 + 14;
        let i = seed + 2;
        let j = i + 1;
        let mesh = model.geometry.areas[0].edit().0;
        let n = mesh.physical_cell_count;
        let f = mesh
            .cell_faces(i)
            .iter()
            .find(|e| other(mesh, e.face, i) == j)
            .unwrap()
            .face;
        mesh.faces[f].minimum_elevation = 109.0;
        let [a, b] = mesh.faces[f].cells;
        assert!(mesh.cells[a].minimum_elevation < 108.0 && mesh.cells[b].minimum_elevation < 108.0);
        let tol = model.areas[0].step.stage_tolerance;
        // Plant exactly one mark, two rings away from the target cut.
        let select = |model: &Model, before, after, q, cap| {
            let mut start = vec![108.0; n];
            start[a] = before;
            let mut coarse = Step {
                stage: start.clone(),
                discharge: vec![0.0; model.geometry.areas[0].mesh.faces.len()],
                iterations: 1,
                maximum_volume_residual: 0.0,
            };
            coarse.stage[a] = after;
            coarse.discharge[f] = q;
            let mut refiner = Refiner::new(Config {
                max_fraction: cap,
                ..Default::default()
            });
            refiner.previous_rate = vec![0.0; n];
            let mut rates = vec![0.0; n];
            rates[seed] = 0.1;
            refiner.select(model, &start, &coarse, 30.0, &rates)
        };
        let cap = 13.0 / n as f64;
        let safe = select(&model, 109.0, 109.0, 0.0, cap);
        assert!(safe.inside[i] && !safe.inside[j] && !safe.widened);
        for (before, after) in [(109.0, 109.01), (109.01, 109.0)] {
            let patch = select(&model, before, after, 0.0, 0.5);
            assert!(patch.widened && patch.inside[j]);
            let rejected = select(&model, before, after, 0.0, cap);
            assert!(rejected.cells.is_empty());
            assert_eq!(rejected.dropped.unsafe_border, 1);
        }
        // Use an open face for the reversal checks, in both orientations.
        model.geometry.areas[0].edit().0.faces[f].minimum_elevation = 107.0;
        let area = &model.geometry.areas[0];
        for sign in [-1.0, 1.0] {
            let mut start = vec![108.0; n];
            start[a] += sign * tol * 2.0;
            let q = sign
                * 0.02
                * storage(area, a, start[a])
                    .0
                    .min(storage(area, b, start[b]).0)
                / 30.0;
            let check = |opposite: f64, discharge, guard| {
                cut_hazard(
                    area,
                    f,
                    &start,
                    |cell| {
                        if cell == a {
                            108.0 - sign * opposite
                        } else {
                            108.0
                        }
                    },
                    discharge * 30.0,
                    tol,
                    guard,
                )
            };
            for guard in [CutGuard::WetDry, CutGuard::Off] {
                assert!(!check(2.0 * tol, q, guard).any());
                assert!(!check(-2.0 * tol, -q, guard).any());
            }
            let hazard = |opposite, discharge| check(opposite, discharge, CutGuard::Full);
            assert!(!hazard(0.5 * tol, q).any());
            assert!(!hazard(2.0 * tol, sign * 1e-12).any());
            assert!(!hazard(2.0 * tol, 0.49 * q).any());
            let mut counts = CutHazardCounts::default();
            hazard(2.0 * tol, q).record(&mut counts);
            assert_eq!(
                (counts.opposing_start_head, counts.opposing_end_head),
                (0, 1)
            );
            hazard(-2.0 * tol, -q).record(&mut counts);
            assert_eq!(
                (counts.opposing_start_head, counts.opposing_end_head),
                (1, 2)
            );
            let patch = select(&model, start[a], 108.0 - sign * 2.0 * tol, q, 0.5);
            assert!(patch.widened && patch.inside[j]);
            assert_eq!(
                select(&model, start[a], 108.0 - sign * 2.0 * tol, q, cap)
                    .dropped
                    .unsafe_border,
                1
            );
        }
    }

    #[test]
    fn substep_wet_cut_rejects_overtopping_and_uphill_pumping_during_a_piece() {
        for overtopping in [true, false] {
            let mut model = valley("30SEC", true);
            model.precipitation = None;
            let i = 12 * 30;
            let mesh = model.geometry.areas[0].edit().0;
            let n = mesh.physical_cell_count;
            let edge = mesh
                .cell_faces(i)
                .iter()
                .find(|e| other(mesh, e.face, i) == i + 1)
                .unwrap();
            let (f, sign) = (edge.face, f64::from(edge.orientation));
            if overtopping {
                // The first fine release opens an initially closed ridge.
                mesh.faces[f].minimum_elevation = 108.001;
            } else {
                // The frozen outward volume drains the donor below its wet neighbor.
                model.boundaries[0].clear();
            }
            let mut run = model
                .start_area(0, 2, crate::dw::faer_solver(), true, None, None)
                .unwrap();
            run.state.stage.fill(108.0);
            let mut coarse = Step {
                stage: run.state.stage.clone(),
                discharge: vec![0.0; run.state.discharge.len()],
                iterations: 1,
                maximum_volume_residual: 0.0,
            };
            if !overtopping {
                run.state.stage[i] += 0.001;
                coarse.stage[i] = run.state.stage[i];
                coarse.discharge[f] = 200.0 * sign;
            }
            let mut region = Region {
                cells: vec![i],
                inside: vec![false; n],
                ..Default::default()
            };
            region.inside[i] = true;
            let interval = Interval {
                model: &model,
                run: &run,
                coarse: &coarse,
                span: span(),
                rain_hours: [0.0; 2],
                rain: None,
            };
            assert!(
                matches!(
                    interval.trial(&region, Config::default()),
                    Err(Rejection::FrontAtCut)
                ),
                "overtopping={overtopping}"
            );
        }
    }

    #[test]
    fn substep_dry_draining_front_and_rapid_exchange_move_the_cut() {
        let mut model = valley("30SEC", true);
        model.boundaries[0].clear();
        let area = &model.geometry.areas[0];
        let mesh = &area.mesh;
        let n = mesh.physical_cell_count;
        let mut start: Vec<_> = mesh.cells[..n]
            .iter()
            .map(|cell| f64::from(cell.minimum_elevation) + 1.0)
            .collect();
        let seed = 12 * 30 + 14;
        let border = seed + 2;
        let beyond = border + 1;
        let outward = mesh
            .cell_faces(border)
            .iter()
            .find(|f| other(mesh, f.face, border) == beyond)
            .unwrap();
        let mut coarse = Step {
            stage: start.clone(),
            discharge: vec![0.0; mesh.faces.len()],
            iterations: 1,
            maximum_volume_residual: 0.0,
        };
        coarse.stage[seed] += 0.1;
        let mut refinement = Refiner::new(Config::default());
        refinement.previous_rate = vec![0.0; n];
        let mut marked = |z: &[f64], step: &Step| {
            let rates: Vec<_> = step
                .stage
                .iter()
                .zip(z)
                .map(|(b, a)| (b - a) / 30.0)
                .collect();
            refinement.select(&model, z, step, 30.0, &rates)
        };
        let region = marked(&start, &coarse);
        assert!(region.inside[border] && !region.inside[beyond] && !region.widened);
        let wet = start[border];
        start[border] -= 1.0;
        coarse.stage[border] = start[border];
        coarse.discharge[outward.face] = f64::from(outward.orientation);
        let expanded = marked(&start, &coarse);
        let check_off = |start: &[f64], coarse: &Step| {
            let mut extra = VecDeque::new();
            Border {
                area,
                start,
                coarse,
                dt: 30.0,
                stage_tolerance: model.areas[0].step.stage_tolerance,
                config: Config {
                    cut_guard: CutGuard::Off,
                    ..Config::default()
                },
            }
            .expand_unsafe_border(|j| region.inside[j], border, &mut extra);
            extra.iter().any(|&(j, _)| j == beyond)
        };
        assert!(check_off(&start, &coarse));
        assert!(expanded.inside[beyond] && expanded.widened);
        assert!(
            !expanded.inside[seed - 3],
            "the opposite border was already safe"
        );
        // Even if the donor is wet, rapid exchange is too close to the edge.
        start[border] = wet;
        coarse.stage[border] = wet;
        coarse.discharge[outward.face] *= storage(area, border, wet).0 / 30.0;
        assert!(marked(&start, &coarse).inside[beyond]);
        assert!(check_off(&start, &coarse));
        // A newly wet cell on the other side also moves a zero-flux cut.
        coarse.discharge.fill(0.0);
        start[beyond] -= 1.0;
        coarse.stage[beyond] = start[beyond] + 0.001;
        assert!(marked(&start, &coarse).inside[beyond]);
        assert!(!check_off(&start, &coarse));
        coarse.stage.iter_mut().for_each(|z| *z += 0.1);
        let dense = marked(&start, &coarse);
        assert!(dense.cells.is_empty());
        assert_eq!((dense.marked, dense.dropped.total()), (n, 1));
    }

    #[test]
    fn substep_adaptive_loss_commits_only_selected_cells_and_restores_after_failure() {
        use crate::model::redo_tests::adaptive_valley;
        let mut model = adaptive_valley(true);
        crate::model::regions::add_valley_region(&mut model);
        let face = model.boundaries[0][0].faces[0].index;
        model.reference_locations = vec![crate::reference_output::Locations::synthetic(
            "Release section",
            &[(face, 1.0)],
            &[],
        )];
        let n = model.geometry.areas[0].mesh.physical_cell_count;
        let span = Span {
            start: 30.0,
            end: 60.0,
            seconds: 30.0,
            share: 1.0,
        };
        let rain_hours = [30.0 / 3600.0, 60.0 / 3600.0];
        let bytes = |loss: &crate::infiltration::LossState<'_>| {
            let mut writer = crate::checkpoint::Writer::default();
            loss.save(&mut writer);
            writer.0
        };
        // Run the same interval with a good trial, a failed closure and
        // a one-iteration Newton limit to exercise both rejection paths.
        for (fail_closure, fail_solve) in [(false, false), (true, false), (false, true)] {
            let fail = fail_closure || fail_solve;
            let mut run = model
                .start_area(0, 3, crate::dw::faer_solver(), true, None, None)
                .unwrap();
            let mut refiner = Refiner::new(Config {
                max_fraction: 0.5,
                full_closure: true,
                ..Config::default()
            });
            let advance = |run: &mut AreaRun<'_>, start: f64, end: f64| {
                run.rain_sources(model.precipitation.as_ref().unwrap(), 0, start, end, 30.0)
                    .unwrap();
                for (rate, cell) in run.sources.iter_mut().zip(&run.geometry.mesh.cells) {
                    *rate *= f64::from(cell.surface_area);
                }
                run.advance(end * 3600.0, 30.0, None, &[]).unwrap()
            };
            let first = advance(&mut run, 0.0, rain_hours[0]);
            refiner.previous_rate = first
                .stage
                .iter()
                .zip(&run.state.stage)
                .map(|(b, a)| (b - a) / 30.0)
                .collect();
            run.replace_state(first);
            run.loss.as_mut().unwrap().accept_trial();
            run.forcing.accept_flow_stages();
            let start = run.before_step();
            let mut coarse = advance(&mut run, rain_hours[0], rain_hours[1]);
            let rates: Vec<_> = coarse
                .stage
                .iter()
                .zip(&run.state.stage)
                .map(|(b, a)| (b - a) / span.seconds)
                .collect();
            if !fail_solve {
                // Exercise a second independent storm history and undo both
                // provisional commits when the combined ledger is invalid.
                refiner.previous_rate[12 * 30 + 25] += 0.02;
            }
            let region = refiner.select(&model, &run.state.stage, &coarse, span.seconds, &rates);
            assert!(!region.cells.is_empty() && region.cells.len() < n);
            if !fail_solve {
                assert_eq!(
                    region.parts(&run.geometry.mesh, &mut refiner.depth).len(),
                    2
                );
            }
            let exterior = region.inside.iter().position(|&inside| !inside).unwrap();
            if fail_closure {
                // The local trial routes every piece and then fails its final
                // balance check. The original coarse trial must remain intact.
                coarse.stage[exterior] += 0.001;
            }
            let interval = Interval {
                model: &model,
                run: &run,
                coarse: &coarse,
                span,
                rain_hours,
                rain: start.rain.as_ref(),
            };
            let reference = interval.trial(&Region::full(n), Config::default()).unwrap();
            let fine = reference.loss.as_ref().unwrap();
            // Read the original coarse trial, then restore the old storm.
            let loss = run.loss.as_mut().unwrap();
            loss.accept_trial();
            let outer: Vec<_> = loss.cumulative_excess_ft().collect();
            let coarse_bytes = bytes(loss);
            let original = (coarse.stage.clone(), coarse.discharge.clone());
            loss.accept_trial();
            let diagnostic = run.diagnostics();
            if fail_solve {
                run.controls.max_iterations = 1;
            }
            assert_eq!(
                !fail,
                refiner
                    .refine(
                        &model,
                        &mut run,
                        &mut coarse,
                        span,
                        rain_hours,
                        start.rain.as_ref()
                    )
                    .unwrap()
            );
            // Inspect the trial commit before ordinary coarse bookkeeping.
            // A rejected attempt must leave zero signed volume behind.
            let samples = run.output.reference.as_mut().unwrap();
            samples.record(
                run.reference.unwrap(),
                crate::reference_output::AcceptedRow {
                    area: run.geometry,
                    forcing: &run.forcing,
                    state: &coarse,
                    initial: false,
                },
                true,
                false,
            );
            let volume = samples.line_base(0)[0]
                [fast_unsteady_results::twod::LineColumn::VolumeCumulative as usize];
            assert_eq!(
                volume.abs(),
                if fail { 0.0 } else { (3600.0 / 43560.0) as f32 }
            );
            let loss = run.loss.as_mut().unwrap();
            loss.accept_trial();
            let stats = run.output.substep.unwrap();
            assert_eq!(stats.full_fallbacks, 0);
            assert!(reference.perimeter.is_some());
            assert_eq!(stats.coarse_steps, 1);
            assert_eq!(stats.coarse_outer_iterations, diagnostic.outer as u64);
            assert_eq!(stats.coarse_inner_iterations, diagnostic.inner as u64);
            assert_eq!(
                stats.coarse_outer_iterations,
                stats.coarse_outer_on_unrefined + stats.coarse_outer_on_refined
            );
            assert_eq!(
                stats.coarse_inner_iterations,
                stats.coarse_inner_on_unrefined + stats.coarse_inner_on_refined
            );
            let trial = refiner.scratch.as_ref().unwrap();
            assert!(trial.state.iterations > 0);
            assert_eq!(
                stats.dropped_clusters,
                stats.dropped_clusters_by_reason.total()
            );
            if fail {
                assert_eq!(stats.coarse_outer_on_unrefined, diagnostic.outer as u64);
                assert_eq!(stats.coarse_inner_on_unrefined, diagnostic.inner as u64);
                assert_eq!(
                    stats.fine_substep_solves_discarded,
                    trial.state.iterations as u64
                );
                assert_eq!(stats.fine_substep_solves, 0);
                assert_eq!(stats.max_local_residual_ft, 0.0);
                assert!(stats.dropped_clusters > 0);
                let drops = stats.dropped_clusters_by_reason;
                assert_eq!(stats.dropped_clusters, region.admitted);
                assert_eq!(drops.closure > 0, fail_closure);
                assert_eq!(drops.failed_solve > 0, fail_solve);
                assert!(refiner.perimeter.is_none());
                assert!(bytes(loss) == coarse_bytes);
                assert_eq!((coarse.stage, coarse.discharge), original);
            } else {
                assert_eq!(stats.coarse_outer_on_refined, diagnostic.outer as u64);
                assert_eq!(stats.coarse_inner_on_refined, diagnostic.inner as u64);
                assert_eq!(stats.fine_substep_solves, trial.state.iterations as u64);
                assert_eq!(stats.fine_substep_solves_discarded, 0);
                assert_eq!(stats.max_local_residual_ft, trial.max_depth_residual.0);
                assert!(stats.max_local_residual_ft <= run.controls.volume_tolerance);
                assert_eq!(refiner.perimeter, reference.perimeter);
                let expected = outer.into_iter().zip(fine.cumulative_excess_ft());
                let mut differences = [0; 2];
                for (i, ((a, b), result)) in expected.zip(loss.cumulative_excess_ft()).enumerate() {
                    let inside = region.inside[i];
                    assert_eq!(result.to_bits(), if inside { b } else { a }.to_bits());
                    differences[usize::from(inside)] += usize::from(a.to_bits() != b.to_bits());
                }
                assert!(differences.into_iter().all(|count| count > 0));
            }
        }
    }

    #[test]
    fn substep_volume_convergence_saves_a_newton_iteration() {
        let model = valley("30SEC", true);
        let run = model
            .start_area(0, 1, crate::dw::faer_solver(), true, None, None)
            .unwrap();
        let mesh = &run.geometry.mesh;
        let i = 12 * 30 + 15;
        let mut region = Region {
            inside: vec![false; mesh.physical_cell_count],
            cells: vec![i],
            ..Region::default()
        };
        region.inside[i] = true;
        let terms = vec![FaceTerm::Closed; mesh.faces.len()];
        let controls = StepControls {
            seconds: 3.75,
            ..run.controls
        };
        // Cross the storage-table kink at two feet by a tiny amount. The
        // first Newton update meets the stage, volume and closure limits
        // but leaves enough residual for the roundoff rule to polish.
        let start = f64::from(mesh.cells[i].minimum_elevation) + 2.0 - 3e-7;
        let (held, slope) = storage(run.geometry, i, start);
        let mut rates = run.sources.clone();
        rates[i] = slope * (3e-7 + 1e-11) / controls.seconds;
        let solve = |convergence| {
            let mut state = Step {
                stage: run.state.stage.clone(),
                discharge: run.state.discharge.clone(),
                iterations: 0,
                maximum_volume_residual: 0.0,
            };
            state.stage[i] = start;
            let mut reference = state.stage.clone();
            let mut timer = Timer::new();
            let mut local = vec![0; mesh.physical_cell_count];
            let mut grid = Grid::new(
                &run,
                &region,
                &state,
                (30.0, 8),
                false,
                &mut local,
                &mut timer,
            )
            .unwrap();
            grid.solve(
                run.geometry,
                &mut state,
                (&terms, &[]),
                &rates,
                (controls, convergence),
                &mut reference,
            )
            .unwrap();
            assert!(state.maximum_volume_residual < 1e-11 * held);
            (
                state.iterations,
                state.stage[i].to_bits(),
                state.maximum_volume_residual,
            )
        };
        let strict = solve(Config::default().convergence);
        assert_eq!(strict, solve(Convergence::Roundoff));
        let volume = solve(Convergence::Volume);
        assert_eq!((strict.0, volume.0), (2, 1));
        assert!(volume.2 > strict.2);
    }

    #[test]
    fn substep_neumann_volume_has_both_signs_and_no_exterior_unknowns() {
        let model = valley("30SEC", true);
        let run = model
            .start_area(0, 1, crate::dw::faer_solver(), true, None, None)
            .unwrap();
        let mesh = &run.geometry.mesh;
        let i = 12 * 30 + 15;
        let mut region = Region {
            inside: vec![false; 720],
            cells: vec![i],
            ..Region::default()
        };
        region.inside[i] = true;
        let mut coarse = Step {
            stage: run.state.stage.clone(),
            discharge: run.state.discharge.clone(),
            iterations: 0,
            maximum_volume_residual: 0.0,
        };
        let terms = vec![FaceTerm::Closed; mesh.faces.len()];
        let mut reference = run.state.stage.clone();
        let controls = StepControls {
            seconds: 3.75,
            ..run.controls
        };
        // An isolated dry cell would be clamped. Reject the entire trial.
        let face = mesh.cell_faces(i)[0];
        coarse.discharge[face.face] = f64::from(face.orientation);
        let mut timer = Timer::new();
        let mut local = vec![0; mesh.physical_cell_count];
        let mut grid = Grid::new(
            &run,
            &region,
            &coarse,
            (30.0, 8),
            false,
            &mut local,
            &mut timer,
        )
        .unwrap();
        assert_eq!(grid.matrix.pattern.n, 1);
        assert_eq!(grid.border, [-3.75]);
        assert!(
            grid.solve(
                run.geometry,
                &mut coarse,
                (&terms, &[]),
                &run.sources,
                (controls, Convergence::Roundoff),
                &mut reference
            )
            .is_err()
        );
        assert_eq!(
            run.state.stage[i],
            f64::from(mesh.cells[i].minimum_elevation)
        );
        coarse.stage.clone_from(&run.state.stage);
        coarse.discharge[face.face] *= -1.0;
        let mut timer = Timer::new();
        let mut local = vec![0; mesh.physical_cell_count];
        let mut grid = Grid::new(
            &run,
            &region,
            &coarse,
            (30.0, 8),
            false,
            &mut local,
            &mut timer,
        )
        .unwrap();
        for _ in 0..8 {
            grid.solve(
                run.geometry,
                &mut coarse,
                (&terms, &[]),
                &run.sources,
                (controls, Convergence::Roundoff),
                &mut reference,
            )
            .unwrap();
        }
        assert!((storage(run.geometry, i, coarse.stage[i]).0 - 30.0).abs() < 1e-9);
        assert_eq!(
            coarse.stage[i + 1].to_bits(),
            run.state.stage[i + 1].to_bits()
        );
        assert_eq!(coarse.discharge[face.face], -f64::from(face.orientation));
    }
}
