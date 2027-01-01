//! Experimental refine-downwards diffusion wave. NOT HEC-RAS parity.
//!
//! A trial owns its stages, discharges, rain cursor and boundary memory until
//! every piece succeeds. Only the initial coarse solve uses the native grid
//! selection. A cut here is a prescribed volume, never a pressure coupling.

use super::{AreaRun, BoundaryKind, Model, RainState, Step, StepControls};
use crate::dw::{FaceTerm, face_discharge};
use crate::forcing::FaceForcing;
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use crate::mesh::Mesh;
use crate::pieces::Span;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};

pub const KEY: &str = "solver.dw_local_substep";
pub const DIFFERENCE: &str = "Experimental local time refinement toward a time-converged diffusion wave. NOT HEC-RAS parity.";
pub const TOL_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_TOL_FT";
pub const COUNT_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_M";
pub const RINGS_ENV: &str = "FAST_UNSTEADY_DW_LOCAL_RINGS";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub tol_ft: f64,
    pub count: usize,
    pub rings: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            tol_ft: 0.003,
            count: 8,
            rings: 2,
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
        Ok(self)
    }
}

impl Model {
    pub(crate) fn check_substep(&self) -> Result<(), String> {
        if let Some(gap) = self.drying_correction_gap() {
            return Err(format!("{KEY} does not support {gap}"));
        }
        if self.areas.len() != 1 || self.native_courant.is_some() || self.areas[0].step.theta != 1.0
        {
            return Err(format!(
                "{KEY} requires one fixed-step diffusion-wave area with theta = 1"
            ));
        }
        if self.boundaries.iter().flatten().any(|line| {
            matches!(&line.kind,
            BoundaryKind::Flow { series, .. } if series.has_negative_ordinate())
        }) {
            return Err(format!("{KEY} excludes flow-line withdrawals"));
        }
        if self.infiltration.iter().any(Option::is_some)
            || self.calibration.is_some()
            || !self.bridge_structure_cells.is_empty()
            || self.restart.is_some()
        {
            return Err(format!(
                "{KEY} excludes infiltration, calibration regions, bridges and restart input"
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub steps: u64,
    pub full_fallbacks: u64,
    pub largest_count: usize,
    pub fraction_mean: f64,
    pub fraction_max: f64,
    /// Sum of absolute storage minus net input over refined intervals (ft³).
    pub mass_closure_ft3: f64,
}

pub(super) struct Refiner {
    config: Config,
    previous_rate: Vec<f64>,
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

struct Region {
    inside: Vec<bool>,
    cells: Vec<usize>,
}

impl Region {
    fn mark(&mut self, i: usize) {
        if i < self.inside.len() && !self.inside[i] {
            self.inside[i] = true;
            self.cells.push(i);
        }
    }

    fn ring(&mut self, mesh: &Mesh, from: usize) {
        for p in from..self.cells.len() {
            let i = self.cells[p];
            for entry in mesh.cell_faces(i) {
                self.mark(other(mesh, entry.face, i));
            }
        }
    }

    // Sum outward faces before testing coverage. Two individually affordable
    // cuts on one cell can still overdraw that cell together.
    fn unsafe_border(
        &self,
        area: &FlowArea,
        start: &[f64],
        coarse: &Step,
        dt: f64,
        count: usize,
    ) -> bool {
        let mesh = &area.mesh;
        let wetting = |i: usize| {
            let bed = f64::from(mesh.cells[i].minimum_elevation);
            (start[i] <= bed) != (coarse.stage[i] <= bed)
        };
        for &i in &self.cells {
            let mut outward = 0.0;
            let mut exchange = 0.0;
            let mut divergence = 0.0;
            for entry in mesh.cell_faces(i) {
                let j = other(mesh, entry.face, i);
                let v = f64::from(entry.orientation) * coarse.discharge[entry.face] * dt;
                divergence += v;
                if j >= self.inside.len() || self.inside[j] {
                    continue;
                }
                if wetting(i) || wetting(j) {
                    return true;
                }
                outward += v.max(0.0);
                exchange += v.abs();
            }
            if exchange == 0.0 {
                continue;
            }
            let volume = storage(area, i, start[i]).0;
            // Rapid exchange relative to available water is also a poor
            // place to freeze flux, even where the net transfer is small.
            if outward / count as f64 >= volume
                || exchange > 0.5 * volume
                || divergence.abs() > 0.25 * volume
            {
                return true;
            }
        }
        false
    }
}

impl Refiner {
    pub(super) fn new(config: Config) -> Self {
        Self {
            config,
            previous_rate: Vec::new(),
        }
    }

    fn select(&self, model: &Model, start: &[f64], coarse: &Step, dt: f64) -> Region {
        let area = &model.geometry.areas[0];
        let mesh = &area.mesh;
        let mut region = Region {
            inside: vec![false; start.len()],
            cells: Vec::new(),
        };
        // No preceding accepted slope on the first interval.
        for (i, old) in self.previous_rate.iter().enumerate() {
            let rate = (coarse.stage[i] - start[i]) / dt;
            if (rate - old).abs() * dt * 0.5 > self.config.tol_ft {
                region.mark(i);
            }
        }
        if region.cells.is_empty() {
            return region;
        }
        // Sample whole external lines on the fine clock, including their
        // distribution and stage memory, even if only part was marked.
        for line in &model.boundaries[0] {
            for face in &line.faces {
                if let Some((cell, _)) = mesh.boundary_cell(face.index) {
                    region.mark(cell);
                }
            }
        }
        let mut from = 0;
        for _ in 0..self.config.rings {
            let end = region.cells.len();
            region.ring(mesh, from);
            from = end;
        }
        let active = start
            .iter()
            .enumerate()
            .filter(|&(i, z)| z.max(coarse.stage[i]) > f64::from(mesh.cells[i].minimum_elevation))
            .count();
        while region.cells.len() * 2 <= active
            && region.unsafe_border(area, start, coarse, dt, self.config.count)
        {
            let end = region.cells.len();
            region.ring(mesh, from);
            from = end;
            if region.cells.len() == end {
                break;
            }
        }
        if region.cells.len() * 2 > active {
            region = Region::full(start.len());
        }
        region
    }
}

impl Region {
    fn full(n: usize) -> Self {
        Self {
            inside: vec![true; n],
            cells: (0..n).collect(),
        }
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
    edges: Vec<Edge>,
    border: Vec<f64>,
    cut_cells: Vec<usize>,
    max_depth_residual: (f64, i32),
    solver: Box<dyn LinearSolver>,
    full: bool,
}

impl<'a> Grid<'a> {
    fn new(
        run: &AreaRun<'_>,
        region: &'a Region,
        coarse: &Step,
        dt: f64,
        m: usize,
    ) -> Result<Self, String> {
        let mesh = &run.geometry.mesh;
        let n = region.cells.len();
        let full = n == mesh.physical_cell_count;
        let mut local = vec![usize::MAX; mesh.physical_cell_count];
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
        let mut cut_cells = Vec::new();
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
                    Some(usize::MAX) => {
                        if cut_cells.last() != Some(&cell) {
                            cut_cells.push(cell);
                        }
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
        let mut solver = run.engine.refinement_solver()?;
        if full {
            solver.analyze(&pattern).map_err(|e| e.to_string())?;
        }
        let matrix = CsrMatrix {
            values: vec![0.0; pattern.nnz()],
            pattern,
        };
        Ok(Self {
            region,
            matrix,
            edges,
            border,
            cut_cells,
            max_depth_residual: (0.0, -1),
            solver,
            full,
        })
    }

    /// Storage is piecewise linear. Newton's matrix is the storage slope
    /// plus the pressure Laplacian, with coefficients frozen at piece start.
    /// Recompute the actual balance after every solve, including dry cells.
    fn solve(
        &mut self,
        area: &FlowArea,
        state: &mut Step,
        terms: &[FaceTerm],
        rates: &[f64],
        controls: StepControls,
        reference: &mut [f64],
    ) -> Result<(), String> {
        let dt = controls.seconds;
        let cells = &self.region.cells;
        let n = cells.len();
        let mut rhs = vec![0.0; n];
        let mut delta = vec![0.0; n];
        let target: Vec<_> = cells
            .iter()
            .enumerate()
            .map(|(row, &i)| storage(area, i, state.stage[i]).0 + rates[i] * dt + self.border[row])
            .collect();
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
                balanced &= error <= roundoff && error <= controls.volume_tolerance * surface;
                residual = residual.max(error);
                crate::dw::update_maximum(&mut depth_residual, error / surface, i);
            }
            if balanced && correction <= controls.stage_tolerance {
                if depth_residual.0 > self.max_depth_residual.0 || self.max_depth_residual.1 < 0 {
                    self.max_depth_residual = depth_residual;
                }
                state.maximum_volume_residual = state.maximum_volume_residual.max(residual);
                state.iterations += it;
                return Ok(());
            }
            if it == controls.max_iterations {
                break;
            }
            // faer's one-shot path factors disconnected blocks separately,
            // just as on a partial correction. A full retry reuses its pattern.
            if self.full {
                self.solver
                    .factor_solve_analyzed(&self.matrix, &rhs, &mut delta)
            } else {
                self.solver
                    .analyze_and_factor_solve(&self.matrix, &rhs, &mut delta)
            }
            .map_err(|e| e.to_string())?;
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

struct Trial<'a> {
    state: Step,
    reference: Vec<f64>,
    forcing: FaceForcing<'a>,
    rain: Option<RainState>,
    depths: Vec<f64>,
    inflow: f64,
    outflow: f64,
    rain_volume: f64,
    max_depth_residual: (f64, i32),
    mass_error: f64,
}

impl Trial<'_> {
    fn closure(&self, area: &FlowArea, start: &[f64]) -> f64 {
        let change: f64 = start
            .iter()
            .enumerate()
            .map(|(i, &z)| storage(area, i, self.state.stage[i]).0 - storage(area, i, z).0)
            .sum();
        (change - (self.rain_volume + self.inflow - self.outflow)).abs()
    }
}

struct Interval<'a, 'b> {
    model: &'a Model,
    run: &'b AreaRun<'a>,
    coarse: &'b Step,
    span: Span,
    hours: f64,
    rain: Option<&'b RainState>,
}

impl<'a> Interval<'a, '_> {
    fn trial(&self, region: &Region, m: usize) -> Result<Trial<'a>, String> {
        let run = self.run;
        let area = run.geometry;
        let n = area.mesh.physical_cell_count;
        let dt = self.span.seconds / m as f64;
        let controls = StepControls {
            seconds: dt,
            ..run.controls
        };
        let mut grid = Grid::new(run, region, self.coarse, self.span.seconds, m)?;
        let mut forcing = FaceForcing::new(area, &self.model.boundaries[0])?;
        forcing.sync_stages_of(&run.forcing);
        forcing.set_theta(1.0);
        let mut trial = Trial {
            state: Step {
                stage: run.state.stage.clone(),
                discharge: self.coarse.discharge.clone(),
                iterations: 0,
                maximum_volume_residual: 0.0,
            },
            reference: run.engine.outer_reference().to_vec(),
            forcing,
            rain: self.rain.cloned(),
            depths: vec![0.0; n],
            inflow: 0.0,
            outflow: 0.0,
            rain_volume: 0.0,
            max_depth_residual: (0.0, -1),
            mass_error: 0.0,
        };
        let mut rates = vec![0.0; n];
        let mut begin = self.hours;
        for k in 1..=m {
            let end = if k == m {
                self.span.end
            } else {
                self.span.start + dt * k as f64
            };
            let hours = self.hours + dt * k as f64 / 3600.0;
            if let Some((rain, stencil)) = self.model.rain_for_area(0) {
                rain.step_rates(
                    stencil,
                    trial.rain.as_mut().ok_or("missing rain snapshot")?,
                    begin,
                    hours,
                    dt,
                    &mut rates,
                )?;
                for &i in &region.cells {
                    if !rates[i].is_finite() || rates[i] < 0.0 {
                        return Err("invalid rain rate".into());
                    }
                    trial.depths[i] += rates[i] * dt;
                    rates[i] *= f64::from(area.mesh.cells[i].surface_area);
                    trial.rain_volume += rates[i] * dt;
                }
            }
            begin = hours;
            // The gradient stencils use mesh indices. Evaluate them with the
            // exterior at z^n. No cut conductance enters the local matrix.
            for line in &self.model.boundaries[0] {
                if let BoundaryKind::Flow { series, .. } = &line.kind
                    && series.at(end) < 0.0
                {
                    return Err("flow-line withdrawals are unsupported".into());
                }
            }
            let terms =
                trial
                    .forcing
                    .update_with_ramp(&trial.state.stage, end, 1.0, None, dt, &[])?;
            for &i in &region.cells {
                trial.reference[i] = trial.state.stage[i];
            }
            grid.solve(
                area,
                &mut trial.state,
                terms,
                &rates,
                controls,
                &mut trial.reference,
            )?;
            // A front can cross and recede during the interval, invisible
            // to a test of the coarse endpoints alone.
            for &i in &grid.cut_cells {
                let bed = f64::from(area.mesh.cells[i].minimum_elevation);
                if (run.state.stage[i] <= bed) != (trial.state.stage[i] <= bed) {
                    return Err("wetting or drying front reached the cut".into());
                }
            }
            for edge in &grid.edges {
                if edge.neighbor.is_none() {
                    let v = edge.sign * trial.state.discharge[edge.face] * dt;
                    trial.inflow += (-v).max(0.0);
                    trial.outflow += v.max(0.0);
                }
            }
            trial.forcing.accept_flow_stages();
        }
        // Exterior and cut discharges already have the coarse values. Keep
        // exterior rain on the same clock as its accepted storage.
        for (i, &inside) in region.inside.iter().enumerate() {
            if !inside {
                trial.state.stage[i] = self.coarse.stage[i];
                trial.rain_volume += run.sources[i] * self.span.seconds;
                if let Some(rain) = &run.rain {
                    trial.depths[i] = rain.step[i];
                }
            }
        }
        let moved = trial.inflow + trial.outflow + trial.rain_volume;
        let held: f64 = run
            .state
            .stage
            .iter()
            .enumerate()
            .map(|(i, &z)| storage(run.geometry, i, z).0)
            .sum();
        let error = trial.closure(run.geometry, &run.state.stage);
        if !error.is_finite() || error > 1e-11 * (held + moved).max(1.0) {
            return Err(format!("volume imbalance of {error} ft³"));
        }
        trial.max_depth_residual = grid.max_depth_residual;
        trial.mass_error = error;
        Ok(trial)
    }
}

impl Refiner {
    /// Return true when this interval's volumes were booked on the fine
    /// clock. A false return leaves the coarse state and normal booking alone.
    pub(super) fn refine<'a>(
        &mut self,
        model: &'a Model,
        run: &mut AreaRun<'a>,
        coarse: &mut Step,
        span: Span,
        hours: f64,
        rain: Option<&RainState>,
    ) -> Result<bool, String> {
        let n = run.state.stage.len();
        let diagnostic = run.diagnostics();
        let converged = diagnostic.status >= 0
            && f64::from(diagnostic.residual.0.abs()) <= run.controls.volume_tolerance
            && f64::from(diagnostic.correction.0.abs()) <= run.controls.stage_tolerance;
        let mut region = if converged {
            self.select(model, &run.state.stage, coarse, span.seconds)
        } else {
            Region::full(n)
        };
        let refined = !region.cells.is_empty();
        if refined {
            let interval = Interval {
                model,
                run,
                coarse,
                span,
                hours,
                rain,
            };
            let mut count = self.config.count;
            let local = if region.cells.len() < n {
                interval.trial(&region, count).ok()
            } else {
                None
            };
            let trial = match local {
                Some(trial) => trial,
                None => {
                    region = Region::full(n);
                    // A failed trial has mutated only its own scratch. Even
                    // the rain and line cursors restart at the coarse start.
                    loop {
                        match interval.trial(&region, count) {
                            Ok(result) => break result,
                            Err(_) if count < self.config.count << crate::pieces::REDO_HALVINGS => {
                                count *= 2
                            }
                            Err(e) => {
                                return Err(format!(
                                    "{KEY}: full mesh failed in {count} pieces at {} s: {e}",
                                    span.end
                                ));
                            }
                        }
                    }
                }
            };
            let stats = run.output.substep.get_or_insert_default();
            stats.steps += 1;
            stats.largest_count = stats.largest_count.max(count);
            stats.full_fallbacks += u64::from(region.cells.len() == n);
            let fraction = region.cells.len() as f64 / n as f64;
            stats.fraction_mean += (fraction - stats.fraction_mean) / stats.steps as f64;
            stats.fraction_max = stats.fraction_max.max(fraction);
            stats.mass_closure_ft3 += trial.mass_error;
            run.volume.flux_in += trial.inflow;
            run.volume.flux_out += trial.outflow;
            run.volume.source_volume += trial.rain_volume;
            if let Some((rain, cursor)) = run.rain.as_mut().zip(trial.rain) {
                rain.state = cursor;
                rain.step = trial.depths;
            }
            run.forcing = trial.forcing;
            run.engine.record_refinement(
                &trial.state,
                trial.reference,
                fraction,
                trial.max_depth_residual,
            );
            *coarse = trial.state;
        }
        self.previous_rate.clear();
        self.previous_rate.extend(
            coarse
                .stage
                .iter()
                .zip(&run.state.stage)
                .map(|(end, start)| (end - start) / span.seconds),
        );
        Ok(refined)
    }
}

#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::*;
    use crate::model::redo_tests::valley;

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
        let marked = |z: &[f64], step: &Step| refinement.select(&model, z, step, 30.0);
        let region = marked(&start, &coarse);
        assert!(region.inside[border] && !region.inside[beyond]);
        let wet = start[border];
        start[border] -= 1.0;
        coarse.stage[border] = start[border];
        coarse.discharge[outward.face] = f64::from(outward.orientation);
        assert!(marked(&start, &coarse).inside[beyond]);
        // Even if the donor is wet, rapid exchange is too close to the edge.
        start[border] = wet;
        coarse.stage[border] = wet;
        coarse.discharge[outward.face] *= storage(area, border, wet).0 / 30.0;
        assert!(marked(&start, &coarse).inside[beyond]);
        // A newly wet cell on the other side also moves a zero-flux cut.
        coarse.discharge.fill(0.0);
        start[beyond] -= 1.0;
        coarse.stage[beyond] = start[beyond] + 0.001;
        assert!(marked(&start, &coarse).inside[beyond]);
        coarse.stage.iter_mut().for_each(|z| *z += 0.1);
        assert_eq!(marked(&start, &coarse).cells.len(), n);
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
            cells: Vec::new(),
        };
        region.mark(i);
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
        let mut grid = Grid::new(&run, &region, &coarse, 30.0, 8).unwrap();
        assert_eq!(grid.matrix.pattern.n, 1);
        assert_eq!(grid.border, [-3.75]);
        assert!(
            grid.solve(
                run.geometry,
                &mut coarse,
                &terms,
                &run.sources,
                controls,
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
        let mut grid = Grid::new(&run, &region, &coarse, 30.0, 8).unwrap();
        for _ in 0..8 {
            grid.solve(
                run.geometry,
                &mut coarse,
                &terms,
                &run.sources,
                controls,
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
