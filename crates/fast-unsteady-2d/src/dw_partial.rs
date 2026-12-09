//! Local corrections after the full DW solve isolates a persistent stage change.

use crate::dw::{
    FaceTerm, PreparedFaces, RESIDUAL_AREA_FRACTION, StageFace, StepControls, update_maximum,
};
use crate::mesh::Mesh;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::collections::VecDeque;

const FRINGE: u8 = 5;
/// Native `PARTIAL_GRID_FRACTION_DW`, read at run time from the solver controls.
const PARTIAL_FRACTION: f64 = 0.3;
const OUTSIDE: u8 = u8::MAX;

pub(crate) struct PartialGrid {
    levels: Vec<u8>,
    cells: Vec<usize>,
}

pub(crate) struct PartialStep<'a> {
    pub mesh: &'a Mesh,
    pub face_slots: &'a [Option<usize>],
    pub full: &'a CsrMatrix,
    pub stage_faces: &'a [StageFace],
    pub prepared: PreparedFaces<'a>,
    /// Stored volume plus sources, before any face term.
    pub base_target: &'a [f64],
    pub face_terms: &'a [FaceTerm],
    pub controls: StepControls,
    /// Opt-in strict volume conservation (`FAST_UNSTEADY_STRICT_VOLUME=1`, outside 7.0.2 parity).
    pub strict_volume: bool,
}

pub(crate) struct PartialCorrection {
    pub stage: Vec<f64>,
    /// Stage before the last local solve: native counts each local solve as an outer
    /// iteration, and the last one starts here.
    pub reference: Vec<f64>,
    /// Local solves, one per native outer iteration.
    pub solves: usize,
    pub maximum_volume_residual: f64,
    pub residual: (f64, i32),
    pub correction: (f64, i32),
}

/// The current solver grid when a later outer iteration selects a local grid.
pub(crate) struct CurrentGrid<'a> {
    /// Physical and ghost cells of a reduced grid, sorted. `None` for the full mesh.
    pub cells: Option<&'a [usize]>,
}

impl CurrentGrid<'_> {
    fn contains(&self, cell: usize) -> bool {
        self.cells
            .is_none_or(|cells| cells.binary_search(&cell).is_ok())
    }
}

impl PartialGrid {
    /// Native `evaluateprtnextloop*grid` and `initprtdynamic`. Seed every cell whose
    /// outer correction exceeds the stage tolerance, including ghost cells, and expand
    /// five face hops. The candidate replaces the current grid only if its physical and
    /// ghost cells do not exceed the truncated 0.3 fraction of the current grid's cells.
    pub(crate) fn select(
        mesh: &Mesh,
        stage: &[f64],
        outer_stage: &[f64],
        previous_stage: &[f64],
        first_outer: bool,
        tolerance: f64,
        current: &CurrentGrid<'_>,
    ) -> Option<Self> {
        let n = mesh.physical_cell_count;
        let total = mesh.cells.len();
        let mut levels = vec![OUTSIDE; total];
        let mut queue = VecDeque::new();
        for (cell, (&current_stage, &previous)) in stage.iter().zip(outer_stage).enumerate() {
            if (current_stage - previous).abs() > tolerance && current.contains(cell) {
                levels[cell] = 0;
            }
        }
        // A ghost's outer correction compares the raw stage of its physical cell with the
        // ghost value at the start of the outer iteration. Before the first outer iteration
        // that value is the accepted ghost stage, floored at the face invert.
        for face in &mesh.faces {
            let [a, b] = face.cells;
            let (cell, ghost) = match (a < n, b < n) {
                (true, false) => (a, b),
                (false, true) => (b, a),
                _ => continue,
            };
            let reference = if first_outer {
                previous_stage[cell].max(f64::from(face.minimum_elevation))
            } else {
                outer_stage[cell]
            };
            if (stage[cell] - reference).abs() > tolerance && current.contains(ghost) {
                levels[ghost] = 0;
            }
        }
        queue.extend((0..total).filter(|&cell| levels[cell] == 0));
        let limit =
            (current.cells.map_or(total, <[usize]>::len) as f64 * PARTIAL_FRACTION) as usize;
        if queue.is_empty() || queue.len() > limit {
            return None;
        }
        let mut count = queue.len();
        while let Some(cell) = queue.pop_front() {
            let level = levels[cell];
            if level == FRINGE {
                break;
            }
            for entry in mesh.cell_faces(cell) {
                let [a, b] = mesh.faces[entry.face].cells;
                let other = if a == cell { b } else { a };
                if levels[other] == OUTSIDE {
                    levels[other] = level + 1;
                    queue.push_back(other);
                    count += 1;
                }
            }
            if count > limit {
                return None;
            }
        }
        // The fringe does not expand, but native still marks its ghost cells.
        for cell in 0..n {
            if levels[cell] == FRINGE {
                for entry in mesh.cell_faces(cell) {
                    let [a, b] = mesh.faces[entry.face].cells;
                    let other = if a == cell { b } else { a };
                    if other >= n && levels[other] == OUTSIDE {
                        levels[other] = FRINGE;
                        count += 1;
                    }
                }
            }
        }
        if count > limit {
            return None;
        }
        levels.truncate(n);
        let cells: Vec<_> = (0..n).filter(|&cell| levels[cell] != OUTSIDE).collect();
        if cells.is_empty() {
            return None;
        }
        Some(Self { levels, cells })
    }

    pub(crate) fn active_percent(&self) -> f32 {
        (100.0 * (self.cells.len() as f64 / self.levels.len() as f64)) as f32
    }

    fn keeps(&self, a: usize, b: usize) -> bool {
        let (a, b) = (self.levels[a], self.levels[b]);
        a != OUTSIDE && b != OUTSIDE && (a < FRINGE || b < FRINGE)
    }

    pub(crate) fn try_correction(
        &self,
        step: PartialStep<'_>,
        stage: &[f64],
        mut storage_at: impl FnMut(usize, f64) -> (f64, f64),
        backend: &str,
    ) -> Result<Option<PartialCorrection>, String> {
        let Some(mut solver) = variable_pattern_solver(backend) else {
            return Ok(None);
        };
        let mesh = step.mesh;
        let len = self.cells.len();
        let mut positions = vec![usize::MAX; mesh.physical_cell_count];
        for (position, &cell) in self.cells.iter().enumerate() {
            positions[cell] = position;
        }
        // Group stage BC faces by local active row once, preserving step.stage_faces order.
        let mut active_stage_faces: Vec<(usize, StageFace)> = step
            .stage_faces
            .iter()
            .filter_map(|&sf| {
                let pos = positions[sf.cell];
                (pos != usize::MAX).then_some((pos, sf))
            })
            .collect();
        active_stage_faces.sort_by_key(|&(pos, _)| pos);
        let mut stage_cursor = 0usize;

        let full = step.full;
        let mut matrix = CsrMatrix {
            pattern: CsrPattern {
                n: len,
                row_ptr: vec![0],
                col_idx: Vec::new(),
            },
            values: Vec::new(),
        };
        let mut local_diagonal = Vec::with_capacity(len);
        let mut local_interior_weights = if step.strict_volume {
            Vec::with_capacity(len)
        } else {
            Vec::new()
        };
        let mut target = Vec::with_capacity(len);
        let mut rhs = Vec::with_capacity(len);
        for (pos, &cell) in self.cells.iter().enumerate() {
            let (volume, area) = storage_at(cell, stage[cell]);
            let mut weights = 0.0;
            // Native rebuilds a local cell's balance from its stored volume and takes the
            // boundary-flux and cut-face volumes in the cell's face order (BaldEagle p18 cell
            // 3200 at 29.1 h: two cut faces, then the Dam gate inflow).
            let mut balance = step.base_target[cell];
            for entry in mesh.cell_faces(cell) {
                let face = entry.face;
                if let FaceTerm::Flux { discharge } = step.face_terms[face] {
                    if discharge.is_finite()
                        && let Some((_, sign)) = mesh.boundary_cell(face)
                    {
                        balance -= step.controls.seconds * f64::from(sign) * discharge;
                    }
                    continue;
                }
                let Some(slot) = step.face_slots[face] else {
                    continue;
                };
                let [a, b] = mesh.faces[face].cells;
                if self.keeps(a, b) {
                    weights -= full.values[slot];
                } else if full.values[slot] != 0.0 {
                    let discharge = step.prepared.pressure[face].cut_discharge(stage[a], stage[b]);
                    balance -= (discharge * step.controls.seconds) * f64::from(entry.orientation);
                }
            }
            if step.strict_volume {
                local_interior_weights.push(weights);
            }
            while stage_cursor < active_stage_faces.len() && active_stage_faces[stage_cursor].0 == pos
            {
                let boundary = active_stage_faces[stage_cursor].1;
                let weight = step.prepared.outer_stage_weights[boundary.index];
                weights += weight;
                balance += weight * boundary.elevation;
                stage_cursor += 1;
            }

            local_diagonal.push(weights);
            target.push(balance);
            rhs.push(balance - volume);
            matrix.pattern.col_idx.push(pos);
            let diagonal = weights + area;
            matrix.values.push(if diagonal == 0.0 {
                let cell_area = f64::from(mesh.cells[cell].surface_area);
                if step.strict_volume && cell_area == 0.0 {
                    1.0
                } else {
                    cell_area
                }
            } else {
                diagonal
            });
            let row = &full.pattern.row_ptr;
            for index in row[cell] + 1..row[cell + 1] {
                let col = full.pattern.col_idx[index];
                if positions[col] != usize::MAX {
                    matrix.pattern.col_idx.push(positions[col]);
                    let value = if self.keeps(cell, col) {
                        full.values[index]
                    } else {
                        0.0
                    };
                    matrix.values.push(value);
                }
            }
            matrix.pattern.row_ptr.push(matrix.values.len());
        }
        if step.strict_volume {
            self.guard_disconnected_dry_components(
                mesh,
                step.face_slots,
                full,
                &positions,
                &local_interior_weights,
                &mut matrix,
            );
        }

        let mut pressure = vec![0.0; len];
        local_pressure_product(
            full,
            &matrix,
            &local_diagonal,
            &self.cells,
            &positions,
            &self.levels,
            stage,
            &mut pressure,
        );
        let mut first_residual = (0.0, -1);
        for ((balance, &p), &cell) in rhs.iter_mut().zip(&pressure).zip(&self.cells) {
            *balance -= p;
            if step.strict_volume || stage[cell] > f64::from(mesh.cells[cell].minimum_elevation) {
                let area = storage_at(cell, stage[cell])
                    .1
                    .max(RESIDUAL_AREA_FRACTION * f64::from(mesh.cells[cell].surface_area));
                update_maximum(&mut first_residual, balance.abs() / area, cell);
            }
        }
        solver
            .analyze(&matrix.pattern)
            .map_err(|error| error.to_string())?;
        let mut delta = vec![0.0; len];
        solver
            .factor_solve(&matrix, &rhs, &mut delta)
            .map_err(|error| error.to_string())?;

        // Native iterates on the local grid with the matrix of its first solve: each further
        // solve takes the residual at the corrected stage (MKL phase 23 on the same values).
        // The correction it tests and reports is the last increment (BaldEagle p18 at
        // 35.04 h: a first local correction of 0.0115 ft, then a second of 1e-13 ft).
        let mut corrected = stage.to_vec();
        let mut before_local = vec![0.0; len];
        let mut inner = 1;
        // Native reports the residual it evaluated before the last solve.
        let mut before_last = first_residual;
        let (maximum_volume_residual, maximum_depth, maximum_correction, reference) = loop {
            for (pos, (&cell, &correction)) in self.cells.iter().zip(&delta).enumerate() {
                if !correction.is_finite() {
                    return Err(format!(
                        "cell {cell}: non-finite partial DW stage correction"
                    ));
                }
                before_local[pos] = corrected[cell];
                corrected[cell] += correction;
            }
            local_pressure_product(
                full,
                &matrix,
                &local_diagonal,
                &self.cells,
                &positions,
                &self.levels,
                &corrected,
                &mut pressure,
            );
            let mut maximum_volume_residual: f64 = 0.0;
            let mut maximum_depth = (0.0, -1);
            let mut maximum_correction = (0.0, -1);
            let mut settled = true;
            for (pos, ((&cell, &balance), next)) in
                self.cells.iter().zip(&target).zip(&mut rhs).enumerate()
            {
                let geometry = &mesh.cells[cell];
                let elevation = corrected[cell];
                let (volume, area) = storage_at(cell, elevation);
                *next = (balance - volume) - pressure[pos];
                let residual = next.abs();
                maximum_volume_residual = maximum_volume_residual.max(residual);
                if elevation > f64::from(geometry.minimum_elevation) {
                    let area = area.max(RESIDUAL_AREA_FRACTION * f64::from(geometry.surface_area));
                    let increment = (elevation - before_local[pos]).abs();
                    update_maximum(&mut maximum_depth, residual / area, cell);
                    update_maximum(&mut maximum_correction, increment, cell);
                    if increment >= step.controls.stage_tolerance
                        || residual / area >= step.controls.volume_tolerance
                    {
                        settled = false;
                    }
                } else if step.strict_volume {
                    let area = area.max(RESIDUAL_AREA_FRACTION * f64::from(geometry.surface_area));
                    update_maximum(&mut maximum_depth, residual / area, cell);
                    if residual / area >= step.controls.volume_tolerance {
                        settled = false;
                    }
                }
            }
            if settled {
                let mut reference = corrected.clone();
                for (&cell, &prev) in self.cells.iter().zip(&before_local) {
                    reference[cell] = prev;
                }
                break (
                    maximum_volume_residual,
                    maximum_depth,
                    maximum_correction,
                    reference,
                );
            }
            // If the local grid does not settle the balance, continue on the full mesh
            // from the prior stage.
            if inner == step.controls.max_iterations {
                return Ok(None);
            }
            inner += 1;
            before_last = maximum_depth;
            solver
                .factor_solve(&matrix, &rhs, &mut delta)
                .map_err(|error| error.to_string())?;
        };
        Ok(Some(PartialCorrection {
            stage: corrected,
            reference,
            solves: inner,
            maximum_volume_residual,
            residual: if inner > 1 {
                before_last
            } else if first_residual.0 < step.controls.volume_tolerance {
                first_residual
            } else {
                maximum_depth
            },
            correction: maximum_correction,
        }))
    }

    /// Safeguard any completely dry disconnected component in the local partial-grid matrix
    /// (zero storage slope and no stage-BC anchor on any cell in the component) so the local
    /// SPD factorization stays nonsingular under `FAST_UNSTEADY_STRICT_VOLUME=1`.
    fn guard_disconnected_dry_components(
        &self,
        mesh: &Mesh,
        face_slots: &[Option<usize>],
        full: &CsrMatrix,
        positions: &[usize],
        local_interior_weights: &[f64],
        matrix: &mut CsrMatrix,
    ) {
        let len = self.cells.len();
        let row_ptr = &matrix.pattern.row_ptr;
        let Some(start_pos) = (0..len).find(|&p| {
            local_interior_weights[p] > 0.0
                && matrix.values[row_ptr[p]] <= local_interior_weights[p]
        }) else {
            return;
        };
        let mut state = vec![0u8; len];
        let mut queue = VecDeque::new();
        let mut component = Vec::new();
        for seed in start_pos..len {
            if state[seed] != 0
                || local_interior_weights[seed] <= 0.0
                || matrix.values[row_ptr[seed]] > local_interior_weights[seed]
            {
                continue;
            }
            queue.clear();
            component.clear();
            state[seed] = 1;
            queue.push_back(seed);
            component.push(seed);
            let mut anchored = false;
            'bfs: while let Some(pos) = queue.pop_front() {
                let cell = self.cells[pos];
                for entry in mesh.cell_faces(cell) {
                    let Some(slot) = face_slots[entry.face] else {
                        continue;
                    };
                    if full.values[slot] == 0.0 {
                        continue;
                    }
                    let [a, b] = mesh.faces[entry.face].cells;
                    if !self.keeps(a, b) {
                        continue;
                    }
                    let other_cell = if a == cell { b } else { a };
                    let other = positions[other_cell];
                    if other == usize::MAX {
                        continue;
                    }
                    if state[other] == 2
                        || matrix.values[row_ptr[other]] > local_interior_weights[other]
                    {
                        anchored = true;
                        break 'bfs;
                    }
                    if state[other] == 0 {
                        state[other] = 1;
                        queue.push_back(other);
                        component.push(other);
                    }
                }
            }
            if !anchored {
                for &p in &component {
                    let area = f64::from(mesh.cells[self.cells[p]].surface_area);
                    matrix.values[row_ptr[p]] += if area > 0.0 { area } else { 1.0 };
                }
            }
            for &p in &component {
                state[p] = 2;
            }
        }
    }
}

/// Compute the local rows of `pressure_product` over `cells` only, without cloning the full
/// CSR pattern or iterating over inactive rows. Preserves the exact native 4-way grouping and
/// reversed tail (including zeroed cut slots in `full.pattern`) so every entry in `out` is
/// bitwise identical to running `dw::pressure_product` on the full mesh.
#[allow(clippy::too_many_arguments)]
fn local_pressure_product(
    full: &CsrMatrix,
    local_matrix: &CsrMatrix,
    local_diagonal: &[f64],
    cells: &[usize],
    positions: &[usize],
    levels: &[u8],
    stage: &[f64],
    out: &mut [f64],
) {
    let full_pattern = &full.pattern;
    let keeps = |a: usize, b: usize| {
        let (la, lb) = (levels[a], levels[b]);
        la != OUTSIDE && lb != OUTSIDE && (la < FRINGE || lb < FRINGE)
    };
    for (pos, (&cell, value)) in cells.iter().zip(out.iter_mut()).enumerate() {
        let start = full_pattern.row_ptr[cell];
        let end = full_pattern.row_ptr[cell + 1];
        let product = |index: usize| {
            if index == start {
                local_diagonal[pos] * stage[cell]
            } else {
                let col = full_pattern.col_idx[index];
                let coefficient = if positions[col] != usize::MAX && keeps(cell, col) {
                    full.values[index]
                } else {
                    0.0
                };
                coefficient * stage[col]
            }
        };
        let tail = start + (end - start) / 4 * 4;
        let mut sum = 0.0;
        for i in (start..tail).step_by(4) {
            sum += (product(i) + product(i + 2)) + (product(i + 1) + product(i + 3));
        }
        for i in (tail..end).rev() {
            sum += product(i);
        }
        *value = sum;
    }
    let local_pattern = &local_matrix.pattern;
    for (pos, &cell) in cells.iter().enumerate() {
        let z = stage[cell];
        for index in local_pattern.row_ptr[pos] + 1..local_pattern.row_ptr[pos + 1] {
            out[local_pattern.col_idx[index]] += local_matrix.values[index] * z;
        }
    }
}

pub(crate) fn variable_pattern_solver(backend: &str) -> Option<Box<dyn LinearSolver>> {
    match backend {
        #[cfg(feature = "mkl-link")]
        "mkl-pardiso" => Some(Box::new(
            fast_unsteady_linalg::pardiso::PardisoSolver::native_spd(true),
        )),
        #[cfg(feature = "faer")]
        "faer-sparse-cholesky" => Some(crate::dw::faer_solver()),
        "amg-spd" => Some(crate::dw::amg_solver()),
        #[cfg(feature = "gpu-cuda")]
        "gpu-amg-spd" => Some(crate::dw::gpu_amg_solver()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dw::pressure_product;

    #[test]
    fn local_pressure_product_is_bitwise_identical_to_full_mesh() {
        // 6x6 grid with diagonal + 6-neighbor couplings (triggers 4-way unroll + reversed tail).
        let side = 6usize;
        let n = side * side;
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                col_idx.push(u);
                values.push(100.0 + u as f64);
                let mut nbrs = Vec::new();
                for (dr, dc) in [(0, 1), (1, 0), (1, 1), (1, 2), (2, 0)] {
                    if r + dr < side && c + dc < side {
                        nbrs.push((r + dr) * side + (c + dc));
                    }
                }
                nbrs.sort_unstable();
                nbrs.dedup();
                for v in nbrs {
                    col_idx.push(v);
                    values.push(-((u + v + 1) as f64 * 0.37));
                }
                row_ptr.push(col_idx.len());
            }
        }
        let full = CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        };
        // Mark an active subset with interior (level < FRINGE) and fringe (level == FRINGE) cells.
        let mut levels = vec![OUTSIDE; n];
        for r in 1..5 {
            for c in 1..5 {
                let u = r * side + c;
                levels[u] = if r == 1 || r == 4 || c == 1 || c == 4 {
                    FRINGE
                } else {
                    1
                };
            }
        }
        let cells: Vec<usize> = (0..n).filter(|&u| levels[u] != OUTSIDE).collect();
        let len = cells.len();
        let mut positions = vec![usize::MAX; n];
        for (p, &c) in cells.iter().enumerate() {
            positions[c] = p;
        }
        let keeps = |a: usize, b: usize| {
            let (la, lb) = (levels[a], levels[b]);
            la != OUTSIDE && lb != OUTSIDE && (la < FRINGE || lb < FRINGE)
        };

        let mut local_matrix = CsrMatrix {
            pattern: CsrPattern {
                n: len,
                row_ptr: vec![0],
                col_idx: Vec::new(),
            },
            values: Vec::new(),
        };
        let mut full_pressure_matrix = CsrMatrix {
            pattern: full.pattern.clone(),
            values: vec![0.0; full.values.len()],
        };
        let mut full_diag = vec![0.0; n];
        let mut local_diag = Vec::with_capacity(len);
        for (pos, &cell) in cells.iter().enumerate() {
            let d = 12.5 + cell as f64 * 1.13;
            full_diag[cell] = d;
            local_diag.push(d);
            local_matrix.pattern.col_idx.push(pos);
            local_matrix.values.push(d);
            for index in full.pattern.row_ptr[cell] + 1..full.pattern.row_ptr[cell + 1] {
                let col = full.pattern.col_idx[index];
                if positions[col] != usize::MAX {
                    local_matrix.pattern.col_idx.push(positions[col]);
                    let val = if keeps(cell, col) {
                        full.values[index]
                    } else {
                        0.0
                    };
                    local_matrix.values.push(val);
                    full_pressure_matrix.values[index] = val;
                }
            }
            local_matrix.pattern.row_ptr.push(local_matrix.values.len());
        }

        let stage: Vec<f64> = (0..n).map(|i| -5.0 + i as f64 * 0.73).collect();
        let mut expected_full = vec![0.0; n];
        pressure_product(&full_pressure_matrix, &full_diag, &stage, &mut expected_full);
        let mut actual_local = vec![0.0; len];
        local_pressure_product(
            &full,
            &local_matrix,
            &local_diag,
            &cells,
            &positions,
            &levels,
            &stage,
            &mut actual_local,
        );
        for (pos, &cell) in cells.iter().enumerate() {
            assert_eq!(
                actual_local[pos].to_bits(),
                expected_full[cell].to_bits(),
                "mismatch at cell {cell}"
            );
        }
    }
}
