//! Parallel forms of the diffusion-wave loops.
//!
//! One thread computes each face, cell or matrix row, and every value that collects several
//! contributions adds them in the order of the serial loop. The results are therefore the
//! serial results bit for bit at any thread count.

use super::{
    FaceTerm, RESIDUAL_AREA_FRACTION, StageFace, StorageCache, add_late_source, row_product,
    valid_conductance,
};
use crate::cell_beds::CellBeds;
use crate::geometry::FlowArea;
use crate::mesh::Mesh;
use crate::par::{run_length, run_parts};
use fast_unsteady_linalg::{CsrMatrix, CsrPattern};
use rayon::ThreadPool;
use std::sync::atomic::{AtomicU64, Ordering};

/// Fixed incidence lists of one mesh and matrix pattern.
pub(super) struct Adjacency {
    /// `faces[face_start[c]..face_start[c + 1]]` are the faces of physical cell `c` in
    /// ascending face order, each with whether `c` is the face's first cell.
    face_start: Vec<usize>,
    faces: Vec<(u32, bool)>,
    /// `upper[col_start[j]..col_start[j + 1]]` are the stored off-diagonal entries of column
    /// `j` as (row, value index), rows ascending.
    col_start: Vec<usize>,
    upper: Vec<(u32, usize)>,
}

impl Adjacency {
    pub(super) fn new(mesh: &Mesh, pattern: &CsrPattern) -> Self {
        let n = mesh.physical_cell_count;
        let (face_start, faces) = grouped(n, || {
            mesh.faces
                .iter()
                .enumerate()
                .flat_map(move |(index, face)| {
                    let [a, b] = face.cells;
                    [(a, (index as u32, true)), (b, (index as u32, false))]
                        .into_iter()
                        .filter(move |&(cell, _)| cell < n)
                })
        });
        let (col_start, upper) = grouped(n, || {
            (0..n).flat_map(move |row| {
                (pattern.row_ptr[row] + 1..pattern.row_ptr[row + 1])
                    .map(move |index| (pattern.col_idx[index], (row as u32, index)))
            })
        });
        Self {
            face_start,
            faces,
            col_start,
            upper,
        }
    }
}

/// Group `(key, value)` pairs by key, keeping their order within a key.
fn grouped<T: Copy + Default, I: Iterator<Item = (usize, T)>>(
    keys: usize,
    pairs: impl Fn() -> I,
) -> (Vec<usize>, Vec<T>) {
    let mut start = vec![0; keys + 1];
    for (key, _) in pairs() {
        start[key + 1] += 1;
    }
    for key in 0..keys {
        start[key + 1] += start[key];
    }
    let mut next = start.clone();
    let mut values = vec![T::default(); start[keys]];
    for (key, value) in pairs() {
        values[next[key]] = value;
        next[key] += 1;
    }
    (start, values)
}

/// Split a matrix's stored values at the row boundaries of runs of `run` rows.
pub(super) fn split_rows<'v>(
    mut values: &'v mut [f64],
    row_ptr: &'v [usize],
    run: usize,
) -> impl Iterator<Item = &'v mut [f64]> {
    let rows = row_ptr.len() - 1;
    (0..rows).step_by(run).map(move |first| {
        let end = (first + run).min(rows);
        let (head, tail) = std::mem::take(&mut values).split_at_mut(row_ptr[end] - row_ptr[first]);
        values = tail;
        head
    })
}

/// The stored volume of every cell at the step's start, plus the step's source volume
/// unless the sources join later.
#[allow(clippy::too_many_arguments)]
pub(super) fn initial_target(
    pool: &ThreadPool,
    area: &FlowArea,
    beds: &CellBeds,
    storage: &mut StorageCache,
    previous_stage: &[f64],
    source_rates: &[f64],
    late: bool,
    dt: f64,
    target: &mut Vec<f64>,
) {
    let n = previous_stage.len();
    target.resize(n, 0.0);
    let run = run_length(pool, n);
    let enabled = storage.enabled;
    let evaluations = AtomicU64::new(0);
    let parts = target
        .chunks_mut(run)
        .zip(storage.bits.chunks_mut(run))
        .zip(storage.values.chunks_mut(run))
        .zip(storage.brackets.chunks_mut(run))
        .enumerate();
    run_parts(
        pool,
        parts,
        |(part, (((target, bits), values), brackets))| {
            let first = part * run;
            let mut count = 0;
            for (offset, target) in target.iter_mut().enumerate() {
                let cell = first + offset;
                let stored = StorageCache::refresh_entry(
                    enabled,
                    area,
                    beds,
                    cell,
                    previous_stage[cell],
                    &mut bits[offset],
                    &mut values[offset],
                    &mut brackets[offset],
                    &mut count,
                )
                .0;
                *target = if late {
                    stored
                } else {
                    stored + dt * source_rates[cell]
                };
            }
            evaluations.fetch_add(count, Ordering::Relaxed);
        },
    );
    storage.evaluations += evaluations.into_inner();
}

/// The read-only inputs of the face assembly.
pub(super) struct Faces<'a> {
    pub mesh: &'a Mesh,
    pub terms: &'a [FaceTerm],
    pub face_slots: &'a [Option<usize>],
    pub previous_stage: &'a [f64],
    pub weights: Option<&'a [f64]>,
    pub dt: f64,
    pub implicit: f64,
    pub explicit: f64,
}

impl Faces<'_> {
    /// The face's matrix weight, the volume it moves over the explicit part of the step and,
    /// for a stage face, its record.
    #[allow(clippy::unnecessary_lazy_evaluations)]
    fn evaluate(
        &self,
        index: usize,
        weight: &mut f64,
        volume: &mut f64,
        stage_faces: &mut Vec<StageFace>,
    ) -> Result<(), String> {
        let [a, b] = self.mesh.faces[index].cells;
        // Closed and flux faces carry no matrix weight.
        *weight = 0.0;
        let coefficient = |conductance: f64| {
            self.weights
                .map_or_else(|| self.implicit * conductance, |w| w[index])
        };
        match self.terms[index] {
            FaceTerm::Closed => {}
            FaceTerm::Interior { conductance }
                if valid_conductance(conductance) && self.face_slots[index].is_some() =>
            {
                *weight = coefficient(conductance);
                *volume =
                    self.explicit * conductance * (self.previous_stage[a] - self.previous_stage[b]);
            }
            FaceTerm::Stage {
                conductance,
                elevation,
            } if valid_conductance(conductance) && elevation.is_finite() => {
                let (cell, _) = self
                    .mesh
                    .boundary_cell(index)
                    .ok_or_else(|| format!("face {index}: stage requires an external face"))?;
                *weight = coefficient(conductance);
                *volume = self.explicit * conductance * (self.previous_stage[cell] - elevation);
                stage_faces.push(StageFace {
                    index,
                    cell,
                    elevation,
                });
            }
            FaceTerm::Flux { discharge } if discharge.is_finite() => {
                *volume = match self.mesh.boundary_cell(index) {
                    Some((_, sign)) => self.dt * f64::from(sign) * discharge,
                    None => self.dt * discharge,
                };
            }
            _ => return Err(format!("face {index}: invalid DW face term")),
        }
        Ok(())
    }
}

/// Stage faces and the first error of one contiguous face partition.
#[derive(Default)]
pub(super) struct FacePart {
    stages: Vec<StageFace>,
    error: Option<String>,
}

/// The face loop and the conductance sums: per face first, then each cell gathers its
/// faces in face order. Every entry of `face_weights`, `conductance_sum` and `values` is
/// written here, each matrix row cleared to zeros before its faces subtract their weights,
/// so the buffers may hold anything on entry.
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble(
    pool: &ThreadPool,
    adjacency: &Adjacency,
    faces: Faces<'_>,
    row_ptr: &[usize],
    values: &mut [f64],
    target: &mut [f64],
    conductance_sum: &mut [f64],
    face_weights: &mut [f64],
    face_volume: &mut Vec<f64>,
    stage_faces: &mut Vec<StageFace>,
    found: &mut Vec<FacePart>,
) -> Result<(), String> {
    let mesh = faces.mesh;
    let count = mesh.faces.len();
    face_volume.resize(count, 0.0);
    let run = run_length(pool, count);
    found.resize_with(count.div_ceil(run), FacePart::default);
    let parts = face_weights
        .chunks_mut(run)
        .zip(face_volume.chunks_mut(run))
        .zip(found.iter_mut())
        .enumerate();
    run_parts(pool, parts, |(part, ((weights, volumes), found))| {
        found.stages.clear();
        found.error = None;
        let first = part * run;
        for (offset, (weight, volume)) in weights.iter_mut().zip(volumes).enumerate() {
            if let Err(error) = faces.evaluate(first + offset, weight, volume, &mut found.stages) {
                found.error = Some(error);
                break;
            }
        }
    });
    // Parts are in face order, so the first failed part holds the lowest failing face.
    for part in found {
        if let Some(error) = part.error.take() {
            return Err(error);
        }
        stage_faces.append(&mut part.stages);
    }

    let n = mesh.physical_cell_count;
    let run = run_length(pool, n);
    let parts = target
        .chunks_mut(run)
        .zip(conductance_sum.chunks_mut(run))
        .zip(split_rows(values, row_ptr, run))
        .enumerate();
    let (terms, face_weights, face_volume) = (faces.terms, &*face_weights, &*face_volume);
    let face_slots = faces.face_slots;
    run_parts(pool, parts, |(part, ((target, sums), values))| {
        let first = part * run;
        let base = row_ptr[first];
        for (offset, (target, sum)) in target.iter_mut().zip(sums).enumerate() {
            let cell = first + offset;
            values[row_ptr[cell] - base..row_ptr[cell + 1] - base].fill(0.0);
            let range = adjacency.face_start[cell]..adjacency.face_start[cell + 1];
            for &(index, is_first) in &adjacency.faces[range] {
                let index = index as usize;
                let volume = face_volume[index];
                match terms[index] {
                    FaceTerm::Closed => {}
                    FaceTerm::Interior { .. } => {
                        let other = mesh.faces[index].cells[usize::from(is_first)];
                        if cell < other
                            && let Some(slot) = face_slots[index]
                        {
                            values[slot - base] -= face_weights[index];
                        }
                        if is_first {
                            *target -= volume;
                        } else {
                            *target += volume;
                        }
                    }
                    FaceTerm::Stage { .. } => {
                        if mesh.boundary_cell(index).is_some_and(|(c, _)| c == cell) {
                            *target -= volume;
                        }
                    }
                    FaceTerm::Flux { .. } => match mesh.boundary_cell(index) {
                        Some((c, _)) => {
                            if c == cell {
                                *target -= volume;
                            }
                        }
                        None if is_first => *target -= volume,
                        None => *target += volume,
                    },
                }
            }
            *sum = mesh
                .cell_faces(cell)
                .iter()
                .filter(|entry| matches!(terms[entry.face], FaceTerm::Interior { .. }))
                .map(|entry| face_weights[entry.face])
                .sum();
        }
    });
    Ok(())
}

/// The right-hand side, the matrix diagonal and the residual areas of every row.
#[allow(clippy::too_many_arguments)]
pub(super) fn rows(
    pool: &ThreadPool,
    mesh: &Mesh,
    row_ptr: &[usize],
    storage: &[(f64, f64)],
    target_with_stage: &[f64],
    pressure_diag: &[f64],
    late_sources: Option<&[f64]>,
    dt: f64,
    values: &mut [f64],
    rhs: &mut [f64],
    residual_area: &mut [f64],
) {
    let run = run_length(pool, rhs.len());
    let parts = rhs
        .chunks_mut(run)
        .zip(residual_area.chunks_mut(run))
        .zip(split_rows(values, row_ptr, run))
        .enumerate();
    run_parts(pool, parts, |(part, ((rhs, residual_area), values))| {
        let first = part * run;
        let base = row_ptr[first];
        for (offset, (rhs, residual_area)) in rhs.iter_mut().zip(residual_area).enumerate() {
            let i = first + offset;
            let (volume, area) = storage[i];
            let surface = f64::from(mesh.cells[i].surface_area);
            let diagonal = &mut values[row_ptr[i] - base];
            *rhs = add_late_source(target_with_stage[i], late_sources, i, dt) - volume;
            *diagonal = area + pressure_diag[i];
            *residual_area = area.max(RESIDUAL_AREA_FRACTION * surface);
            // A zero-area, isolated dry cell has a zero residual. Keep its row positive.
            if *diagonal == 0.0 {
                *diagonal = surface;
            }
        }
    });
}

/// [`super::pressure_product`]: each row's stored products, then the reflected entries of
/// its column in ascending row order.
pub(super) fn pressure_product(
    pool: &ThreadPool,
    adjacency: &Adjacency,
    matrix: &CsrMatrix,
    diagonal: &[f64],
    stage: &[f64],
    out: &mut [f64],
) {
    let run = run_length(pool, out.len());
    let parts = out.chunks_mut(run).enumerate();
    run_parts(pool, parts, |(part, out)| {
        for (offset, out) in out.iter_mut().enumerate() {
            let row = part * run + offset;
            let mut sum = row_product(&matrix.pattern, &matrix.values, diagonal, stage, row);
            let range = adjacency.col_start[row]..adjacency.col_start[row + 1];
            for &(other, index) in &adjacency.upper[range] {
                sum += matrix.values[index] * stage[other as usize];
            }
            *out = sum;
        }
    });
}

/// Add the correction to every stage and refresh the changed cells' storage.
pub(super) fn update_stage(
    pool: &ThreadPool,
    area: &FlowArea,
    beds: &CellBeds,
    storage: &mut StorageCache,
    stage: &mut [f64],
    delta: &[f64],
) -> Result<(), String> {
    if let Some(i) = delta.iter().position(|dz| !dz.is_finite()) {
        return Err(format!("cell {i}: non-finite DW stage correction"));
    }
    let run = run_length(pool, stage.len());
    let enabled = storage.enabled;
    let evaluations = AtomicU64::new(0);
    let parts = stage
        .chunks_mut(run)
        .zip(storage.bits.chunks_mut(run))
        .zip(storage.values.chunks_mut(run))
        .zip(storage.brackets.chunks_mut(run))
        .enumerate();
    run_parts(
        pool,
        parts,
        |(part, (((stage, bits), values), brackets))| {
            let first = part * run;
            let mut count = 0;
            for (offset, z) in stage.iter_mut().enumerate() {
                *z += delta[first + offset];
                StorageCache::refresh_entry(
                    enabled,
                    area,
                    beds,
                    first + offset,
                    *z,
                    &mut bits[offset],
                    &mut values[offset],
                    &mut brackets[offset],
                    &mut count,
                );
            }
            evaluations.fetch_add(count, Ordering::Relaxed);
        },
    );
    storage.evaluations += evaluations.into_inner();
    Ok(())
}

/// Every face's discharge at the accepted stage.
pub(super) fn discharges(
    pool: &ThreadPool,
    faces: usize,
    discharge_at: impl Fn(usize) -> f64 + Sync,
) -> Vec<f64> {
    let mut out = vec![0.0; faces];
    let run = run_length(pool, out.len());
    let parts = out.chunks_mut(run).enumerate();
    run_parts(pool, parts, |(part, out)| {
        for (offset, out) in out.iter_mut().enumerate() {
            let face = part * run + offset;
            *out = discharge_at(face);
        }
    });
    out
}
