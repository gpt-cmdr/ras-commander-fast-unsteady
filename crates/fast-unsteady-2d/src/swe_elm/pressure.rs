//! Pressure corrections on an ordered subset of physical 2D cells.

use super::FaceContinuityFlux;
use crate::forcing::swe_interior_face_stage;
use crate::geometry::FlowArea;
use crate::htab::FaceHydraulics;
use crate::mesh::Mesh;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, SolverError};
use rayon::ThreadPool;
use std::sync::atomic::{AtomicBool, Ordering};

/// Interior normal momentum coefficients frozen for one pressure solve.
/// Geometry, wet/dry selection and the fractional-step momentum term are
/// computed before constructing these coefficients.
#[derive(Clone, Copy, Debug)]
pub struct FrozenFaceMomentum {
    /// B term in ft/s, before the friction multiplier.
    pub b: f64,
    /// Inverse projected separation of the two cell centroids in 1/ft.
    pub inverse_distance: f64,
    /// Native multiplier applied after the pressure term is added to B.
    pub gamma: f64,
}

impl FrozenFaceMomentum {
    /// Recover normal velocity from the two corrected stages in mesh order.
    /// `implicit_gravity_step` is theta times gravity times timestep.
    pub fn velocity(self, stage: [f64; 2], implicit_gravity_step: f64) -> f64 {
        // The native pressure term preserves the characteristic's negative zero
        // when both stages are at the same dry elevation.
        let gradient = (stage[1] - stage[0]) * self.inverse_distance;
        (gradient * -implicit_gravity_step + self.b) * self.gamma
    }

    /// Discharge from cell 0 to cell 1 through the section used for this solve.
    pub fn discharge(self, stage: [f64; 2], implicit_gravity_step: f64, area: f64) -> f64 {
        self.velocity(stage, implicit_gravity_step) * area
    }

    /// Assemble the positive pressure weight from frozen face area.
    /// `pressure_scale` includes the two theta weights, gravity and dt squared.
    pub fn pressure_weight(self, area: f64, pressure_scale: f64) -> f64 {
        ((pressure_scale * area) * self.gamma) * self.inverse_distance
    }

    /// Known implicit transport before adding the pressure contribution.
    /// Add any explicit old-velocity transport in the continuity assembly.
    pub fn known_volume(self, area: f64, implicit_step: f64) -> f64 {
        ((area * implicit_step) * self.gamma) * self.b
    }
}

/// Inverse normal distance for each SWE-ELM face. Split the centroid
/// segment at the intersecting face before projecting the two pieces.
pub fn projected_inverse_distances(mesh: &Mesh) -> Result<Vec<f64>, String> {
    let centers = mesh.hydraulic_cell_centers()?;
    mesh.faces
        .iter()
        .enumerate()
        .map(|(i, face)| {
            mesh.projected_distance(i, &centers, mesh.swe_normal(face))
                .map(|distance| 1.0 / distance)
        })
        .collect()
}

/// Evaluate the standard SWE-ELM wet face using the shared subgrid tables.
/// `iterate_weight` is the face-lookup weight on the current outer iterate.
/// This weight is one half on the native Chippewa plan.
pub fn interior_face_hydraulics(
    area: &FlowArea,
    face: usize,
    previous: [f64; 2],
    iterate: [f64; 2],
    iterate_weight: f64,
) -> (f64, FaceHydraulics, f64) {
    let geometry = &area.mesh.faces[face];
    let old_weight = 1.0 - iterate_weight;
    let stage = [0, 1].map(|i| old_weight * previous[i] + iterate_weight * iterate[i]);
    let invert = geometry
        .cells
        .map(|cell| f64::from(area.mesh.cells[cell].minimum_elevation));
    let stage = swe_interior_face_stage(stage, invert, f64::from(geometry.minimum_elevation));
    let (section, radius) = crate::forcing::table_section(area, face, stage);
    (stage, section, radius)
}

/// [`interior_face_hydraulics`] through a face table that replaces the area's own: `invert` and
/// `curve` rows (elevation, area, wetted perimeter, Manning's n), as a same-mesh breach cuts them.
/// The face memo is not read, since it holds the area's own table.
pub(crate) fn weighted_face_hydraulics(
    area: &FlowArea,
    face: usize,
    (invert, curve): (f64, &[[f32; 4]]),
    [previous, iterate]: [[f64; 2]; 2],
    iterate_weight: f64,
) -> (f64, FaceHydraulics, f64) {
    let geometry = &area.mesh.faces[face];
    let old_weight = 1.0 - iterate_weight;
    let stage = [0, 1].map(|i| old_weight * previous[i] + iterate_weight * iterate[i]);
    let beds = geometry
        .cells
        .map(|cell| f64::from(area.mesh.cells[cell].minimum_elevation));
    let stage = swe_interior_face_stage(stage, beds, invert);
    let (section, radius) = crate::htab::face_section(
        curve,
        f64::from(geometry.length),
        stage,
        crate::forcing::MANNING_ENGLISH_SCALE,
    );
    (stage, section, radius)
}

/// Manning friction multiplier from evaluated wetted face properties and the
/// magnitude of the face velocity reconstructed for friction. The caller
/// selects the wet face and supplies roughness in native working units and
/// the hydraulic radius raised to the four-thirds power. The caller can use
/// the native math library for that power when matching the solver bitwise.
pub fn manning_gamma(radius_power: f64, roughness: f64, speed: f64, gravity_step: f64) -> f64 {
    let drag = ((roughness * roughness) * gravity_step) * speed;
    radius_power / (drag + radius_power)
}

/// Apply one pressure correction to the mapped stages in solve order. Apply
/// each iteration to the working stage separately to preserve native rounding.
pub fn apply_correction(
    stage: &mut [f64],
    active_cells: &[usize],
    correction: &[f64],
) -> Result<(), SolverError> {
    if active_cells.len() != correction.len() {
        return Err(SolverError::DimensionMismatch(
            "2D pressure correction and active cells disagree".into(),
        ));
    }
    if active_cells.iter().any(|&cell| cell >= stage.len()) {
        return Err(SolverError::DimensionMismatch(
            "2D active cell is outside the stage array".into(),
        ));
    }
    for (&cell, &increment) in active_cells.iter().zip(correction) {
        stage[cell] += increment;
    }
    Ok(())
}

/// One cell's continuity equation before interior face terms are added.
#[derive(Clone, Copy, Debug)]
pub struct ContinuityRow {
    pub stage: f64,
    /// Derivative of cell volume with respect to stage, in ftÃ‚Â².
    pub storage_derivative: f64,
    /// Target volume minus current storage, in ftÃ‚Â³. Include external sources
    /// and known boundary transport in this value.
    pub volume_residual: f64,
}

/// Per-face subset and the outward discharges fixed at entry to the partial solve.
#[derive(Clone, Copy)]
pub struct PartialTransport<'a> {
    pub active_faces: &'a [bool],
    pub frozen_discharge: &'a [f64],
    pub seconds: f64,
}

/// Precomputed per-cell list of interior faces in native `mesh.cell_faces` order, avoiding
/// per-face `mesh.boundary_cell()` lookups during continuity target and pressure preparation.
pub(super) struct InteriorCellFaces {
    ptr: Vec<u32>,
    /// Packed `(face << 1) | u32::from(orientation < 0)`.
    faces: Vec<u32>,
}

impl InteriorCellFaces {
    pub(super) fn build(mesh: &Mesh) -> Result<Self, String> {
        if mesh.faces.len() >= (u32::MAX as usize) >> 1 {
            return Err("mesh exceeds 32-bit interior cell face index capacity".into());
        }
        let n = mesh.physical_cell_count;
        let mut ptr = Vec::with_capacity(n + 1);
        let mut faces = Vec::with_capacity(mesh.cell_faces.len());
        ptr.push(0);
        for cell in 0..n {
            for entry in mesh.cell_faces(cell) {
                if mesh.boundary_cell(entry.face).is_none() {
                    let packed = ((entry.face as u32) << 1) | u32::from(entry.orientation < 0);
                    faces.push(packed);
                }
            }
            ptr.push(u32::try_from(faces.len()).map_err(|_| "interior face list overflow")?);
        }
        Ok(Self { ptr, faces })
    }

    #[inline]
    pub(super) fn cell_faces(&self, cell: usize) -> &[u32] {
        let start = self.ptr[cell] as usize;
        let end = self.ptr[cell + 1] as usize;
        &self.faces[start..end]
    }
}

/// Accumulate interior transport in the cell's face-ring order. Apply the
/// prescribed external faces separately in their boundary-line order.
pub fn interior_continuity_target(
    mesh: &Mesh,
    cell: usize,
    previous_volume: f64,
    known_volume: &[f64],
    partial: Option<PartialTransport<'_>>,
) -> f64 {
    let mut target = previous_volume;
    for entry in mesh.cell_faces(cell) {
        if mesh.boundary_cell(entry.face).is_some() {
            continue;
        }
        let sign = f64::from(entry.orientation);
        if let Some(partial) = partial
            && !partial.active_faces[entry.face]
        {
            target -= (sign * partial.frozen_discharge[entry.face]) * partial.seconds;
        } else {
            target -= sign * known_volume[entry.face];
        }
    }
    target
}

/// [`interior_continuity_target`] using precomputed [`InteriorCellFaces`] (zero `mesh.faces`
/// lookups, identical arithmetic and order bit for bit).
#[inline]
pub(super) fn interior_continuity_target_fast(
    interior: &InteriorCellFaces,
    cell: usize,
    previous_volume: f64,
    known_volume: &[f64],
    partial: Option<PartialTransport<'_>>,
) -> f64 {
    let mut target = previous_volume;
    for &packed in interior.cell_faces(cell) {
        let face = (packed >> 1) as usize;
        let sign = if (packed & 1) != 0 { -1.0_f64 } else { 1.0_f64 };
        if let Some(partial) = partial
            && !partial.active_faces[face]
        {
            target -= (sign * partial.frozen_discharge[face]) * partial.seconds;
        } else {
            target -= sign * known_volume[face];
        }
    }
    target
}

/// Cell data for the native Newton correction.
#[derive(Clone, Copy, Debug)]
pub struct FixedContinuityRow {
    pub stage: f64,
    pub storage: f64,
    pub storage_derivative: f64,
    /// Continuity target before subtracting current storage and pressure.
    /// Include known boundary and face transport from the outer iteration.
    pub target: f64,
}

impl FixedContinuityRow {
    /// A placeholder row of zeros.
    pub(crate) const ZERO: Self = Self {
        stage: 0.0,
        storage: 0.0,
        storage_derivative: 0.0,
        target: 0.0,
    };
}

struct InteriorLink {
    face: u32,
    cells: [u32; 2],
    entry: u32,
}

/// Upper-triangle pressure-correction system. The caller selects the active
/// cells and supplies any external boundary contributions.
pub struct ActivePressure {
    matrix: CsrMatrix,
    hydraulic: Vec<f64>,
    rhs: Vec<f64>,
    links: Vec<InteriorLink>,
    /// Start of each row's links in `links` (+ end).
    link_ptr: Vec<u32>,
    /// Lower-triangle gather CSR (transpose of the strict upper triangle): for each row `j`,
    /// the `(source_row i < j, upper_entry)` pairs in strictly ascending `i` order.
    lower_ptr: Vec<u32>,
    lower_row: Vec<u32>,
    lower_entry: Vec<u32>,
    /// Flat CSR padded upper-row slot indices for partial grids (`u32::MAX` for outside slots);
    /// empty for the full grid.
    product_ptr: Vec<u32>,
    product_slots: Vec<u32>,
    reverse_upper_product: bool,
    cells: Vec<usize>,
    face_count: usize,
}

impl ActivePressure {
    /// Build a structural pattern for strictly ascending physical cell IDs.
    /// An interior face contributes a slot even when its current weight is zero.
    pub fn new(mesh: &Mesh, active: &[usize]) -> Result<Self, SolverError> {
        let mut row_for_cell = vec![u32::MAX; mesh.cells.len()];
        Self::new_with_scratch(mesh, active, &mut row_for_cell)
    }

    /// [`Self::new`] reusing a caller-owned `row_for_cell` buffer (all entries `u32::MAX` on
    /// entry and restored to `u32::MAX` before return).
    pub(super) fn new_with_scratch(
        mesh: &Mesh,
        active: &[usize],
        row_for_cell: &mut Vec<u32>,
    ) -> Result<Self, SolverError> {
        if active.is_empty()
            || !mesh.is_physical_cell(*active.last().unwrap())
            || active.windows(2).any(|ids| ids[0] >= ids[1])
        {
            return Err(SolverError::Pattern(
                "expected ascending physical cell IDs for 2D pressure".into(),
            ));
        }
        if active.len() >= u32::MAX as usize || mesh.faces.len() >= u32::MAX as usize {
            return Err(SolverError::Pattern(
                "2D pressure system exceeds 32-bit index capacity".into(),
            ));
        }

        let n = active.len();
        if row_for_cell.len() != mesh.cells.len() {
            row_for_cell.clear();
            row_for_cell.resize(mesh.cells.len(), u32::MAX);
        }
        for (row, &cell) in active.iter().enumerate() {
            row_for_cell[cell] = row as u32;
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(n * 3);
        let mut links = Vec::with_capacity(n * 2);
        let mut link_ptr = Vec::with_capacity(n + 1);
        let mut neighbors = Vec::new();
        for (row, &cell) in active.iter().enumerate() {
            row_ptr.push(col_idx.len());
            link_ptr.push(links.len() as u32);
            col_idx.push(row);
            neighbors.clear();
            for oriented in mesh.cell_faces(cell) {
                let [a, b] = mesh.faces[oriented.face].cells;
                let left = row_for_cell[a];
                let right = row_for_cell[b];
                if left == u32::MAX || right == u32::MAX {
                    continue;
                }
                let (left, right) = (left as usize, right as usize);
                let other = if row == left { right } else { left };
                if other > row {
                    neighbors.push((other, oriented.face, [left as u32, right as u32]));
                }
            }
            neighbors.sort_unstable();
            for &(other, face, cells) in &neighbors {
                if col_idx.last() != Some(&other) {
                    col_idx.push(other);
                }
                links.push(InteriorLink {
                    face: face as u32,
                    cells,
                    entry: (col_idx.len() - 1) as u32,
                });
            }
        }
        row_ptr.push(col_idx.len());
        link_ptr.push(links.len() as u32);
        let values = vec![0.0; col_idx.len()];
        let pattern = CsrPattern {
            n,
            row_ptr,
            col_idx,
        };
        let (product_ptr, product_slots) = if n < mesh.physical_cell_count {
            partial_product_rows(mesh, active, row_for_cell, &pattern)
        } else {
            (Vec::new(), Vec::new())
        };
        for &cell in active {
            row_for_cell[cell] = u32::MAX;
        }
        let (lower_ptr, lower_row, lower_entry) = build_lower_gather(&pattern);
        Ok(Self {
            matrix: CsrMatrix {
                pattern,
                values: values.clone(),
            },
            hydraulic: values,
            rhs: vec![0.0; n],
            links,
            link_ptr,
            lower_ptr,
            lower_row,
            lower_entry,
            product_ptr,
            product_slots,
            reverse_upper_product: mesh.legacy_swe,
            cells: active.to_vec(),
            face_count: mesh.faces.len(),
        })
    }

    pub fn pattern(&self) -> &CsrPattern {
        &self.matrix.pattern
    }

    /// Assemble the native one-core fixed-grid Newton system in cell-face order.
    /// Supply the mesh used to build the pattern and pressure weights for every
    /// face. Prescribed-stage faces add a diagonal in boundary line order.
    pub fn assemble_fixed(
        &mut self,
        mesh: &Mesh,
        rows: &[FixedContinuityRow],
        weights: &[f64],
        stage_faces: &[usize],
    ) -> Result<(&CsrMatrix, &[f64]), SolverError> {
        if self.matrix.pattern.n != mesh.physical_cell_count {
            return Err(SolverError::DimensionMismatch(
                "fixed SWE pressure matrix needs all physical cells".into(),
            ));
        }
        self.prepare_native(mesh, weights, stage_faces, None)?;
        self.assemble_prepared(rows)
    }

    /// Assemble the native one-core partial Newton system. The pattern retains
    /// slots for every adjacent active row. Freeze transport through excluded
    /// faces in each row's continuity target before calling this method.
    pub fn assemble_partial(
        &mut self,
        mesh: &Mesh,
        rows: &[FixedContinuityRow],
        weights: &[f64],
        stage_faces: &[usize],
        active_faces: &[bool],
    ) -> Result<(&CsrMatrix, &[f64]), SolverError> {
        self.prepare_native(mesh, weights, stage_faces, Some(active_faces))?;
        self.assemble_prepared(rows)
    }

    /// Freeze the hydraulic coefficient matrix for one outer sweep.
    pub(super) fn prepare_native(
        &mut self,
        mesh: &Mesh,
        weights: &[f64],
        stage_faces: &[usize],
        active_faces: Option<&[bool]>,
    ) -> Result<(), SolverError> {
        if weights.len() != self.face_count
            || mesh.faces.len() != self.face_count
            || active_faces.is_some_and(|mask| mask.len() != self.face_count)
        {
            return Err(SolverError::DimensionMismatch(
                "SWE pressure rows or faces disagree with the active mesh".into(),
            ));
        }
        let selected = |face: usize| active_faces.is_none_or(|mask| mask[face]);
        if weights
            .iter()
            .enumerate()
            .any(|(face, &v)| selected(face) && (!v.is_finite() || v < 0.0))
        {
            return Err(SolverError::Backend("invalid SWE pressure weight".into()));
        }

        let values = &mut self.hydraulic;
        let ptr = &self.matrix.pattern.row_ptr;
        values.fill(0.0);
        for (&cell, &diagonal) in self.cells.iter().zip(ptr) {
            for entry in mesh.cell_faces(cell) {
                if selected(entry.face) && mesh.boundary_cell(entry.face).is_none() {
                    values[diagonal] += weights[entry.face];
                }
            }
        }
        for &face in stage_faces {
            let Some((cell, _)) = mesh.faces.get(face).and_then(|_| mesh.boundary_cell(face))
            else {
                return Err(SolverError::Pattern(format!(
                    "invalid prescribed-stage face {face}"
                )));
            };
            if selected(face)
                && let Ok(row) = self.cells.binary_search(&cell)
            {
                values[ptr[row]] += weights[face];
            }
        }
        for link in &self.links {
            let face = link.face as usize;
            if selected(face) {
                values[link.entry as usize] -= weights[face];
            }
        }
        Ok(())
    }

    /// Parallel row-wise [`Self::prepare_native`] using precomputed [`InteriorCellFaces`].
    /// Each row accumulates its diagonal in exact cell-face order and writes its own upper
    /// off-diagonals; bitwise identical to [`Self::prepare_native`] at any thread count.
    pub(super) fn prepare_native_par(
        &mut self,
        workers: Option<&ThreadPool>,
        interior: &InteriorCellFaces,
        mesh: &Mesh,
        weights: &[f64],
        stage_faces: &[usize],
        active_faces: Option<&[bool]>,
    ) -> Result<(), SolverError> {
        if weights.len() != self.face_count
            || mesh.faces.len() != self.face_count
            || active_faces.is_some_and(|mask| mask.len() != self.face_count)
        {
            return Err(SolverError::DimensionMismatch(
                "SWE pressure rows or faces disagree with the active mesh".into(),
            ));
        }
        let n = self.cells.len();
        let ptr = &self.matrix.pattern.row_ptr;
        let cells = &self.cells;
        let links = &self.links;
        let link_ptr = &self.link_ptr;
        let bad = AtomicBool::new(false);
        {
            let out = crate::par::DisjointSlice::new(&mut self.hydraulic);
            crate::par::for_chunks(workers, crate::par::Cost::Light, n, |range| {
                let val_start = ptr[range.start];
                let val_end = ptr[range.end];
                // SAFETY: `for_chunks` yields disjoint row ranges, whose CSR entry ranges are disjoint.
                let vals = unsafe { out.range_mut(val_start..val_end) };
                if let Some(mask) = active_faces {
                    for row in range {
                        let cell = cells[row];
                        let rstart = ptr[row];
                        let rend = ptr[row + 1];
                        let row_vals = &mut vals[rstart - val_start..rend - val_start];
                        let mut diag = 0.0;
                        for &packed in interior.cell_faces(cell) {
                            let face = (packed >> 1) as usize;
                            if mask[face] {
                                let w = weights[face];
                                if !w.is_finite() || w < 0.0 {
                                    bad.store(true, Ordering::Relaxed);
                                }
                                diag += w;
                            }
                        }
                        row_vals[0] = diag;
                        row_vals[1..].fill(0.0);
                        let ls = link_ptr[row] as usize;
                        let le = link_ptr[row + 1] as usize;
                        for link in &links[ls..le] {
                            let face = link.face as usize;
                            if mask[face] {
                                row_vals[link.entry as usize - rstart] -= weights[face];
                            }
                        }
                    }
                } else {
                    for row in range {
                        let cell = cells[row];
                        let rstart = ptr[row];
                        let rend = ptr[row + 1];
                        let row_vals = &mut vals[rstart - val_start..rend - val_start];
                        let mut diag = 0.0;
                        for &packed in interior.cell_faces(cell) {
                            let face = (packed >> 1) as usize;
                            let w = weights[face];
                            if !w.is_finite() || w < 0.0 {
                                bad.store(true, Ordering::Relaxed);
                            }
                            diag += w;
                        }
                        row_vals[0] = diag;
                        row_vals[1..].fill(0.0);
                        let ls = link_ptr[row] as usize;
                        let le = link_ptr[row + 1] as usize;
                        for link in &links[ls..le] {
                            row_vals[link.entry as usize - rstart] -= weights[link.face as usize];
                        }
                    }
                }
            });
        }
        if bad.load(Ordering::Relaxed) {
            return Err(SolverError::Backend("invalid SWE pressure weight".into()));
        }
        let values = &mut self.hydraulic;
        for &face in stage_faces {
            let Some((cell, _)) = mesh.faces.get(face).and_then(|_| mesh.boundary_cell(face))
            else {
                return Err(SolverError::Pattern(format!(
                    "invalid prescribed-stage face {face}"
                )));
            };
            if active_faces.is_none_or(|mask| mask[face]) {
                let w = weights[face];
                if !w.is_finite() || w < 0.0 {
                    return Err(SolverError::Backend("invalid SWE pressure weight".into()));
                }
                if let Ok(row) = self.cells.binary_search(&cell) {
                    values[ptr[row]] += w;
                }
            }
        }
        Ok(())
    }

    /// Update the volume terms and residual at the current inner iterate.
    pub(super) fn assemble_prepared(
        &mut self,
        rows: &[FixedContinuityRow],
    ) -> Result<(&CsrMatrix, &[f64]), SolverError> {
        self.assemble_prepared_par(None, rows)
    }

    /// Parallel fused [`Self::assemble_prepared`]: computes each row's upper product and
    /// ascending-row lower gather, copies hydraulic entries into `matrix.values`, adds
    /// `storage_derivative` to the diagonal, and writes `rhs` in a single pass over rows.
    /// Bitwise identical to the serial upper-plus-reflect assembly at any thread count.
    pub(super) fn assemble_prepared_par(
        &mut self,
        workers: Option<&ThreadPool>,
        rows: &[FixedContinuityRow],
    ) -> Result<(&CsrMatrix, &[f64]), SolverError> {
        if rows.len() != self.cells.len() {
            return Err(SolverError::DimensionMismatch(
                "SWE pressure rows disagree with the active mesh".into(),
            ));
        }
        let n = self.cells.len();
        let ptr = &self.matrix.pattern.row_ptr;
        let col = &self.matrix.pattern.col_idx;
        let hydraulic = &self.hydraulic;
        let lower_ptr = &self.lower_ptr;
        let lower_row = &self.lower_row;
        let lower_entry = &self.lower_entry;
        let product_ptr = &self.product_ptr;
        let product_slots = &self.product_slots;
        let reverse_upper = self.reverse_upper_product;
        let has_padded = !product_ptr.is_empty();
        let bad = AtomicBool::new(false);
        {
            let mat_out = crate::par::DisjointSlice::new(&mut self.matrix.values);
            let rhs_out = crate::par::DisjointSlice::new(&mut self.rhs);
            crate::par::for_chunks(workers, crate::par::Cost::Light, n, |range| {
                let val_start = ptr[range.start];
                let val_end = ptr[range.end];
                // SAFETY: `for_chunks` yields disjoint row ranges and disjoint CSR entry ranges.
                let mat_vals = unsafe { mat_out.range_mut(val_start..val_end) };
                let rhs_slice = unsafe { rhs_out.range_mut(range.clone()) };
                let term = |entry: usize| hydraulic[entry] * rows[col[entry]].stage;
                for (offset, row) in range.clone().enumerate() {
                    let rstart = ptr[row];
                    let rend = ptr[row + 1];
                    let mut acc = if reverse_upper {
                        let mut lanes = [0.0; 8];
                        let (blocks, tail) = col[rstart..rend].as_chunks::<8>();
                        for (block, _) in blocks.iter().enumerate() {
                            for (lane, sum) in lanes.iter_mut().enumerate() {
                                *sum += term(rstart + block * 8 + lane);
                            }
                        }
                        (rend - tail.len()..rend).rev().fold(
                            lanes.into_iter().fold(0.0, |sum, lane| sum + lane),
                            |sum, entry| sum + term(entry),
                        )
                    } else if has_padded {
                        let ps = product_ptr[row] as usize;
                        let pe = product_ptr[row + 1] as usize;
                        super::ordered_row_product(ps, pe, |k| {
                            let slot = product_slots[k];
                            if slot == u32::MAX {
                                0.0
                            } else {
                                term(slot as usize)
                            }
                        })
                    } else {
                        super::ordered_row_product(rstart, rend, term)
                    };
                    let ls = lower_ptr[row] as usize;
                    let le = lower_ptr[row + 1] as usize;
                    for (&src_row, &entry) in lower_row[ls..le].iter().zip(&lower_entry[ls..le]) {
                        acc += hydraulic[entry as usize] * rows[src_row as usize].stage;
                    }
                    let dst = &mut mat_vals[rstart - val_start..rend - val_start];
                    dst.copy_from_slice(&hydraulic[rstart..rend]);
                    let crow = &rows[row];
                    dst[0] += crow.storage_derivative;
                    let residual = (crow.target - crow.storage) - acc;
                    rhs_slice[offset] = residual;
                    if !dst[0].is_finite()
                        || dst[0] <= 0.0
                        || crow.storage_derivative < 0.0
                        || !residual.is_finite()
                    {
                        bad.store(true, Ordering::Relaxed);
                    }
                }
            });
        }
        if bad.load(Ordering::Relaxed) {
            return Err(SolverError::Backend(
                "invalid native SWE continuity row".into(),
            ));
        }
        Ok((&self.matrix, &self.rhs))
    }

    /// Form the correction system in active cell order from frozen hydraulic
    /// properties. The face array is in native mesh order. Only faces between
    /// active physical cells contribute here.
    pub fn assemble(
        &mut self,
        rows: &[ContinuityRow],
        fluxes: &[FaceContinuityFlux],
    ) -> Result<(&CsrMatrix, &[f64]), SolverError> {
        if rows.len() != self.matrix.pattern.n || fluxes.len() != self.face_count {
            return Err(SolverError::DimensionMismatch(
                "2D pressure rows or faces disagree with the active mesh".into(),
            ));
        }

        let diagonal = &self.matrix.pattern.row_ptr;
        let values = &mut self.matrix.values;
        values.fill(0.0);
        for (i, row) in rows.iter().enumerate() {
            if !row.stage.is_finite()
                || !row.storage_derivative.is_finite()
                || row.storage_derivative < 0.0
                || !row.volume_residual.is_finite()
            {
                return Err(SolverError::Backend(format!(
                    "invalid 2D continuity row {i}"
                )));
            }
            values[diagonal[i]] = row.storage_derivative;
            self.rhs[i] = row.volume_residual;
        }

        for link in &self.links {
            let [a, b] = [link.cells[0] as usize, link.cells[1] as usize];
            let flux = fluxes[link.face as usize];
            let weight = flux.pressure_weight;
            if !weight.is_finite() || weight < 0.0 || !flux.known_volume.is_finite() {
                return Err(SolverError::Backend(format!(
                    "invalid 2D continuity flux for face {}",
                    link.face
                )));
            }
            values[diagonal[a]] += weight;
            values[diagonal[b]] += weight;
            values[link.entry as usize] -= weight;
            let volume = flux.known_volume + weight * (rows[a].stage - rows[b].stage);
            self.rhs[a] -= volume;
            self.rhs[b] += volume;
        }

        for (i, (&entry, &residual)) in diagonal.iter().zip(&self.rhs).enumerate() {
            if !values[entry].is_finite() || values[entry] <= 0.0 || !residual.is_finite() {
                return Err(SolverError::Backend(format!(
                    "invalid assembled 2D pressure row {i}"
                )));
            }
        }
        Ok((&self.matrix, &self.rhs))
    }
}

/// Build the strict lower-triangle transpose CSR of an upper-triangular pattern (diagonal first
/// per row). For each row `j`, entries arrive in strictly ascending source-row `i` order.
#[allow(clippy::needless_range_loop)]
fn build_lower_gather(pattern: &CsrPattern) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let n = pattern.n;
    let mut ptr = vec![0u32; n + 1];
    for i in 0..n {
        for &j in &pattern.col_idx[pattern.row_ptr[i] + 1..pattern.row_ptr[i + 1]] {
            ptr[j + 1] += 1;
        }
    }
    for i in 0..n {
        ptr[i + 1] += ptr[i];
    }
    let total = ptr[n] as usize;
    let mut lower_row = vec![0u32; total];
    let mut lower_entry = vec![0u32; total];
    for i in 0..n {
        for entry in pattern.row_ptr[i] + 1..pattern.row_ptr[i + 1] {
            let j = pattern.col_idx[entry];
            let slot = ptr[j] as usize;
            lower_row[slot] = i as u32;
            lower_entry[slot] = entry as u32;
            ptr[j] += 1;
        }
    }
    ptr.copy_within(0..n, 1);
    ptr[0] = 0;
    (ptr, lower_row, lower_entry)
}

// Partial solves compact the matrix only after the volume product. Retain
// zero slots (`u32::MAX`) for outside neighbors in their full-grid column positions.
fn partial_product_rows(
    mesh: &Mesh,
    active: &[usize],
    row_for_cell: &[u32],
    pattern: &CsrPattern,
) -> (Vec<u32>, Vec<u32>) {
    let mut ptr = Vec::with_capacity(active.len() + 1);
    let mut slots = Vec::with_capacity(pattern.col_idx.len());
    let mut columns = Vec::new();
    ptr.push(0);
    for (row, &cell) in active.iter().enumerate() {
        columns.clear();
        columns.push(cell);
        for oriented in mesh.cell_faces(cell) {
            let [left, right] = mesh.faces[oriented.face].cells;
            let other = if left == cell { right } else { left };
            if other > cell && mesh.is_physical_cell(other) {
                columns.push(other);
            }
        }
        columns.sort_unstable();
        columns.dedup();
        let start = pattern.row_ptr[row];
        let compact = &pattern.col_idx[start..pattern.row_ptr[row + 1]];
        for &col_cell in &columns {
            let col_row = row_for_cell[col_cell];
            let slot = if col_row == u32::MAX {
                u32::MAX
            } else {
                compact
                    .binary_search(&(col_row as usize))
                    .map_or(u32::MAX, |s| (start + s) as u32)
            };
            slots.push(slot);
        }
        ptr.push(slots.len() as u32);
    }
    (ptr, slots)
}

#[cfg(test)]
mod tests {
    use super::{interior_face_hydraulics, weighted_face_hydraulics};
    use crate::geometry::FlowArea;
    use crate::htab::{FaceMemo, HydraulicTables, Tables};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};
    use std::sync::Arc;

    /// Two cells either side of one face whose table rises from 100 ft.
    fn two_cells(curve: &[[f32; 4]]) -> FlowArea {
        let cell = |x: f64, bed: f32| Cell {
            center: [x, 5.0],
            minimum_elevation: bed,
            surface_area: 100.0,
            faces: 0..1,
        };
        FlowArea::new(
            "Two cells".into(),
            Mesh::with_edge_vectors(
                vec![cell(5.0, 99.0), cell(15.0, 98.5)],
                vec![Face {
                    cells: [0, 1],
                    points: [0, 1],
                    unit_normal: [1.0, 0.0],
                    length: 10.0,
                    minimum_elevation: curve[0][0],
                }],
                vec![[10.0, 0.0], [10.0, 10.0]],
                2,
                vec![OrientedFace {
                    face: 0,
                    orientation: 1,
                }],
            ),
            HydraulicTables {
                cell_volume: Arc::new(Tables::from_owned(
                    vec![0..2, 2..4],
                    vec![[99.0, 0.0], [110.0, 1100.0], [98.5, 0.0], [110.0, 1150.0]],
                )),
                face_area: Arc::new(Tables::from_owned(
                    std::iter::once(0..curve.len()).collect(),
                    curve.to_vec(),
                )),
                face_memo: FaceMemo::default(),
            },
        )
    }

    /// Given the area's own table, the cut-table route is the interior face route, bit for bit;
    /// given a cut table it reads the cut and not the area's.
    #[test]
    fn a_cut_table_replaces_the_face_table() {
        let own = [
            [100.0, 0.0, 0.0, 0.03],
            [102.0, 20.0, 14.0, 0.03],
            [106.0, 60.0, 18.0, 0.03],
        ];
        let area = two_cells(&own);
        let [previous, iterate] = [[103.25, 101.5], [103.75, 101.0]];
        for weight in [0.5, 1.0] {
            let (stage, section, radius) =
                interior_face_hydraulics(&area, 0, previous, iterate, weight);
            let (cut_stage, cut_section, cut_radius) =
                weighted_face_hydraulics(&area, 0, (100.0, &own), [previous, iterate], weight);
            assert_eq!(stage.to_bits(), cut_stage.to_bits());
            assert_eq!(section.area.to_bits(), cut_section.area.to_bits());
            assert_eq!(section.perimeter.to_bits(), cut_section.perimeter.to_bits());
            assert_eq!(radius.to_bits(), cut_radius.to_bits());
        }
        // The face cut down to 99 ft carries more area at the same water.
        let cut = [
            [99.0, 0.0, 0.0, 0.03],
            [102.0, 30.0, 16.0, 0.03],
            [106.0, 70.0, 20.0, 0.03],
        ];
        let (_, own_section, _) = interior_face_hydraulics(&area, 0, previous, iterate, 0.5);
        let (_, cut_section, _) =
            weighted_face_hydraulics(&area, 0, (99.0, &cut), [previous, iterate], 0.5);
        assert!(cut_section.area > own_section.area);
    }

    #[test]
    fn parallel_prepare_and_assemble_are_bitwise_identical_to_serial() {
        use super::{ActivePressure, FixedContinuityRow, InteriorCellFaces};
        // 20x20 grid (400 cells) so `force_parallel(true)` splits across threads (> GRAIN=256).
        let (nx, ny) = (20, 20);
        let physical = nx * ny;
        let mut cells = Vec::with_capacity(physical + 2 * (nx + ny));
        for y in 0..ny {
            for x in 0..nx {
                cells.push(Cell {
                    center: [x as f64 + 0.5, y as f64 + 0.5],
                    minimum_elevation: 0.0,
                    surface_area: 100.0,
                    faces: 0..0,
                });
            }
        }
        let mut points = Vec::with_capacity((nx + 1) * (ny + 1));
        for y in 0..=ny {
            for x in 0..=nx {
                points.push([x as f64, y as f64]);
            }
        }
        let pid = |x: usize, y: usize| y * (nx + 1) + x;
        let cid = |x: usize, y: usize| y * nx + x;
        let mut faces = Vec::new();
        let mut stage_faces = Vec::new();
        for y in 0..ny {
            for x in 0..=nx {
                let (left, right) = if x == 0 {
                    let g = cells.len();
                    cells.push(Cell {
                        center: [-0.5, y as f64 + 0.5],
                        minimum_elevation: 0.0,
                        surface_area: 0.0,
                        faces: 0..0,
                    });
                    stage_faces.push(faces.len());
                    (g, cid(0, y))
                } else if x == nx {
                    let g = cells.len();
                    cells.push(Cell {
                        center: [nx as f64 + 0.5, y as f64 + 0.5],
                        minimum_elevation: 0.0,
                        surface_area: 0.0,
                        faces: 0..0,
                    });
                    (cid(nx - 1, y), g)
                } else {
                    (cid(x - 1, y), cid(x, y))
                };
                faces.push(Face {
                    cells: [left, right],
                    points: [pid(x, y), pid(x, y + 1)],
                    unit_normal: [1.0, 0.0],
                    length: 10.0,
                    minimum_elevation: 0.0,
                });
            }
        }
        for y in 0..=ny {
            for x in 0..nx {
                let (left, right) = if y == 0 {
                    let g = cells.len();
                    cells.push(Cell {
                        center: [x as f64 + 0.5, -0.5],
                        minimum_elevation: 0.0,
                        surface_area: 0.0,
                        faces: 0..0,
                    });
                    (g, cid(x, 0))
                } else if y == ny {
                    let g = cells.len();
                    cells.push(Cell {
                        center: [x as f64 + 0.5, ny as f64 + 0.5],
                        minimum_elevation: 0.0,
                        surface_area: 0.0,
                        faces: 0..0,
                    });
                    (cid(x, ny - 1), g)
                } else {
                    (cid(x, y - 1), cid(x, y))
                };
                faces.push(Face {
                    cells: [left, right],
                    points: [pid(x, y), pid(x + 1, y)],
                    unit_normal: [0.0, 1.0],
                    length: 10.0,
                    minimum_elevation: 0.0,
                });
            }
        }
        let mut adj: Vec<Vec<OrientedFace>> = vec![Vec::new(); cells.len()];
        for (f, face) in faces.iter().enumerate() {
            adj[face.cells[0]].push(OrientedFace {
                face: f,
                orientation: 1,
            });
            adj[face.cells[1]].push(OrientedFace {
                face: f,
                orientation: -1,
            });
        }
        let mut cell_faces = Vec::new();
        for (c, list) in adj.into_iter().enumerate() {
            let start = cell_faces.len();
            cell_faces.extend(list);
            cells[c].faces = start..cell_faces.len();
        }
        let mut mesh = Mesh::with_edge_vectors(cells, faces, points, physical, cell_faces);
        let interior = InteriorCellFaces::build(&mesh).expect("interior");
        let weights: Vec<f64> = (0..mesh.faces.len())
            .map(|f| 0.5 + ((f * 37) % 100) as f64 * 0.03125)
            .collect();
        let all_cells: Vec<usize> = (0..physical).collect();
        let partial_cells: Vec<usize> = (0..physical - 40).collect();
        let all_rows: Vec<FixedContinuityRow> = (0..physical)
            .map(|c| FixedContinuityRow {
                stage: 100.0 + (c as f64) * 0.013,
                storage: 500.0 + (c as f64) * 1.7,
                storage_derivative: 100.0 + ((c * 13) % 29) as f64 * 0.25,
                target: 505.0 + (c as f64) * 1.65,
            })
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("pool");
        let face_mask: Vec<bool> = (0..mesh.faces.len()).map(|f| f % 5 != 0).collect();

        for (active, legacy, mask) in [
            (all_cells.as_slice(), false, None),
            (partial_cells.as_slice(), false, None),
            (all_cells.as_slice(), true, None),
            (partial_cells.as_slice(), false, Some(face_mask.as_slice())),
        ] {
            mesh.legacy_swe = legacy;
            let rows = &all_rows[..active.len()];
            let mut serial = ActivePressure::new(&mesh, active).expect("serial");
            let mut par = ActivePressure::new(&mesh, active).expect("par");
            serial
                .prepare_native(&mesh, &weights, &stage_faces, mask)
                .expect("serial prepare");
            crate::par::force_parallel(true);
            par.prepare_native_par(Some(&pool), &interior, &mesh, &weights, &stage_faces, mask)
                .expect("par prepare");
            let (sm, sr) = serial.assemble_prepared(rows).expect("serial assemble");
            let (pm, pr) = par
                .assemble_prepared_par(Some(&pool), rows)
                .expect("par assemble");
            crate::par::force_parallel(false);

            assert_eq!(sm.values.len(), pm.values.len());
            for (a, b) in sm.values.iter().zip(&pm.values) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert_eq!(sr.len(), pr.len());
            for (a, b) in sr.iter().zip(pr) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}
