//! Pressure corrections on an ordered subset of physical 2D cells.

use super::FaceContinuityFlux;
use crate::forcing::swe_interior_face_stage;
use crate::geometry::FlowArea;
use crate::htab::FaceHydraulics;
use crate::mesh::Mesh;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, SolverError};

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
    face: usize,
    cells: [usize; 2],
    entry: usize,
}

/// Upper-triangle pressure-correction system. The caller selects the active
/// cells and supplies any external boundary contributions.
pub struct ActivePressure {
    matrix: CsrMatrix,
    hydraulic: Vec<f64>,
    rhs: Vec<f64>,
    links: Vec<InteriorLink>,
    product_rows: Option<Vec<Vec<Option<usize>>>>,
    reverse_upper_product: bool,
    cells: Vec<usize>,
    face_count: usize,
}

impl ActivePressure {
    /// Build a structural pattern for strictly ascending physical cell IDs.
    /// An interior face contributes a slot even when its current weight is zero.
    pub fn new(mesh: &Mesh, active: &[usize]) -> Result<Self, SolverError> {
        if active.is_empty()
            || !mesh.is_physical_cell(*active.last().unwrap())
            || active.windows(2).any(|ids| ids[0] >= ids[1])
        {
            return Err(SolverError::Pattern(
                "expected ascending physical cell IDs for 2D pressure".into(),
            ));
        }

        let n = active.len();
        let mut row_for_cell = vec![None; mesh.cells.len()];
        for (row, &cell) in active.iter().enumerate() {
            row_for_cell[cell] = Some(row);
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut links = Vec::new();
        let mut neighbors = Vec::new();
        for (row, &cell) in active.iter().enumerate() {
            row_ptr.push(col_idx.len());
            col_idx.push(row);
            neighbors.clear();
            for oriented in mesh.cell_faces(cell) {
                let [a, b] = mesh.faces[oriented.face].cells;
                let [Some(left), Some(right)] = [row_for_cell[a], row_for_cell[b]] else {
                    continue;
                };
                let other = if row == left { right } else { left };
                if other > row {
                    neighbors.push((other, oriented.face, [left, right]));
                }
            }
            neighbors.sort_unstable();
            for &(other, face, cells) in &neighbors {
                if col_idx.last() != Some(&other) {
                    col_idx.push(other);
                }
                links.push(InteriorLink {
                    face,
                    cells,
                    entry: col_idx.len() - 1,
                });
            }
        }
        row_ptr.push(col_idx.len());
        let values = vec![0.0; col_idx.len()];
        let pattern = CsrPattern {
            n,
            row_ptr,
            col_idx,
        };
        let product_rows = (n < mesh.physical_cell_count)
            .then(|| partial_product_rows(mesh, active, &row_for_cell, &pattern));
        Ok(Self {
            matrix: CsrMatrix {
                pattern,
                values: values.clone(),
            },
            hydraulic: values,
            rhs: vec![0.0; n],
            links,
            product_rows,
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
            if selected(link.face) {
                values[link.entry] -= weights[link.face];
            }
        }
        Ok(())
    }

    /// Update the volume terms and residual at the current inner iterate.
    pub(super) fn assemble_prepared(
        &mut self,
        rows: &[FixedContinuityRow],
    ) -> Result<(&CsrMatrix, &[f64]), SolverError> {
        if rows.len() != self.cells.len() {
            return Err(SolverError::DimensionMismatch(
                "SWE pressure rows disagree with the active mesh".into(),
            ));
        }
        let pattern = &self.matrix.pattern;
        native_pressure_product(
            pattern,
            &self.hydraulic,
            rows,
            &mut self.rhs,
            self.product_rows.as_deref(),
            self.reverse_upper_product,
        );
        let values = &mut self.matrix.values;
        values.copy_from_slice(&self.hydraulic);
        for ((&diagonal, row), rhs) in pattern.row_ptr.iter().zip(rows).zip(&mut self.rhs) {
            values[diagonal] += row.storage_derivative;
            *rhs = (row.target - row.storage) - *rhs;
            if !values[diagonal].is_finite()
                || values[diagonal] <= 0.0
                || row.storage_derivative < 0.0
                || !rhs.is_finite()
            {
                return Err(SolverError::Backend(
                    "invalid native SWE continuity row".into(),
                ));
            }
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
            let [a, b] = link.cells;
            let flux = fluxes[link.face];
            let weight = flux.pressure_weight;
            if !weight.is_finite() || weight < 0.0 || !flux.known_volume.is_finite() {
                return Err(SolverError::Backend(format!(
                    "invalid 2D continuity flux for face {}",
                    link.face
                )));
            }
            values[diagonal[a]] += weight;
            values[diagonal[b]] += weight;
            values[link.entry] -= weight;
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

// Partial solves compact the matrix only after the volume product. Retain
// zero slots for outside neighbors in their full-grid column positions.
fn partial_product_rows(
    mesh: &Mesh,
    active: &[usize],
    row_for_cell: &[Option<usize>],
    pattern: &CsrPattern,
) -> Vec<Vec<Option<usize>>> {
    active
        .iter()
        .enumerate()
        .map(|(row, &cell)| {
            let mut columns = vec![cell];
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
            columns
                .into_iter()
                .map(|col| {
                    let col = row_for_cell[col]?;
                    let slot = compact.binary_search(&col).ok()?;
                    Some(start + slot)
                })
                .collect()
        })
        .collect()
}

// Each full-width upper row is reduced before adding the reflected entries.
fn native_pressure_product(
    pattern: &CsrPattern,
    values: &[f64],
    rows: &[FixedContinuityRow],
    product: &mut [f64],
    product_rows: Option<&[Vec<Option<usize>>]>,
    reverse_upper_product: bool,
) {
    let ptr = &pattern.row_ptr;
    let col = &pattern.col_idx;
    let term = |entry: usize| values[entry] * rows[col[entry]].stage;
    for (row, (bounds, out)) in ptr.windows(2).zip(product.iter_mut()).enumerate() {
        *out = if reverse_upper_product {
            let mut lanes = [0.0; 8];
            let (blocks, tail) = col[bounds[0]..bounds[1]].as_chunks::<8>();
            for (block, _) in blocks.iter().enumerate() {
                for (lane, sum) in lanes.iter_mut().enumerate() {
                    *sum += term(bounds[0] + block * 8 + lane);
                }
            }
            (bounds[1] - tail.len()..bounds[1]).rev().fold(
                lanes.into_iter().fold(0.0, |sum, lane| sum + lane),
                |sum, entry| sum + term(entry),
            )
        } else if let Some(padded) = product_rows {
            let slots = &padded[row];
            super::ordered_row_product(0, slots.len(), |i| slots[i].map_or(0.0, term))
        } else {
            super::ordered_row_product(bounds[0], bounds[1], term)
        };
    }
    for (i, bounds) in ptr.windows(2).enumerate() {
        for entry in bounds[0] + 1..bounds[1] {
            product[col[entry]] += values[entry] * rows[i].stage;
        }
    }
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
                cell_volume: Arc::new(Tables {
                    ranges: vec![0..2, 2..4],
                    values: vec![[99.0, 0.0], [110.0, 1100.0], [98.5, 0.0], [110.0, 1150.0]],
                }),
                face_area: Arc::new(Tables {
                    ranges: std::iter::once(0..curve.len()).collect(),
                    values: curve.to_vec(),
                }),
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
}
