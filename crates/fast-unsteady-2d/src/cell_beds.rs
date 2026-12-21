//! The bed elevation of each cell as a run reads it.
//!
//! The beds are the mesh's own until a breach inside the mesh cuts a connection face below the
//! bed of a cell beside it. HEC-RAS 7.0.2 then takes the cut as that cell's bed and slides the
//! cell's whole volume table down by the difference, at an unchanged water surface: the cell
//! holds more water after the step than its faces brought (derived BaldEagle p03, 30 s steps: 3.56
//! and 66.41 ac-ft against 3.55 and 66.41 ac-ft in the reported area volume).

use crate::mesh::Mesh;

#[derive(Debug, Clone)]
pub(crate) struct CellBeds {
    levels: Vec<f64>,
    /// How far each bed has been lowered; empty while none has.
    drops: Vec<f64>,
}

impl CellBeds {
    /// The beds of the mesh's physical cells.
    pub(crate) fn of(mesh: &Mesh) -> Self {
        Self {
            levels: mesh.cells[..mesh.physical_cell_count]
                .iter()
                .map(|cell| f64::from(cell.minimum_elevation))
                .collect(),
            drops: Vec::new(),
        }
    }

    /// The bed of every physical cell.
    pub(crate) fn levels(&self) -> &[f64] {
        &self.levels
    }

    /// The elevation at which a cell's own volume table gives its storage at `stage`.
    #[inline]
    pub(crate) fn table_stage(&self, cell: usize, stage: f64) -> f64 {
        if self.drops.is_empty() {
            stage
        } else {
            stage + self.drops[cell]
        }
    }

    /// The bed-limited water surface of the interior face between `cells`. Beside a lowered bed
    /// the depth of the higher water counts from the bed as it stands, and the drop to the other
    /// cell stays the one between the mesh's own beds.
    ///
    /// Read off the volume balance of the six cells beside the breach of derived BaldEagle p03
    /// (HEC-RAS 7.0.2, 582 steps of 30 s); see `docs/2d-breach.md`.
    pub(crate) fn interior_face_stage(
        &self,
        cells: [usize; 2],
        stage: [f64; 2],
        face_invert: f64,
    ) -> f64 {
        let beds = cells.map(|cell| self.levels[cell]);
        if self.drops.is_empty() || stage[0] == stage[1] {
            return crate::forcing::interior_face_stage(stage, beds, face_invert);
        }
        let [high, low] = if stage[0] > stage[1] { [0, 1] } else { [1, 0] };
        let own = |side: usize| beds[side] + self.drops[cells[side]];
        crate::forcing::face_stage_over_step(
            [stage[high], stage[low]],
            beds[high],
            own(high) - own(low),
            face_invert,
        )
    }

    /// Whether lowering the bed of `cell` to `elevation` would change it. Beds never rise.
    pub(crate) fn above(&self, cell: usize, elevation: f64) -> bool {
        elevation < self.levels[cell]
    }

    /// Lower the bed of `cell` to `elevation`; a bed that is already as low stays.
    pub(crate) fn lower(&mut self, cell: usize, elevation: f64) {
        if self.above(cell, elevation) {
            self.drops.resize(self.levels.len(), 0.0);
            self.drops[cell] += self.levels[cell] - elevation;
            self.levels[cell] = elevation;
        }
    }

    /// The cells whose bed has been lowered, in ascending order.
    pub(crate) fn lowered(&self) -> impl Iterator<Item = usize> + '_ {
        self.drops
            .iter()
            .enumerate()
            .filter(|&(_, &drop)| drop > 0.0)
            .map(|(cell, _)| cell)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forcing::tests::two_cell_area;

    #[test]
    fn a_lowered_bed_slides_the_volume_table_and_never_rises() {
        let area = two_cell_area();
        let mut beds = CellBeds::of(&area.mesh);
        assert_eq!(beds.levels(), [100.0, 100.5]);
        assert_eq!(beds.table_stage(1, 101.0), 101.0);
        assert_eq!(beds.lowered().count(), 0);
        beds.lower(1, 98.25);
        beds.lower(1, 99.0);
        assert_eq!(beds.levels(), [100.0, 98.25]);
        assert_eq!(beds.table_stage(1, 101.0), 103.25);
        assert_eq!(beds.table_stage(0, 101.0), 101.0);
        assert_eq!(beds.lowered().collect::<Vec<_>>(), [1]);
        beds.lower(1, 98.0);
        assert_eq!(beds.table_stage(1, 101.0), 103.5);
    }

    /// Faces 28691 and 28880 of derived BaldEagle p03, between a lowered cell and an unlowered
    /// one: HEC-RAS 7.0.2 moved the flow of a face stage of 632.409, 634.423 and 622.419 ft.
    #[test]
    fn the_depth_counts_from_the_lowered_bed_and_the_step_from_the_own_ones() {
        let face = |own: [f32; 2], invert: f64, stage: [f64; 2]| {
            let mut area = two_cell_area();
            for (cell, bed) in area.edit().0.cells.iter_mut().zip(own) {
                cell.minimum_elevation = bed;
            }
            let mut beds = CellBeds::of(&area.mesh);
            let before = beds.interior_face_stage([0, 1], stage, invert);
            beds.lower(0, 590.0);
            let after = beds.interior_face_stage([0, 1], stage, invert);
            assert_eq!(
                after,
                beds.interior_face_stage([1, 0], [stage[1], stage[0]], invert)
            );
            [before, after]
        };
        let dam = |stage| face([627.3995, 585.1874], 627.399, stage);
        let [before, after] = dam([632.678, 623.179]);
        assert!(before < 628.0 && (after - 632.409).abs() < 2e-3, "{after}");
        assert!((dam([634.617, 625.531])[1] - 634.423).abs() < 2e-3);
        let wing = face([610.77783, 583.844], 610.778, [622.517, 609.757]);
        assert!((wing[1] - 622.419).abs() < 2e-3, "{wing:?}");
    }

    #[test]
    fn a_lowered_bed_counts_only_under_the_higher_water() {
        let area = two_cell_area();
        let mut beds = CellBeds::of(&area.mesh);
        // Cell 1 stands half a foot above cell 0.
        let stages = [[100.9, 100.7], [100.7, 100.9]];
        let read = |beds: &CellBeds| stages.map(|z| beds.interior_face_stage([0, 1], z, 100.5));
        let before = read(&beds);
        beds.lower(1, 98.0);
        let after = read(&beds);
        assert_eq!(after[0], before[0]);
        assert_eq!(before[0], 100.9);
        assert!(after[1] > before[1]);
    }
}
