//! The bed elevation of each cell as a run reads it.
//!
//! The beds are the mesh's own until a breach inside the mesh cuts a connection face below the
//! bed of a cell beside it. HEC-RAS 7.0.2 then takes the cut as that cell's bed and slides the
//! cell's whole volume table down by the difference, at an unchanged water surface: the cell
//! holds more water after the step than its faces brought (derived BaldEagle p03, 30 s steps: 3.56
//! and 66.41 ac-ft against 3.55 and 66.41 ac-ft in the reported area volume).
//!
//! The stored water is counted anew only in a wet cell that the step solved for to its end. A dry
//! cell, or a wet one outside the local grid that ended the step, keeps the volume it had, and its
//! water surface: the next step starts from both ([`CellBeds::uncounted`]; three more derived p03
//! plans).
//!
//! A crest that lies just below a cell from the start lowers the bed the same way, once, in the
//! mesh and its volume table (`same_mesh_link::lower_beds_to_crests`). The mesh then keeps the
//! cell's own bed ([`Mesh::own_beds`]).

use crate::geometry::FlowArea;
use crate::mesh::Mesh;

#[derive(Debug, Clone, Copy)]
struct Uncounted {
    cell: usize,
    bed: f64,
    drop: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct CellBeds {
    levels: Vec<f64>,
    /// How far each bed has been lowered; empty while none has.
    drops: Vec<f64>,
    /// How far the mesh's bed lies below the cell's own one; empty where no crest lowered any.
    shifts: Vec<f64>,
    /// The cells whose bed the last step's cut lowered without counting their stored water anew,
    /// each with the bed and the drop that its volume was counted at. The next step starts from
    /// that volume.
    uncounted: Vec<Uncounted>,
}

impl CellBeds {
    /// The beds of the mesh's physical cells.
    pub(crate) fn of(mesh: &Mesh) -> Self {
        let mut shifts = Vec::new();
        if !mesh.own_beds.is_empty() {
            shifts.resize(mesh.physical_cell_count, 0.0);
            for &(cell, own) in &mesh.own_beds {
                shifts[cell] = f64::from(own) - f64::from(mesh.cells[cell].minimum_elevation);
            }
        }
        Self {
            shifts,
            levels: mesh.cells[..mesh.physical_cell_count]
                .iter()
                .map(|cell| f64::from(cell.minimum_elevation))
                .collect(),
            drops: Vec::new(),
            uncounted: Vec::new(),
        }
    }

    /// `count` cells with one bed.
    #[cfg(test)]
    pub(crate) fn level(count: usize, bed: f64) -> Self {
        Self {
            levels: vec![bed; count],
            drops: Vec::new(),
            shifts: Vec::new(),
            uncounted: Vec::new(),
        }
    }

    /// The bed of every physical cell.
    pub(crate) fn levels(&self) -> &[f64] {
        &self.levels
    }

    #[inline]
    fn uncounted(&self, cell: usize) -> Option<&Uncounted> {
        self.uncounted.iter().find(|held| held.cell == cell)
    }

    /// Whether `cell`, at the accepted `stage` of a step, holds water.
    #[inline]
    pub(crate) fn wet(&self, cell: usize, stage: f64) -> bool {
        let held = self.uncounted(cell);
        stage > held.map_or(self.levels[cell], |held| held.bed)
    }

    /// The elevation at which a cell's own volume table gives what the cell can store at `stage`.
    #[inline]
    pub(crate) fn table_stage(&self, cell: usize, stage: f64) -> f64 {
        if self.drops.is_empty() {
            stage
        } else {
            stage + self.drops[cell]
        }
    }

    /// The elevation at which a cell's own volume table gives the water the cell holds at the
    /// accepted `stage` of a step: that of [`Self::table_stage`], except in an uncounted cell.
    #[inline]
    pub(crate) fn stored_stage(&self, cell: usize, stage: f64) -> f64 {
        match self.uncounted(cell) {
            Some(held) => stage + held.drop,
            None => self.table_stage(cell, stage),
        }
    }

    /// The rates that take the water the uncounted cells do not hold out of a step of `seconds`
    /// from `stage`: (cell, ft³/s). A step reads what each cell can store at its start; with these
    /// among its sources it starts from what the cell holds.
    pub(crate) fn missing_water<'a>(
        &'a self,
        area: &'a FlowArea,
        stage: &'a [f64],
        seconds: f64,
    ) -> impl Iterator<Item = (usize, f64)> + 'a {
        self.uncounted.iter().map(move |&Uncounted { cell, .. }| {
            let volume = |elevation: f64| {
                crate::htab::cell_storage(
                    area.tables.cell_volume.curve(cell),
                    f64::from(area.mesh.cells[cell].surface_area),
                    elevation,
                )
                .0
            };
            let [held, full] = [
                self.stored_stage(cell, stage[cell]),
                self.table_stage(cell, stage[cell]),
            ];
            (cell, (volume(held) - volume(full)) / seconds)
        })
    }

    /// The bed-limited water surface of the interior face between `cells`. Beside a lowered bed
    /// the depth of the higher water counts from the bed as it stands, and the drop to the other
    /// cell stays the one between the mesh's own beds.
    ///
    /// Read off the volume balance of the six cells beside the breach of derived BaldEagle p03
    /// (HEC-RAS 7.0.2, 582 steps of 30 s); see `docs/2d-breach.md`. The cells that a 300,219-cell
    /// rain plan's crests lower at the start follow it too: with the step between the lowered beds
    /// they leave HEC-RAS 7.0.2 by 1e-4 to 2e-3 ft within 40 minutes, with their own ones by no
    /// more than one float32 digit (3.1e-5 ft).
    pub(crate) fn interior_face_stage(
        &self,
        cells: [usize; 2],
        stage: [f64; 2],
        face_invert: f64,
    ) -> f64 {
        let beds = cells.map(|cell| self.levels[cell]);
        if self.drops.is_empty() && self.shifts.is_empty() || stage[0] == stage[1] {
            return crate::forcing::interior_face_stage(stage, beds, face_invert);
        }
        let [high, low] = if stage[0] > stage[1] { [0, 1] } else { [1, 0] };
        let own = |side: usize| {
            let up = |by: &[f64]| by.get(cells[side]).copied().unwrap_or(0.0);
            beds[side] + up(&self.drops) + up(&self.shifts)
        };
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

    /// The beds after a step in which a breach cut faces (face, cut elevation): each cell beside a
    /// face cut below its bed takes the cut as its bed. `None` when nothing changes. The step ended
    /// at `stage`, and on the local grid of the cells `grid`, or on the full mesh.
    pub(crate) fn after_step(
        &self,
        mesh: &Mesh,
        cut: impl Iterator<Item = (usize, f64)>,
        stage: &[f64],
        grid: Option<&[usize]>,
    ) -> Option<Self> {
        let cut: Vec<(usize, f64)> = cut
            .flat_map(|(face, bed)| mesh.faces[face].cells.map(|cell| (cell, bed)))
            .filter(|&(cell, bed)| self.above(cell, bed))
            .collect();
        // The step evaluated every cell over the beds it read, so none stays uncounted.
        (!cut.is_empty() || !self.uncounted.is_empty()).then(|| {
            let mut beds = self.clone();
            beds.uncounted.clear();
            for &(cell, _) in &cut {
                let solved = grid.is_none_or(|grid| grid.contains(&cell));
                let bed = self.levels[cell];
                if (stage[cell] <= bed || !solved) && beds.uncounted(cell).is_none() {
                    let drop = self.drops.get(cell).copied().unwrap_or(0.0);
                    beds.uncounted.push(Uncounted { cell, bed, drop });
                }
            }
            for (cell, bed) in cut {
                beds.lower(cell, bed);
            }
            beds
        })
    }

    /// The cells whose bed a breach has lowered during the run, in ascending order.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn dropped(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.drops.len()).filter(|&cell| self.drops[cell] > 0.0)
    }

    /// The cells whose bed lies below their own one, in ascending order.
    pub(crate) fn lowered(&self) -> impl Iterator<Item = usize> + '_ {
        let below = |by: &[f64], cell: usize| by.get(cell).is_some_and(|&by| by > 0.0);
        (0..self.drops.len().max(self.shifts.len()))
            .filter(move |&cell| below(&self.drops, cell) || below(&self.shifts, cell))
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

    #[test]
    fn only_a_wet_cell_the_step_solved_for_has_its_water_counted_over_a_lowered_bed() {
        let area = two_cell_area();
        let face = (0..area.mesh.faces.len())
            .find(|&f| area.mesh.boundary_cell(f).is_none())
            .unwrap();
        let cut = |stage: [f64; 2], grid: Option<&[usize]>| {
            CellBeds::of(&area.mesh)
                .after_step(&area.mesh, [(face, 98.0)].into_iter(), &stage, grid)
                .unwrap()
        };
        // The first cell is wet by a hundredth, the second dry at its bed.
        let stage = [100.01, 100.5];
        let beds = cut(stage, None);
        assert_eq!(beds.levels(), [98.0, 98.0]);
        assert_eq!([0, 1].map(|c| beds.wet(c, stage[c])), [true, false]);
        assert_eq!(
            [0, 1].map(|c| beds.stored_stage(c, stage[c])),
            [102.01, 100.5]
        );
        assert_eq!(
            [0, 1].map(|c| beds.table_stage(c, stage[c])),
            [102.01, 103.0]
        );
        // The next step starts without the water the dry cell could store below its old bed.
        let volume = |cell: usize, elevation: f64| {
            let surface = f64::from(area.mesh.cells[cell].surface_area);
            let curve = area.tables.cell_volume.curve(cell);
            crate::htab::cell_storage(curve, surface, elevation).0
        };
        let missing: Vec<_> = beds.missing_water(&area, &stage, 2.0).collect();
        assert_eq!(missing, [(1, (volume(1, 100.5) - volume(1, 103.0)) / 2.0)]);
        assert!(missing[0].1 < 0.0);
        // After that step every cell is counted, and nothing changes any more.
        let next = beds.after_step(&area.mesh, std::iter::empty(), &stage, None);
        let next = next.unwrap();
        assert!(next.wet(1, 98.5) && !next.wet(1, 98.0));
        assert_eq!(next.stored_stage(1, 99.0), 101.5);
        assert_eq!(next.missing_water(&area, &stage, 2.0).count(), 0);
        let unchanged = next.after_step(&area.mesh, std::iter::empty(), &stage, None);
        assert!(unchanged.is_none());
        // A wet cell outside the grid that ended the step keeps its volume, and stays wet.
        let stage = [100.01, 100.51];
        assert_eq!(
            cut(stage, None).missing_water(&area, &stage, 2.0).count(),
            0
        );
        let beds = cut(stage, Some(&[1]));
        assert!(beds.wet(0, stage[0]) && beds.wet(1, stage[1]));
        assert_eq!(
            [0, 1].map(|c| beds.stored_stage(c, stage[c])),
            [100.01, 103.01]
        );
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

    /// A crest that lowered the bed in the mesh gives the face stage of a breach cut to the same
    /// level, and the volume table, slid with the bed already, takes no second slide.
    #[test]
    fn a_bed_lowered_in_the_mesh_keeps_the_step_between_the_own_beds() {
        let mut area = two_cell_area();
        let mut cut = CellBeds::of(&area.mesh);
        cut.lower(1, 100.25);
        let mesh = area.edit().0;
        mesh.cells[1].minimum_elevation = 100.25;
        mesh.own_beds = vec![(1, 100.5)];
        let mut beds = CellBeds::of(&area.mesh);
        assert_eq!(beds.lowered().collect::<Vec<_>>(), [1]);
        assert_eq!(beds.table_stage(1, 101.0), 101.0);
        for stage in [[100.7, 100.9], [100.2, 100.6], [100.9, 100.7], [100.6; 2]] {
            let read = |beds: &CellBeds| beds.interior_face_stage([0, 1], stage, 100.1);
            assert_eq!(read(&beds), read(&cut), "{stage:?}");
        }
        // A later cut slides the table by its own part only.
        beds.lower(1, 100.0);
        cut.lower(1, 100.0);
        assert_eq!(beds.table_stage(1, 101.0), 101.25);
        let read = |beds: &CellBeds| beds.interior_face_stage([0, 1], [100.2, 100.6], 100.1);
        assert_eq!(read(&beds), read(&cut));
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
