//! Correction ND-4 (docs/native-defects.md): a diffusion-wave step that neither makes nor loses
//! water when cells drain.
//!
//! HEC-RAS, and this engine by default, end a step on the volume residual of the wet cells only and
//! then raise every drained cell to its bed. A cell that gave away more water than it had keeps the
//! overdraft as new water. Here the accepted face volumes are closed cell by cell instead:
//!
//! 1. every face carries one volume, added to one side and taken from the other;
//! 2. a cell that would end below empty gives less: first through its boundary faces, which leaves
//!    the water surface as solved, then through its interior faces, whose receivers are looked at
//!    again;
//! 3. a cell's stage is the solved one where it holds the cell's volume, else the stage of that
//!    volume.
//!
//! Outflows only shrink and never below zero, and a cell without outflow holds at least the water
//! it started with, so the limiter has a solution whenever no source takes water. A source that
//! takes more than its cell can give is an error.

use crate::cell_beds::CellBeds;
use crate::dw::{FaceTerm, Step};
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use std::collections::VecDeque;

/// A volume mismatch below this depth over the cell's full surface is rounding, ft.
const ROUNDING_DEPTH: f64 = 1e-10;
/// Visits of overdrawn cells per mesh cell before the limiter gives up.
const VISITS_PER_CELL: usize = 64;

/// The solved step, before its stages are raised to the beds.
pub(crate) struct Solved<'a> {
    pub area: &'a FlowArea,
    pub beds: &'a CellBeds,
    pub previous_stage: &'a [f64],
    /// The accepted stage of the linear system: it can stand below the bed.
    pub stage: &'a [f64],
    pub sources: &'a [f64],
    pub terms: &'a [FaceTerm],
    /// The implicit volume weight of each face in the last system, ft².
    pub weight: &'a dyn Fn(usize) -> f64,
    pub seconds: f64,
    pub theta: f64,
}

impl Solved<'_> {
    /// The water that crosses `face` in the step in the direction of its stored normal, ft³: the
    /// face's term of the balance that was solved.
    fn volume(&self, face: usize) -> f64 {
        let explicit = (1.0 - self.theta) * self.seconds;
        let mesh = &self.area.mesh;
        match self.terms[face] {
            FaceTerm::Closed => 0.0,
            FaceTerm::Interior { conductance } => {
                let [a, b] = mesh.faces[face].cells;
                (self.weight)(face) * (self.stage[a] - self.stage[b])
                    + explicit * conductance * (self.previous_stage[a] - self.previous_stage[b])
            }
            FaceTerm::Stage {
                conductance,
                elevation,
            } => {
                let (cell, sign) = mesh.boundary_cell(face).expect("checked by the step");
                let outward = (self.weight)(face) * (self.stage[cell] - elevation)
                    + explicit * conductance * (self.previous_stage[cell] - elevation);
                f64::from(sign) * outward
            }
            FaceTerm::Flux { discharge } => self.seconds * discharge,
        }
    }

    fn surface(&self, cell: usize) -> f64 {
        f64::from(self.area.mesh.cells[cell].surface_area)
    }

    fn stored(&self, cell: usize, stage: f64) -> f64 {
        let curve = self.area.tables.cell_volume.curve(cell);
        let stage = self.beds.table_stage(cell, stage);
        cell_storage(curve, self.surface(cell), stage).0
    }
}

/// Close the balance of `step`: its stages hold exactly the water that its faces and sources
/// carried, its discharges are what the faces carried where that was limited, and its residual is
/// the largest imbalance left in a cell, which is rounding.
pub(crate) fn close(solved: &Solved<'_>, step: &mut Step) -> Result<(), String> {
    let mesh = &solved.area.mesh;
    let n = mesh.physical_cell_count;
    let mut crossed: Vec<f64> = (0..mesh.faces.len()).map(|f| solved.volume(f)).collect();
    let held: Vec<f64> = (0..n)
        .map(|c| solved.stored(c, solved.previous_stage[c]) + solved.seconds * solved.sources[c])
        .collect();
    let empty: Vec<f64> = (0..n)
        .map(|c| solved.stored(c, solved.beds.levels()[c]))
        .collect();
    let volume = |crossed: &[f64], cell: usize| {
        mesh.cell_faces(cell).iter().fold(held[cell], |v, entry| {
            v - f64::from(entry.orientation) * crossed[entry.face]
        })
    };

    let mut limited = vec![false; mesh.faces.len()];
    let mut queue: VecDeque<usize> = (0..n).collect();
    let mut queued = vec![true; n];
    let mut visits = 0;
    while let Some(cell) = queue.pop_front() {
        queued[cell] = false;
        let rounding = ROUNDING_DEPTH * solved.surface(cell);
        let mut short = empty[cell] - volume(&crossed, cell);
        if short.is_nan() {
            return Err(format!("drying-cell correction: cell {cell} has no volume"));
        }
        if short <= rounding {
            continue;
        }
        visits += 1;
        if visits > VISITS_PER_CELL * n {
            return Err(format!(
                "drying-cell correction: the outflow limits of the step did not settle; cell \
                 {cell} still gives {short} ft^3 more than it holds"
            ));
        }
        for boundary in [true, false] {
            let gives = |crossed: &[f64]| {
                let entries = mesh.cell_faces(cell).iter();
                let out = entries.map(|e| (e.face, f64::from(e.orientation) * crossed[e.face]));
                out.filter(|&(face, out)| {
                    out > 0.0 && mesh.boundary_cell(face).is_some() == boundary
                })
                .collect::<Vec<_>>()
            };
            let out = gives(&crossed);
            let total: f64 = out.iter().map(|&(_, v)| v).sum();
            if total <= 0.0 || short <= rounding {
                continue;
            }
            let share = if short >= total {
                0.0
            } else {
                1.0 - short / total
            };
            short -= total.min(short);
            for (face, _) in out {
                crossed[face] *= share;
                limited[face] = true;
                for other in mesh.faces[face].cells {
                    if other != cell && other < n && !queued[other] {
                        queued[other] = true;
                        queue.push_back(other);
                    }
                }
            }
        }
        if short > rounding {
            return Err(format!(
                "drying-cell correction: cell {cell} loses {short} ft^3 more than it holds with \
                 every outflow closed"
            ));
        }
    }

    step.maximum_volume_residual = 0.0;
    for (cell, &empty) in empty.iter().enumerate() {
        let target = volume(&crossed, cell).max(empty);
        let rounding = ROUNDING_DEPTH * solved.surface(cell);
        let left = (solved.stored(cell, step.stage[cell]) - target).abs();
        if left <= rounding {
            step.maximum_volume_residual = step.maximum_volume_residual.max(left);
            continue;
        }
        let bed = solved.beds.levels()[cell];
        let curve = solved.area.tables.cell_volume.curve(cell);
        let drop = solved.beds.table_stage(cell, bed) - bed;
        let stage = (stage_of(curve, solved.surface(cell), target) - drop).max(bed);
        let missed = (solved.stored(cell, stage) - target).abs();
        let resolved = 1e-14 * (stage.abs() * solved.surface(cell) + target);
        // The volume of one unit in the last place of the stage is as close as a stage gets.
        if missed.is_nan() || missed > rounding.max(resolved) {
            return Err(format!(
                "drying-cell correction: no stage of cell {cell} holds its {target} ft^3"
            ));
        }
        step.maximum_volume_residual = step.maximum_volume_residual.max(missed);
        step.stage[cell] = stage;
    }
    for (face, discharge) in step.discharge.iter_mut().enumerate() {
        // An imposed stage books what its weight carried, which the reported gradient equals only
        // to rounding.
        if limited[face] || matches!(solved.terms[face], FaceTerm::Stage { .. }) {
            *discharge = crossed[face] / solved.seconds;
        }
    }
    Ok(())
}

/// The lowest table elevation that holds `volume`; above the table the full surface counts.
fn stage_of(curve: &[[f32; 2]], surface: f64, volume: f64) -> f64 {
    let row = |i: usize| curve[i].map(f64::from);
    let upper = curve.partition_point(|row| f64::from(row[1]) < volume);
    if upper == 0 {
        return curve.first().map_or(f64::NAN, |row| f64::from(row[0]));
    }
    let low = row(upper - 1);
    let slope = if upper == curve.len() {
        surface
    } else {
        let high = row(upper);
        (high[1] - low[1]) / (high[0] - low[0])
    };
    low[0] + (volume - low[1]) / slope
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dw::{DiffusionWave, StepControls};
    use crate::forcing::tests::two_cell_area;
    use fast_unsteady_linalg::skyline::SkylineSolver;

    const SECONDS: f64 = 30.0;

    fn step(on: bool, theta: f64, stage: &[f64], terms: &[FaceTerm], sources: &[f64]) -> Step {
        let area = two_cell_area();
        let mut engine = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
        engine.set_conserve_drying(on);
        let controls = StepControls {
            seconds: SECONDS,
            theta,
            stage_tolerance: 1e-9,
            volume_tolerance: 1e-9,
            max_iterations: 40,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        engine.step(stage, terms, sources, controls).unwrap()
    }

    /// Water made by a step: the storage change less what the boundary faces and sources report.
    fn made(start: &[f64], step: &Step, sources: &[f64]) -> f64 {
        let area = two_cell_area();
        let stored = |stage: &[f64]| -> f64 {
            (0..2)
                .map(|c| cell_storage(area.tables.cell_volume.curve(c), 100.0, stage[c]).0)
                .sum()
        };
        let out: f64 = (0..step.discharge.len())
            .filter_map(|f| {
                let (_, sign) = area.mesh.boundary_cell(f)?;
                Some(f64::from(sign) * step.discharge[f] * SECONDS)
            })
            .sum();
        let source: f64 = sources.iter().sum::<f64>() * SECONDS;
        stored(&step.stage) - stored(start) + out - source
    }

    fn outflow(cfs: f64) -> FaceTerm {
        let area = two_cell_area();
        let (_, sign) = area.mesh.boundary_cell(0).unwrap();
        FaceTerm::Flux {
            discharge: f64::from(sign) * cfs,
        }
    }

    #[test]
    fn a_cell_that_drains_gives_its_boundary_only_what_it_holds() {
        // Cell 0 holds 50 ft3 and is asked for 90 ft3; cell 1 is dry behind a closed face.
        let start = [100.5, 100.5];
        let terms = [outflow(3.0), FaceTerm::Closed, FaceTerm::Closed];
        for theta in [0.6, 1.0] {
            let native = step(false, theta, &start, &terms, &[0.0; 2]);
            assert_eq!(native.stage, [100.0, 100.5]);
            assert!((made(&start, &native, &[0.0; 2]) - 40.0).abs() < 1e-9);

            let kept = step(true, theta, &start, &terms, &[0.0; 2]);
            assert_eq!(kept.stage, native.stage, "the water surface stays");
            assert!(made(&start, &kept, &[0.0; 2]).abs() < 1e-9);
            assert!((kept.discharge[0].abs() - 50.0 / SECONDS).abs() < 1e-12);
            assert!((native.maximum_volume_residual - 40.0).abs() < 1e-9);
            assert!(kept.maximum_volume_residual < 1e-9);
        }
    }

    #[test]
    fn a_neighbour_gets_only_what_a_drained_cell_could_give() {
        // Cell 0 holds 100 ft3. Its start-of-step flow gives cell 1 150 ft3 and the outlet takes
        // 60 ft3: the outlet gives way first, then the flow between the cells.
        let area = two_cell_area();
        let start = [101.0, 100.5];
        let open = FaceTerm::Interior { conductance: 20.0 };
        let mut step = Step {
            stage: vec![100.0, 102.0],
            discharge: vec![2.0, 0.0, 10.0],
            iterations: 1,
            maximum_volume_residual: 0.0,
        };
        let solved = Solved {
            area: &area,
            beds: &CellBeds::of(&area.mesh),
            previous_stage: &start,
            stage: &[98.9, 102.0],
            sources: &[0.0; 2],
            terms: &[outflow(2.0), FaceTerm::Closed, open],
            weight: &|_| 0.0,
            seconds: SECONDS,
            theta: 0.5,
        };
        close(&solved, &mut step).unwrap();
        assert_eq!(step.stage[0], 100.0);
        assert!((step.stage[1] - 101.5).abs() < 1e-9, "{:?}", step.stage);
        assert_eq!(step.discharge[0], 0.0);
        assert!((step.discharge[2] - 100.0 / SECONDS).abs() < 1e-12);
        assert!(made(&start, &step, &[0.0; 2]).abs() < 1e-8);
    }

    #[test]
    fn a_step_without_overdraft_is_the_same_step() {
        let start = [101.5, 101.0];
        let terms = [
            outflow(0.5),
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 1.0 },
        ];
        for theta in [0.6, 1.0] {
            let native = step(false, theta, &start, &terms, &[0.1, 0.0]);
            let kept = step(true, theta, &start, &terms, &[0.1, 0.0]);
            assert_eq!(kept.stage, native.stage);
            assert_eq!(kept.discharge, native.discharge);
        }
    }

    #[test]
    fn an_imposed_stage_books_the_water_it_moved() {
        let start = [101.0, 100.5];
        let line = FaceTerm::Stage {
            conductance: 30.0,
            elevation: 99.0,
        };
        for theta in [0.6, 1.0] {
            let terms = [line, FaceTerm::Closed, FaceTerm::Closed];
            let kept = step(true, theta, &start, &terms, &[0.0; 2]);
            assert_eq!(kept.stage[0], 100.0);
            assert!(made(&start, &kept, &[0.0; 2]).abs() < 1e-9);
        }
    }

    #[test]
    fn a_dry_mesh_delivers_no_withdrawal() {
        let start = [100.0, 100.5];
        let terms = [outflow(0.25), FaceTerm::Closed, FaceTerm::Closed];
        let native = step(false, 1.0, &start, &terms, &[0.0; 2]);
        // The request is reported, and so is the volume it did not get.
        assert_eq!(native.discharge[0].abs(), 0.25);
        assert_eq!(native.maximum_volume_residual, 0.25 * SECONDS);
        let kept = step(true, 1.0, &start, &terms, &[0.0; 2]);
        assert_eq!(kept.discharge, [0.0; 3]);
        assert_eq!(kept.maximum_volume_residual, 0.0);
        assert_eq!((native.stage, kept.stage), (start.into(), start.into()));
    }

    #[test]
    fn a_source_that_takes_more_than_the_cell_holds_is_an_error() {
        let area = two_cell_area();
        let mut step = Step {
            stage: vec![100.0, 100.5],
            discharge: vec![0.0; 3],
            iterations: 1,
            maximum_volume_residual: 0.0,
        };
        let solved = Solved {
            area: &area,
            beds: &CellBeds::of(&area.mesh),
            previous_stage: &[100.5, 100.5],
            stage: &[99.0, 100.5],
            sources: &[-2.0, 0.0],
            terms: &[FaceTerm::Closed; 3],
            weight: &|_| 0.0,
            seconds: SECONDS,
            theta: 1.0,
        };
        let error = close(&solved, &mut step).unwrap_err();
        assert!(error.contains("every outflow closed"), "{error}");
    }
}
