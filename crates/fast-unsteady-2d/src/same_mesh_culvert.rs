use crate::dw::{Transfer, TransferMode};
use crate::geometry::FlowArea;
use crate::same_mesh_layout::SameMeshLayout;
use crate::same_mesh_weir::EquationOverflow;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::LevelCulvert;

const BARRELS: &str = "Geometry/Structures/Culvert Groups/Barrels/Attributes";

#[derive(Debug)]
pub(crate) struct Culvert {
    barrel: LevelCulvert,
    start_overflow: Option<EquationOverflow>,
    face: usize,
    cells: [usize; 2],
    pub(crate) reference_station: f32,
    first_cell_is_headwater: bool,
}

impl Culvert {
    pub(crate) fn read(
        bundle: &Bundle,
        area: &FlowArea,
        layout: &SameMeshLayout,
        gravity: f32,
    ) -> Result<Self, String> {
        if bundle.summary.units_system != "US Customary" {
            return Err(format!(
                "{}: level barrel routing requires US customary units",
                layout.name
            ));
        }
        let h = &bundle.h5;
        let barrel =
            LevelCulvert::read(h, layout.structure, gravity).map_err(|error| error.to_string())?;
        let structures = h.compound_number(BARRELS, "Structure ID")?;
        let hw = h.compound_f32(BARRELS, "US Station")?;
        let tw = h.compound_f32(BARRELS, "DS Station")?;
        let mut own = structures
            .into_iter()
            .zip(hw.into_iter().zip(tw))
            .filter(|&(id, _)| id == layout.structure as f64);
        let invalid = || format!("{}: invalid culvert barrel stations", layout.name);
        let (_, (head, tail)) = own.next().ok_or_else(invalid)?;
        if own.next().is_some()
            || !head.is_finite()
            || head != tail
            || head < layout.stations[0]
            || head > layout.stations[layout.stations.len() - 1]
        {
            return Err(invalid());
        }
        let index = layout.interval(head);
        let face = layout.faces[index];
        let cells = [layout.headwater_cells[index], layout.tailwater_cells[index]];
        if cells
            .iter()
            .any(|&cell| area.mesh.cells[cell].minimum_elevation > barrel.invert())
        {
            return Err(format!(
                "{}: culvert invert lies below its cells",
                layout.name
            ));
        }
        Ok(Self {
            barrel,
            start_overflow: EquationOverflow::read_culvert_start(bundle, area, layout),
            face,
            cells,
            reference_station: head,
            first_cell_is_headwater: area.mesh.faces[face].cells[0] == cells[0],
        })
    }

    pub(crate) fn name(&self) -> &str {
        self.barrel.name()
    }

    pub(crate) fn start_overflow(&self, hour: f32, stage: &[f64]) -> Option<f32> {
        self.start_overflow
            .as_ref()?
            .culvert_start_flow(hour, stage)
    }

    pub(crate) fn output_cells(&self) -> [i32; 2] {
        self.cells.map(|cell| cell as i32)
    }

    fn levels(&self, stage: &[f64]) -> [f32; 2] {
        self.cells.map(|cell| stage[cell] as f32)
    }

    pub(crate) fn transfer(&self, stage: &[f64]) -> Result<Transfer, String> {
        let flow = self
            .barrel
            .evaluate(self.levels(stage))
            .map_err(|error| error.to_string())?;
        let reverse = flow.discharge < 0.0;
        let [upstream_slope, downstream_slope] = if reverse {
            [-flow.slopes[1], -flow.slopes[0]]
        } else {
            flow.slopes
        };
        Ok(Transfer {
            face: self.face,
            cell: self.cells[usize::from(reverse)],
            sign: if self.first_cell_is_headwater != reverse {
                1.0
            } else {
                -1.0
            },
            toward: if self.first_cell_is_headwater {
                1.0
            } else {
                -1.0
            },
            group: 0,
            discharge: f64::from(flow.discharge.abs()),
            slope: f64::from(upstream_slope),
            mode: TransferMode::AddBetweenCells {
                downstream_slope: f64::from(downstream_slope),
            },
        })
    }

    pub(crate) fn sample(
        &self,
        stage: &[f64],
        taken: Option<&Transfer>,
    ) -> Result<[f32; 5], String> {
        let levels = self.levels(stage);
        let flow = self
            .barrel
            .evaluate(levels)
            .map_err(|error| error.to_string())?;
        let discharge = taken.map_or(flow.discharge, Transfer::headwater_flow);
        let velocity = flow.velocity.map(|v| {
            if flow.discharge != 0.0 {
                v * (discharge / flow.discharge)
            } else {
                v
            }
        });
        Ok([discharge, levels[0], levels[1], velocity[0], velocity[1]])
    }
}
