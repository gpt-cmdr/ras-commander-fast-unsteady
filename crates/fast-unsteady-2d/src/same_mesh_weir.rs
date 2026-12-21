use crate::dw::{Transfer, TransferMode};
use crate::geometry::FlowArea;
use crate::same_mesh_layout::SameMeshLayout;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::weir_submergence::broad_crest_factor;

#[derive(Debug, Clone)]
pub(crate) struct EquationOverflow {
    face: usize,
    cells: [usize; 2],
    first_cell_is_headwater: bool,
    crest: f32,
    stations: [f32; 2],
    coefficient: f32,
    coefficient_times_width: f32,
    submergence_exponent: f32,
}

impl EquationOverflow {
    pub(crate) fn read_culvert_start(
        bundle: &Bundle,
        area: &FlowArea,
        layout: &SameMeshLayout,
    ) -> Option<Self> {
        if layout.faces.len() != 1
            || layout
                .crest
                .iter()
                .any(|point| point[1] != layout.crest[0][1])
        {
            return None;
        }
        let shapes = bundle
            .h5
            .compound_strings("Geometry/Structures/Attributes", &["Weir Shape"])
            .ok()?;
        if shapes.get(layout.structure)?.first()?.as_str() != "Broad Crested" {
            return None;
        }
        // Mesh overflow can run with inactive weir settings. A first-row equation report
        // needs a usable equation, so those plans keep their mesh overflow report.
        Self::read(bundle, area, layout).ok()
    }

    pub(crate) fn read(
        bundle: &Bundle,
        area: &FlowArea,
        layout: &SameMeshLayout,
    ) -> Result<Self, String> {
        if bundle.summary.units_system != "US Customary" {
            return Err(format!(
                "{}: weir equation routing requires US customary units",
                layout.name
            ));
        }
        let [face] = layout.faces.as_slice() else {
            return Err(format!(
                "{}: weir equation needs one connection face",
                layout.name
            ));
        };
        let [start, crest] = layout.crest[0];
        let end = layout.crest[layout.crest.len() - 1][0];
        let coefficient = bundle
            .h5
            .compound_f32("Geometry/Structures/Attributes", "Weir Coef")?
            .get(layout.structure)
            .copied()
            .filter(|c| c.is_finite() && *c > 0.0)
            .ok_or_else(|| format!("{}: invalid weir coefficient", layout.name))?;
        if start >= end || layout.crest.iter().any(|point| point[1] != crest) {
            return Err(format!(
                "{}: weir equation needs a level crest span",
                layout.name
            ));
        }
        let cells = [layout.headwater_cells[0], layout.tailwater_cells[0]];
        if cells
            .iter()
            .any(|&cell| area.mesh.cells[cell].minimum_elevation > crest)
        {
            return Err(format!("{}: weir crest lies below its cells", layout.name));
        }
        let submergence_exponent = bundle
            .summary
            .plan_parameters
            .get("1D-2D Weir Flow Submergence Decay Exponent")
            .and_then(fast_unsteady_bundle::hdf::Value::as_f64)
            .filter(|value| (1.0..=3.0).contains(value))
            .ok_or_else(|| format!("{}: invalid weir submergence exponent", layout.name))?
            as f32;
        Ok(Self {
            face: *face,
            cells,
            first_cell_is_headwater: area.mesh.faces[*face].cells[0] == cells[0],
            crest,
            stations: [start, end],
            coefficient,
            coefficient_times_width: coefficient * (end - start),
            submergence_exponent,
        })
    }

    fn discharge(&self, [head, tail]: [f32; 2]) -> f32 {
        let high = head.max(tail) - self.crest;
        if high <= 0.0 || head == tail {
            return 0.0;
        }
        let low = (head.min(tail) - self.crest).max(0.0);
        let reduced =
            crate::native_pow::pow32(broad_crest_factor(low / high), self.submergence_exponent);
        let magnitude =
            (self.coefficient_times_width * crate::native_pow::pow32(high, 1.5)) * reduced;
        if head < tail { -magnitude } else { magnitude }
    }

    pub(crate) fn culvert_start_flow(&self, hour: f32, stage: &[f64]) -> Option<f32> {
        (hour == 0.0).then(|| self.discharge(self.cells.map(|cell| stage[cell] as f32)))
    }

    pub(crate) fn transfer(&self, stage: &[f64]) -> Transfer {
        let flow = self.discharge(self.cells.map(|cell| stage[cell] as f32));
        let reverse = flow < 0.0;
        Transfer {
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
            discharge: f64::from(flow.abs()),
            slope: 0.0,
            mode: TransferMode::ReplaceFace,
        }
    }

    pub(crate) fn velocity_section(&self, stage: &[f64]) -> (usize, f64) {
        let [head, tail] = self.cells.map(|cell| stage[cell] as f32);
        let high = (head.max(tail) - self.crest).max(0.0);
        let width = self.stations[1] - self.stations[0];
        (self.face, f64::from(width * high))
    }

    pub(crate) fn sample(&self, stage: &[f64], discharge: f32) -> [f32; 9] {
        let [a, b] = self.cells.map(|cell| stage[cell] as f32);
        let high = a.max(b) - self.crest;
        if discharge == 0.0 || high <= 0.0 {
            return crate::coupling::dry_weir_variables(
                discharge,
                fast_unsteady_bundle::ruleset::RuleSet::Hecras70,
            );
        }
        let low = (a.min(b) - self.crest).max(0.0);
        let [start, end] = self.stations;
        let width = end - start;
        [
            discharge,
            start,
            end,
            width,
            high - low,
            high,
            width * high,
            self.coefficient,
            low / high,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::EquationOverflow;

    #[test]
    fn the_culvert_start_row_has_signed_weir_flow() {
        let weir = EquationOverflow {
            face: 0,
            cells: [0, 1],
            first_cell_is_headwater: false,
            crest: 100.0,
            stations: [0.0, 4.0],
            coefficient: 3.0,
            coefficient_times_width: 12.0,
            submergence_exponent: 3.0,
        };

        assert_eq!(weir.culvert_start_flow(0.0, &[104.0, 100.0]), Some(96.0));
        assert_eq!(weir.culvert_start_flow(0.0, &[100.0, 104.0]), Some(-96.0));
        assert_eq!(weir.culvert_start_flow(0.0, &[100.0, 100.0]), Some(0.0));
        assert_eq!(weir.culvert_start_flow(0.01, &[104.0, 100.0]), None);
    }

    #[test]
    fn a_level_crest_uses_the_submergence_chart_in_either_direction() {
        let mut weir = EquationOverflow {
            face: 0,
            cells: [0, 1],
            first_cell_is_headwater: true,
            crest: 0.0,
            stations: [0.0, 4.0],
            coefficient: 3.0,
            coefficient_times_width: 12.0,
            submergence_exponent: 1.0,
        };
        let free = weir.discharge([4.0, 0.0]);
        assert_eq!(free, 96.0);
        assert_eq!(weir.discharge([4.0, 3.6]), free * 0.93);
        assert_eq!(weir.discharge([3.6, 4.0]), -free * 0.93);
        assert_eq!(weir.discharge([4.0, 4.0]), 0.0);
        assert_eq!(weir.discharge([0.0, -1.0]), 0.0);
        weir.submergence_exponent = 3.0;
        let drowned = weir.discharge([4.0, 3.6]);
        assert!((drowned - free * 0.93_f32.powi(3)).abs() < 0.00001);
    }
}
