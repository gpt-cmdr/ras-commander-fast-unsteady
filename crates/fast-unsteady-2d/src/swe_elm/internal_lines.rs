//! Flow hydrographs on internal boundary-condition lines under SWE-ELM
//! ([`crate::boundary::INTERNAL_LINE_KEY`]).
//!
//! As on the diffusion-wave route, a line puts its flow, sampled at the step's end and ramped
//! through the area warm-up, into the cells it crosses as volume sources without momentum.

use crate::boundary::InternalLine;
use crate::model::{AreaOutput, internal_series};

/// The internal lines of the area with the flow each of their cells took in the last step.
pub(super) struct LineSources<'a> {
    pub(super) lines: &'a [InternalLine],
    /// ft³/s, line by line.
    pub(super) flows: Vec<f32>,
    /// ft³ of the last step per physical cell.
    pub(super) volumes: Vec<f64>,
}

/// What the first row reports, as for a flow line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StartFlow {
    Zero,
    Unramped,
}

impl<'a> LineSources<'a> {
    /// `None` for an area without internal lines; otherwise their series join the boundary
    /// lines of `output`, after the perimeter lines.
    pub(super) fn start(
        lines: &'a [InternalLine],
        cells: usize,
        output: &mut AreaOutput,
    ) -> Option<Self> {
        if lines.is_empty() {
            return None;
        }
        output.boundaries.extend(lines.iter().map(internal_series));
        Some(Self {
            lines,
            flows: Vec::new(),
            volumes: vec![0.0; cells],
        })
    }

    /// Fill the sources of the step of `seconds` that ends at `time`; returns their volume, ft³.
    pub(super) fn sample(&mut self, time: f64, weight: Option<f32>, seconds: f64) -> f64 {
        self.volumes.fill(0.0);
        self.flows.clear();
        let mut inflow = 0.0;
        for line in self.lines {
            for (cell, flow) in line.cells.iter().zip(line.cell_flows(time, weight)) {
                self.volumes[cell.cell] += f64::from(flow) * seconds;
                inflow += f64::from(flow);
                self.flows.push(flow);
            }
        }
        inflow * seconds
    }

    /// One row of every line: its cells' water surfaces, the lowest as the line stage, and the
    /// flow the cells took in the last step or, on the first row, `start`.
    pub(super) fn record(
        &self,
        output: &mut AreaOutput,
        stage: &[f64],
        start: Option<StartFlow>,
        base: bool,
        dss: bool,
    ) {
        let perimeter = output.boundaries.len() - self.lines.len();
        let mut taken = self.flows.iter().copied();
        for (line, series) in self.lines.iter().zip(&mut output.boundaries[perimeter..]) {
            let count = line.cells.len();
            let stages: Vec<f32> = line.cells.iter().map(|c| stage[c.cell] as f32).collect();
            let last: Vec<f32> = taken.by_ref().take(count).collect();
            let flows: Vec<f32> = match start {
                Some(StartFlow::Zero) => vec![0.0; count],
                Some(StartFlow::Unramped) => line.cell_flows(0.0, None).collect(),
                None => last,
            };
            let lowest = stages.iter().copied().fold(f32::INFINITY, f32::min);
            let total = crate::forcing::line_total(flows.iter().copied());
            for block in [
                base.then_some(&mut series.base),
                dss.then_some(&mut series.hydrograph),
            ]
            .into_iter()
            .flatten()
            {
                block.total.push([lowest, total]);
                block.stages.extend_from_slice(&stages);
                block.flows.extend_from_slice(&flows);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LineSources, StartFlow};
    use crate::boundary::{Hydrograph, InternalCell, InternalLine};
    use crate::model::{AreaOutput, internal_series};

    /// A line that rises from 5 to 65 cfs in an hour puts the flow of the step's end into its
    /// cells, and reports its cells' stages, the lowest as its own.
    #[test]
    fn a_line_is_a_volume_source_of_its_cells() {
        let line = InternalLine {
            name: "inflow".into(),
            series: Hydrograph::from_points(vec![0.0, 1.0], vec![5.0, 65.0]),
            cells: [(2, 0.25), (0, 0.75)]
                .map(|(cell, fraction)| InternalCell { cell, fraction })
                .to_vec(),
        };
        let lines = [line];
        let mut sources = LineSources {
            lines: &lines,
            flows: Vec::new(),
            volumes: vec![0.0; 3],
        };
        assert_eq!(sources.sample(1800.0, None, 2.0), 70.0);
        assert_eq!(sources.volumes, [52.5, 0.0, 17.5]);
        assert_eq!(sources.sample(0.0, Some(0.5), 2.0), 5.0);
        assert_eq!(sources.volumes, [3.75, 0.0, 1.25]);

        let area = crate::forcing::tests::two_cell_area();
        let mut output = AreaOutput::new(&area.mesh, &[], 3, false);
        output.boundaries.push(internal_series(&lines[0]));
        let stage = [101.0, 0.0, 100.0];
        sources.record(&mut output, &stage, Some(StartFlow::Zero), true, false);
        sources.record(&mut output, &stage, Some(StartFlow::Unramped), true, false);
        sources.record(&mut output, &stage, None, true, true);
        let base = &output.boundaries[0].base;
        assert_eq!(base.total, [[100.0, 0.0], [100.0, 5.0], [100.0, 2.5]]);
        assert_eq!(base.stages, [100.0, 101.0].repeat(3));
        assert_eq!(base.flows, [0.0, 0.0, 1.25, 3.75, 0.625, 1.875]);
        assert_eq!(output.boundaries[0].hydrograph.total, [[100.0, 2.5]]);
        assert!(LineSources::start(&[], 3, &mut output).is_none());
        assert_eq!(output.boundaries.len(), 1);
    }
}
