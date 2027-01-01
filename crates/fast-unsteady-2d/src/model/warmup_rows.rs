//! The Base Output rows of the combined 1D-2D warm-up steps (`HDF Write Warmup = True`).
//!
//! With the flag on and `1D-2D Number of Warmup Steps` = n above zero, HEC-RAS 7.0.2 puts n rows
//! in front of every Base Output time series, at `-n dt, ..., -dt`. Row k is the state after k
//! combined steps, so row 0 is the state the area warm-up left, and the last combined step gives
//! the ordinary first row at time zero. The rows after them, the summary output and the DSS
//! blocks are those of the same plan with the flag off (BaldEagleDamBrk p18, 20 steps).
//!
//! An area without a connection takes the combined steps too: a Chippewa_2D plan with four steps
//! moves by about 0.0005 ft in each of them, on both equation sets, with the flag on or off.

use super::{
    AreaOutput, AreaRun, Model, Output, StartRow, add_base_computations, add_boundary_lines,
};
use crate::reference_output;
use fast_unsteady_results::ResultsTree;
use fast_unsteady_results::twod::{
    AreaIterations, AreaSeries, BlockRows, MeshLinkSample, PoolResult, PoolSample, add_iterations,
    add_mesh_link, add_pool_connection, add_same_mesh_connection, prepend_base_rows, warmup_days,
    warmup_series,
};

/// The warm-up rows of a run: one entry per area, and per row its connection samples.
#[derive(Debug, Default)]
pub struct WarmupRows {
    pub areas: Vec<AreaOutput>,
    /// Per row, every two-mesh link in model order.
    pub mesh_links: Vec<Vec<MeshLinkSample>>,
    /// Per row, every same-mesh connection in area order.
    pub same_mesh: Vec<Vec<MeshLinkSample>>,
    /// Per row, the storage connection.
    pub pool: Vec<PoolSample>,
}

impl WarmupRows {
    /// The rows of the areas' recorders, taken in area order; `None` when no area has one.
    pub(crate) fn collect(
        recorders: impl Iterator<Item = Option<Recorder>>,
        mesh_links: Vec<Vec<MeshLinkSample>>,
    ) -> Option<Self> {
        let mut out = Self {
            mesh_links,
            ..Self::default()
        };
        for recorder in recorders {
            let recorder = recorder?;
            out.areas.push(recorder.output);
            // Same-mesh connections are numbered over all areas in one row.
            if out.same_mesh.is_empty() {
                out.same_mesh = recorder.same_mesh;
            } else {
                for (row, more) in out.same_mesh.iter_mut().zip(recorder.same_mesh) {
                    row.extend(more);
                }
            }
            if out.pool.is_empty() {
                out.pool = recorder.pool;
            }
        }
        (!out.areas.is_empty()).then_some(out)
    }
}

/// The rows one area records during its combined warm-up.
#[derive(Debug)]
pub(crate) struct Recorder {
    pub(crate) output: AreaOutput,
    pub(crate) same_mesh: Vec<Vec<MeshLinkSample>>,
    pub(crate) pool: Vec<PoolSample>,
}

impl Recorder {
    pub(crate) fn rows(&self) -> usize {
        self.output.computations.len()
    }
}

/// A connection row of a warm-up step that moved `fraction` of the connection's flow. The
/// segments and the structure total report the part that moved; the gate, culvert and weir
/// columns report the full equation flow, as native does.
pub(crate) fn ramped(mut sample: MeshLinkSample, fraction: f32) -> MeshLinkSample {
    if fraction != 1.0 {
        sample.structure[0] *= fraction;
        for flow in &mut sample.segment_flows {
            *flow *= fraction;
        }
    }
    sample
}

impl AreaRun<'_> {
    /// Book the reference line volumes of a combined warm-up step of `seconds`.
    pub(crate) fn book_warmup_volume(&mut self, seconds: f64) {
        let Some(locations) = self.reference else {
            return;
        };
        let warm = self.warmup.as_mut().map(|rows| &mut rows.output);
        for output in std::iter::once(&mut self.output).chain(warm) {
            if let Some(samples) = &mut output.reference {
                samples.advance(locations, &self.state.discharge, seconds);
            }
        }
    }

    /// Record the present state as the next warm-up row, when the run writes them. `ramp_seconds`
    /// is the area's initial-conditions ramp.
    pub(crate) fn record_warmup_row(
        &mut self,
        ramp_seconds: i64,
        pool: Option<PoolSample>,
    ) -> Result<(), String> {
        let Some(mut recorder) = self.warmup.take() else {
            return Ok(());
        };
        let first = recorder.rows() == 0;
        std::mem::swap(&mut self.output, &mut recorder.output);
        // The first row stands where a plan without combined steps starts, and reports its flow
        // lines by that plan's rule.
        let kept = (self.start_row, self.boundary_flows_at_start);
        if first {
            self.start_row = StartRow::of_run(0, ramp_seconds, false, false);
            self.boundary_flows_at_start = false;
        }
        let recorded = self.record(true, true);
        let iteration = self.diagnostics();
        self.output.iterations.push(iteration);
        (self.start_row, self.boundary_flows_at_start) = kept;
        std::mem::swap(&mut self.output, &mut recorder.output);
        recorded?;
        if !self.same_mesh.is_empty() {
            recorder.same_mesh.push(self.same_mesh_samples(0.0)?);
        }
        recorder.pool.extend(pool);
        self.warmup = Some(recorder);
        Ok(())
    }
}

impl Model {
    /// Why this plan's warm-up rows cannot be written, or `None` when they can. Each named form
    /// has no native result with warm-up rows to compare.
    pub(crate) fn warmup_rows_blocker(&self) -> Option<&'static str> {
        [
            (self.native_courant.is_some(), "Courant-controlled steps"),
            (
                self.areas
                    .iter()
                    .any(|area| area.warm_step_seconds != self.base_step_seconds() as f64),
                "a warm-up step shorter than the computation step",
            ),
            (
                self.precipitation.is_some() || self.precipitation_group,
                "precipitation",
            ),
            (self.restart.is_some(), "a restart file"),
            (self.prior.is_some(), "a prior water surface start"),
            (!self.bridges.is_empty() || self.bridge_trial, "2D bridges"),
            (self.calibration.is_some(), "calibration regions"),
            (
                self.mesh_links
                    .iter()
                    .any(|link| link.breach_identity().is_some())
                    || self
                        .same_mesh_links
                        .iter()
                        .any(|link| link.breach_identity().is_some()),
                "a breach on a connection between or within 2D areas",
            ),
            (
                self.internal_lines.iter().any(|lines| !lines.is_empty()),
                "a flow line inside the mesh",
            ),
        ]
        .into_iter()
        .find_map(|(present, what)| present.then_some(what))
    }

    /// The recorder of area `i`, when this run writes its warm-up rows.
    pub(crate) fn warmup_recorder(&self, i: usize, main: &mut AreaOutput) -> Option<Recorder> {
        if !self.write_warmup {
            return None;
        }
        let mesh = &self.geometry.areas[i].mesh;
        let mut output = AreaOutput::new(mesh, &self.boundaries[i], self.plan_warmup_count, false);
        if main.slim() {
            output.sink.clone_from(&main.sink);
            main.preceding_rows = self.plan_warmup_count;
        } else {
            main.in_memory = true;
            output.in_memory = true;
        }
        output.reference = self
            .reference_locations
            .get(i)
            .filter(|area| !area.is_empty())
            .map(|locations| {
                let level = locations.initial_elevation.or(self.initial_elevations[i]);
                let start = self.reference_start_before_steps(level);
                reference_output::Samples::new(locations, mesh, start)
            });
        Some(Recorder {
            output,
            same_mesh: Vec::new(),
            pool: Vec::new(),
        })
    }

    /// Put the warm-up rows of `output` in front of the Base Output series of `tree`, which
    /// holds the rows from time zero on. Nothing changes in a run without them.
    pub(crate) fn prepend_warmup_rows(
        &self,
        tree: &mut ResultsTree,
        output: &Output,
    ) -> Result<(), String> {
        let count = self.plan_warmup_count;
        let Some(rows) = &output.warmup else {
            return if self.write_warmup {
                Err("HDF Write Warmup: this run recorded no warm-up rows".into())
            } else {
                Ok(())
            };
        };
        if rows.areas.iter().any(|a| a.computations.len() != count) {
            return Err(format!(
                "HDF Write Warmup: an area recorded other than {count} warm-up rows"
            ));
        }
        let warm = self.warmup_tree(output, rows)?;
        prepend_base_rows(tree, warm, count)
    }

    /// The Base Output series of the warm-up rows alone. Its other blocks and its summary are
    /// not used.
    fn warmup_tree(&self, output: &Output, rows: &WarmupRows) -> Result<ResultsTree, String> {
        let count = self.plan_warmup_count;
        let step = self.base_step_seconds();
        let areas: Vec<_> = self
            .geometry
            .areas
            .iter()
            .zip(&rows.areas)
            .map(|(area, values)| AreaSeries {
                name: &area.name,
                cell_count: values.cell_count,
                face_count: values.face_count,
                water_surface: values.series(super::BaseSeries::WaterSurface),
                face_velocity: values.series(super::BaseSeries::FaceVelocity),
            })
            .collect();
        let times: Vec<_> = (1..=count as i64)
            .rev()
            .map(|k| self.start - k * step)
            .collect();
        let mut tree = warmup_series(
            &times,
            &warmup_days(count, step),
            &vec![step as f32; count],
            &areas,
        )?;
        if !self.reference_locations.is_empty() {
            reference_output::write(
                &mut tree,
                &self.geometry,
                &self.reference_locations,
                &rows.areas,
                count,
                count,
                None,
            )?;
        }
        for (area, values) in areas.iter().zip(&rows.areas) {
            add_base_computations(&mut tree, area.name, &values.computations);
            add_boundary_lines(&mut tree, area.name, &values.boundaries)?;
            self.add_area_base_series(&mut tree, area.name, values, count)?;
        }
        let iterations: Vec<_> = areas
            .iter()
            .zip(&rows.areas)
            .map(|(area, values)| AreaIterations {
                name: area.name,
                steps: &values.iterations,
            })
            .collect();
        add_iterations(&mut tree, &iterations, 1, 1)?;
        let every = BlockRows::Stride([1, 1, 1]);
        if let Some(pool) = &output.pool_results {
            let warm = PoolResult {
                geometry: pool.geometry.clone(),
                samples: rows.pool.clone(),
                volume: pool.volume.clone(),
                extremes: pool.extremes,
            };
            add_pool_connection(&mut tree, &warm, &every, self.start)?;
        }
        for (k, link) in self.mesh_links.iter().enumerate() {
            let samples: Vec<_> = rows.mesh_links.iter().map(|row| row[k].clone()).collect();
            let geometry = link.connection.output_geometry(None)?;
            add_mesh_link(&mut tree, &geometry, &samples, &every, self.start)?;
        }
        let mut ordered: Vec<_> = self.same_mesh_links.iter().collect();
        ordered.sort_by_key(|link| link.layout.area);
        for (k, link) in ordered.into_iter().enumerate() {
            let samples: Vec<_> = rows.same_mesh.iter().map(|row| row[k].clone()).collect();
            add_same_mesh_connection(
                &mut tree,
                &self.geometry.areas[link.layout.area].name,
                &link.output_geometry(),
                &samples,
                &every,
                self.start,
            )?;
        }
        Ok(tree)
    }
}
