//! The output of a fixed-step SWE run whose state stays on the CUDA device.
//!
//! The device keeps the run's extremes and folds each accepted step into them, so the host reads
//! no state between output rows. An output row is copied to the host beside the following steps
//! ([`fast_unsteady_gpu_dw_cuda::io_ring`]) and recorded by a writer thread
//! ([`crate::row_writer`]) through the same code as every other row ([`super::model::record_row`]).
//! The values are those of the synchronous path bit for bit: the kernel applies the comparisons of
//! [`super::model::record_summary_at`] to the same binary32 values.

use super::boundary::PrescribedFace;
use super::model::{LineRules, RowOf, record_row};
use super::step::SweElm;
use crate::geometry::FlowArea;
use crate::model::{AreaOutput, Model};
use crate::row_writer::RowWriter;
use fast_unsteady_gpu_dw_cuda::{IO_SLOTS, IoRing, SweEnvelope, SweEnvelopeDetail};
use fast_unsteady_results::twod::{AreaSummary, Extremum};
use std::collections::HashMap;
use std::sync::Arc;
use std::thread::Scope;

/// What the writer needs beside the device copy of a row.
struct RowJob {
    ticket: u64,
    lines: Vec<(Option<f32>, Vec<PrescribedFace>)>,
    /// Discharge of the boundary-line faces.
    discharge: HashMap<usize, f64>,
    step_seconds: f32,
    base: bool,
    dss: bool,
}

struct Rows<'scope> {
    ring: Arc<IoRing>,
    writer: RowWriter<'scope, RowJob, AreaOutput>,
}

/// The device envelope and output rows of a run, from the step it was started at.
pub(super) struct ResidentRun<'scope> {
    envelope: SweEnvelope,
    rows: Option<Rows<'scope>>,
}

impl<'scope> ResidentRun<'scope> {
    /// Continue the envelope of `output` on the device and its rows on a writer thread. Without
    /// `rows` the run records no more of them. `None`, with a note, when the device or the host
    /// has no room for the buffers: the run then goes on synchronously.
    pub(super) fn start<'env: 'scope>(
        scope: &'scope Scope<'scope, 'env>,
        engine: &mut SweElm<'_>,
        model: &'env Model,
        output: &mut AreaOutput,
        velocity_started: &[bool],
        rows: bool,
    ) -> Result<Option<Self>, String> {
        let area = &model.geometry.areas[0];
        let summary = output.summary.as_ref().ok_or("missing area summary")?;
        // Before the first step every record but the largest stage is unset. The first step sets
        // the smallest stage whatever its value, as any stage is below infinity.
        let mut envelope = seed(summary, area, velocity_started, rows);
        if !rows {
            envelope.min_stage.fill(f32::INFINITY);
        }
        let ring = match engine
            .start_envelope(&mut envelope)
            .and_then(|()| rows.then(|| engine.output_ring()).transpose())
        {
            Ok(ring) => ring,
            Err(reason) => {
                eprintln!("[gpu-io] output stays synchronous: {reason}");
                return Ok(None);
            }
        };
        let rows = ring.map(|ring| {
            let ring = Arc::new(ring);
            let layout = engine.output_layout();
            let source = ring.clone();
            let rules = LineRules::later_rows(model);
            let mut recorded = AreaOutput::new(&area.mesh, &model.boundaries[0], 0, false);
            // The solver keeps recording rain while the ring owns stage and velocity.
            // Both advance distinct series in the original generation.
            recorded.sink.clone_from(&output.sink);
            swap_rows(output, &mut recorded);
            let writer = RowWriter::start(
                scope,
                IO_SLOTS,
                recorded,
                move |output: &mut AreaOutput, job: RowJob| {
                    let row = source.wait(job.ticket)?;
                    let (stage, velocity) = layout.fields(&row)?;
                    let lines: Vec<_> = job
                        .lines
                        .iter()
                        .map(|(stage, faces)| (*stage, faces.as_slice()))
                        .collect();
                    record_row(
                        output,
                        area,
                        RowOf {
                            stage,
                            velocity: velocity.iter().copied(),
                            lines: &lines,
                            discharge: |face| job.discharge[&face],
                        },
                        job.step_seconds,
                        job.base,
                        job.dss,
                        false,
                        None,
                        rules,
                    );
                    if job.base {
                        output.stream_slim(&area.name)?;
                    }
                    Ok(())
                },
            );
            Rows { ring, writer }
        });
        fast_unsteady_gpu_dw_cuda::record_async_session();
        Ok(Some(Self { envelope, rows }))
    }

    /// Record the accepted step ending `time` seconds after the start: its extremes, and its
    /// output row when one is due. Nothing here waits for the device.
    pub(super) fn accept(
        &mut self,
        engine: &mut SweElm<'_>,
        time: f64,
        step_seconds: f32,
        base: bool,
        dss: bool,
    ) -> Result<(), String> {
        engine.update_envelope(((time / 3600.0) as f32) / 24.0)?;
        let Some(rows) = self.rows.as_mut().filter(|_| base || dss) else {
            return Ok(());
        };
        rows.writer.reserve()?;
        let ticket = engine.queue_output(&rows.ring)?;
        let lines: Vec<_> = engine
            .boundary_samples()
            .map(|(stage, faces)| (stage, faces.to_vec()))
            .collect();
        let flow = engine.output_discharge();
        let discharge = lines
            .iter()
            .flat_map(|(_, faces)| faces)
            .map(|face| (face.index, flow[face.index]))
            .collect();
        rows.writer.queue(RowJob {
            ticket,
            lines,
            discharge,
            step_seconds,
            base,
            dss,
        })
    }

    /// Bring the extremes and the recorded rows back into `output`.
    pub(super) fn finish(
        mut self,
        engine: &mut SweElm<'_>,
        output: &mut AreaOutput,
    ) -> Result<(), String> {
        engine.read_envelope(&mut self.envelope)?;
        let summary = output.summary.as_mut().ok_or("missing area summary")?;
        store(&self.envelope, summary);
        if let Some(rows) = self.rows {
            let mut recorded = rows.writer.finish()?;
            swap_rows(output, &mut recorded);
        }
        Ok(())
    }
}

/// Exchange the series [`record_row`] appends to.
fn swap_rows(a: &mut AreaOutput, b: &mut AreaOutput) {
    use crate::model::BaseSeries;
    use std::mem::swap;
    for series in [BaseSeries::WaterSurface, BaseSeries::FaceVelocity] {
        let i = series as usize;
        swap(&mut a.streamed[i], &mut b.streamed[i]);
    }
    swap(&mut a.water_surface, &mut b.water_surface);
    swap(&mut a.face_velocity, &mut b.face_velocity);
    swap(&mut a.computations, &mut b.computations);
    swap(
        &mut a.hydrograph_computations,
        &mut b.hydrograph_computations,
    );
    swap(&mut a.boundaries, &mut b.boundaries);
}

/// The records of `summary` so far; the errors and smallest velocities only with `detail`.
pub(super) fn seed(
    summary: &AreaSummary,
    area: &FlowArea,
    velocity_started: &[bool],
    detail: bool,
) -> SweEnvelope {
    let cells = area.mesh.physical_cell_count;
    // Stages and velocities enter the summary as binary32 values.
    let value = |records: &[Extremum]| records.iter().map(|x| x.value as f32).collect();
    let days = |records: &[Extremum]| records.iter().map(|x| x.days).collect();
    SweEnvelope {
        max_stage: value(&summary.maximum_stage[..cells]),
        max_stage_days: days(&summary.maximum_stage[..cells]),
        min_stage: value(&summary.minimum_stage[..cells]),
        min_stage_days: days(&summary.minimum_stage[..cells]),
        max_velocity: value(&summary.maximum_velocity),
        max_velocity_days: days(&summary.maximum_velocity),
        velocity_started: velocity_started.iter().map(|&x| u8::from(x)).collect(),
        detail: detail.then(|| SweEnvelopeDetail {
            max_error: summary.maximum_error[..cells]
                .iter()
                .map(|x| x.value)
                .collect(),
            max_error_days: days(&summary.maximum_error[..cells]),
            min_velocity: value(&summary.minimum_velocity),
            min_velocity_days: days(&summary.minimum_velocity),
        }),
    }
}

pub(super) fn store(envelope: &SweEnvelope, summary: &mut AreaSummary) {
    fn put(records: &mut [Extremum], values: &[f32], days: &[f32]) {
        for (record, (&value, &days)) in records.iter_mut().zip(values.iter().zip(days)) {
            let value = f64::from(value);
            *record = Extremum { value, days };
        }
    }
    let e = envelope;
    put(&mut summary.maximum_stage, &e.max_stage, &e.max_stage_days);
    put(&mut summary.minimum_stage, &e.min_stage, &e.min_stage_days);
    put(
        &mut summary.maximum_velocity,
        &e.max_velocity,
        &e.max_velocity_days,
    );
    if let Some(d) = &e.detail {
        put(
            &mut summary.minimum_velocity,
            &d.min_velocity,
            &d.min_velocity_days,
        );
        let errors = d.max_error.iter().zip(&d.max_error_days);
        for (record, (&value, &days)) in summary.maximum_error.iter_mut().zip(errors) {
            *record = Extremum { value, days };
        }
    }
}
