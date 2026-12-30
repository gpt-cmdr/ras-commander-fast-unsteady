//! Output rows of a resident diffusion-wave run, recorded beside the solver.
//!
//! A row needs the accepted state, the state its step started from and the boundary forcing of
//! that step. The first two come over on the copy stream of the device
//! ([`fast_unsteady_gpu_dw_cuda::io_ring`]); the forcing is rebuilt here, on the writer thread, by
//! the calls the synchronous path makes ([`super::vram_dw::rebuild_step_forcing`]), and the row
//! goes through [`super::vram_dw::record_output_row`] like every other. The summary extremes are
//! not sampled at these rows: the device envelopes fold in every step.

use super::vram_dw::{
    HilbertOrder, RowMemo, RowStart, VramSession, rebuild_step_forcing, record_output_row,
};
use super::{AreaOutput, Model};
use crate::boundary::BoundaryKind;
use crate::dw::Step;
use crate::forcing::FaceForcing;
use crate::row_writer::RowWriter;
use fast_unsteady_gpu_dw_cuda::{IO_SLOTS, IoRing, IoRow};
use std::sync::Arc;
use std::thread::Scope;

/// What the last step of a row was taken with.
pub(super) struct RowStep<'r> {
    /// Stored stages of the imposed-flow lines and their faces before the step.
    pub(super) line_stages: &'r [Option<f32>],
    pub(super) face_stages: &'r [f32],
    /// Seconds after the start at the end of the step.
    pub(super) time: f64,
    pub(super) seconds: f64,
    /// Gross rain depth of every cell so far, ft.
    pub(super) rain_total: Option<&'r [f64]>,
    /// Courant maxima refer to the whole interval even after a redo.
    pub(super) courant: Option<(f32, i32)>,
    pub(super) withdrawal: Option<&'r [f64]>,
}

struct Job {
    ticket: u64,
    line_stages: Vec<Option<f32>>,
    /// Empty without imposed-flow lines: the stored stages never change then.
    face_stages: Vec<f32>,
    time: f64,
    seconds: f64,
    rain_total: Option<Vec<f64>>,
    base: bool,
    dss: bool,
    courant: Option<(f32, i32)>,
    withdrawal: Option<Vec<f64>>,
}

/// The writer thread's own part of the run, handed back at the end.
pub(super) struct RowState<'a> {
    pub(super) output: AreaOutput,
    pub(super) forcing: FaceForcing<'a>,
    /// The state of the last row.
    pub(super) state: Step,
}

/// The rules every row after the first is written by.
#[derive(Clone, Copy)]
pub(super) struct RowRules<'a> {
    pub(super) start: RowStart<'a>,
    pub(super) boundary_flows_at_start: bool,
}

pub(super) struct RowStream<'scope, 'a> {
    ring: Arc<IoRing>,
    writer: RowWriter<'scope, Job, RowState<'a>>,
    imposed_flow: bool,
}

impl<'scope, 'a: 'scope> RowStream<'scope, 'a> {
    /// Record every later row of `rows` on a thread of its own, through `ring`.
    pub(super) fn start<'env>(
        scope: &'scope Scope<'scope, 'env>,
        model: &'a Model,
        session: &VramSession,
        ring: IoRing,
        rows: RowState<'a>,
        rules: RowRules<'a>,
    ) -> Self {
        let area = &model.geometry.areas[0];
        let ring = Arc::new(ring);
        let source = ring.clone();
        let layout = session.snapshot_layout();
        let order = session.hilbert_order();
        let theta = model.areas[0].step.theta;
        let precipitation = model.precipitation_group;
        let beds = crate::cell_beds::CellBeds::of(&area.mesh);
        let mut previous = vec![0.0; area.mesh.physical_cell_count];
        let mut face_stages: Vec<f32> = area
            .mesh
            .faces
            .iter()
            .map(|face| face.minimum_elevation)
            .collect();
        let mut memo = RowMemo::default();
        let writer = RowWriter::start(
            scope,
            IO_SLOTS,
            rows,
            move |rows: &mut RowState<'a>, mut job: Job| {
                let RowState {
                    output,
                    forcing,
                    state,
                } = rows;
                unpack(
                    &source.wait(job.ticket)?,
                    layout,
                    order.as_deref(),
                    state,
                    &mut previous,
                )?;
                if !job.face_stages.is_empty() {
                    std::mem::swap(&mut face_stages, &mut job.face_stages);
                }
                rebuild_step_forcing(
                    None,
                    forcing,
                    &previous,
                    &job.line_stages,
                    &face_stages,
                    job.time,
                    None,
                    job.seconds,
                    theta * job.seconds,
                    job.withdrawal.as_deref(),
                )?;
                record_output_row(
                    area,
                    &beds,
                    forcing,
                    state,
                    None,
                    job.rain_total.as_deref(),
                    precipitation,
                    rules.start,
                    false,
                    rules.boundary_flows_at_start,
                    job.seconds,
                    None,
                    Default::default(),
                    None,
                    output,
                    job.base,
                    job.dss,
                    &mut memo,
                )?;
                if let Some(courant) = job.courant {
                    output
                        .computations
                        .last_mut()
                        .expect("queued base row")
                        .courant = Some(courant);
                }
                Ok(())
            },
        );
        fast_unsteady_gpu_dw_cuda::record_async_session();
        Self {
            ring,
            writer,
            imposed_flow: model.boundaries[0]
                .iter()
                .any(|line| matches!(line.kind, BoundaryKind::Flow { .. })),
        }
    }

    /// Queue the row of the step just accepted. It waits only for a free buffer.
    pub(super) fn queue(
        &mut self,
        session: &mut VramSession,
        step: RowStep<'_>,
        base: bool,
        dss: bool,
    ) -> Result<(), String> {
        self.writer.reserve()?;
        let ticket = session.snapshot(&self.ring)?;
        self.writer.queue(Job {
            ticket,
            line_stages: step.line_stages.to_vec(),
            face_stages: if self.imposed_flow {
                step.face_stages.to_vec()
            } else {
                Vec::new()
            },
            time: step.time,
            seconds: step.seconds,
            rain_total: step.rain_total.map(<[f64]>::to_vec),
            courant: step.courant,
            withdrawal: step.withdrawal.map(<[f64]>::to_vec),
            base,
            dss,
        })
    }

    /// Wait for the last row.
    pub(super) fn finish(self) -> Result<RowState<'a>, String> {
        self.writer.finish()
    }
}

/// Bring a device row into host order.
fn unpack(
    row: &IoRow<'_>,
    layout: fast_unsteady_gpu_dw_cuda::DwSnapshotLayout,
    order: Option<&HilbertOrder>,
    state: &mut Step,
    previous: &mut [f64],
) -> Result<(), String> {
    let [stage, start, discharge] = layout.fields(row)?;
    if state.stage.len() != stage.len()
        || previous.len() != start.len()
        || state.discharge.len() != discharge.len()
    {
        return Err("a device row disagrees with the mesh".into());
    }
    match order {
        None => {
            state.stage.copy_from_slice(stage);
            previous.copy_from_slice(start);
            state.discharge.copy_from_slice(discharge);
        }
        Some(order) => {
            order.cells_to_host(stage, &mut state.stage);
            order.cells_to_host(start, previous);
            order.faces_to_host(discharge, &mut state.discharge);
        }
    }
    Ok(())
}
