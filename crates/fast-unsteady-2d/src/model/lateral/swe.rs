//! Fixed-step finite-difference river and SWE-ELM lateral coupling.

use super::LateralCoupledModel;
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use super::results::LateralSeries;
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use super::{LateralCoupledOutput, Output};
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use crate::additional_outputs::AdditionalOutputs;
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use crate::model::AreaOutput;
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use crate::model::exchange::{
    CouplingIterations, face_transfers, sample_tailwater, structure_transfer,
};
use crate::swe_elm::model::fixed_step_controls;
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use crate::swe_elm::model::{VolumeTally, record, record_summary_at, total_storage};
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use crate::swe_elm::step::SweElm;
use fast_unsteady_bundle::Bundle;
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use fast_unsteady_fd1d::{
    Refusal, engine::Engine, lateral_mesh::MeshPipe, report::CoupledAreaVolumes,
};
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use fast_unsteady_linalg::LinearSolver;
#[cfg(any(feature = "faer", feature = "mkl-link"))]
use fast_unsteady_results::time::axis_within;
use std::collections::BTreeSet;

impl LateralCoupledModel {
    pub(crate) fn read_swe(bundle: &Bundle) -> Result<Self, String> {
        let model = Self::read_equation(bundle, "SWE-ELM", false)?;
        if model.mesh.geometry.areas.len() != 1 || model.river.pool_count() != 0 {
            return Err("coupled SWE-ELM requires one 2D area and no storage areas".into());
        }
        fixed_step_controls(bundle, &model.mesh)?;
        if model.mesh.areas[0].warm_seconds != 0 || !model.river.supports_mesh_retries() {
            return Err(
                "coupled SWE-ELM requires a plain reach and no separate mesh warm-up".into(),
            );
        }
        let span = model.mesh.end - model.mesh.start;
        if span % model.mesh.output_seconds != 0 || span % model.hydrograph_seconds != 0 {
            return Err("coupled SWE-ELM output intervals must divide the simulation span".into());
        }
        let velocity = bundle
            .h5
            .compound_number("Geometry/Structures/Attributes", "Use Velocity into 2D")?;
        if velocity.len() != model.river.mesh_laterals.len()
            || velocity.iter().any(|&value| value != 0.0)
        {
            return Err("coupled SWE-ELM supports lateral crests without velocity transfer".into());
        }
        let mut used = BTreeSet::new();
        for link in &model.receivers {
            let faces: BTreeSet<_> = link.iter().map(|&(face, _)| face).collect();
            if faces.iter().any(|&face| !used.insert(face)) {
                return Err("coupled SWE-ELM lateral structures share a perimeter face".into());
            }
        }
        Ok(model)
    }

    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    pub(crate) fn run_swe(
        &self,
        bundle: &Bundle,
        make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
        threads: usize,
    ) -> Result<LateralCoupledOutput, String> {
        crate::volume_balance::refuse("a plan that couples a 2D area to a 1D reach")?;
        let model = &self.mesh;
        let area = &model.geometry.areas[0];
        let mesh = &area.mesh;
        let boundaries = &model.boundaries[0];
        let controls = fixed_step_controls(bundle, model)?;
        let times = axis_within(model.start, model.end, model.output_seconds)?;
        let mut swe = SweElm::new(
            &bundle.h5,
            area,
            boundaries,
            make_solver(false),
            make_solver(true),
        )?;
        swe.theta = model.areas[0].step.theta;
        swe.set_workers(crate::model::worker_pool(threads)?);
        let mut output = AreaOutput::new(mesh, boundaries, times.len(), true);
        let mut diagnostic = Default::default();
        let mut velocity_started = vec![false; mesh.faces.len()];
        let mut computation_times = Vec::with_capacity(self.river.steps + 1);
        let mut transfers = Vec::with_capacity(times.len());
        let mut coupling_retries = Vec::with_capacity(self.river.steps);
        let mut series: Vec<_> = self
            .lateral_maps
            .iter()
            .map(|_| LateralSeries::default())
            .collect();
        let mut flow_by_piece: Vec<_> = self
            .receivers
            .iter()
            .map(|link| vec![0.0; link.len()])
            .collect();
        let mut tailwater: Vec<_> = self
            .receivers
            .iter()
            .map(|link| vec![None; link.len()])
            .collect();
        let mut checked_flows = flow_by_piece.clone();
        let mut initial_tailwater = tailwater.clone();
        let mut checked_tailwater = tailwater.clone();
        let mut previous_residual = vec![0.0; self.receivers.len()];
        let mut relaxed = vec![false; self.receivers.len()];
        let mut face_flows = Vec::new();
        let mut face_totals = Vec::new();
        let mut start_stage = Vec::new();
        let mut volume = VolumeTally::default();
        let mut internal_outflow_ft3 = 0.0;
        let mut wetted = Vec::new();
        let perimeter: Vec<_> = self
            .receivers
            .iter()
            .flatten()
            .map(|&(face, _)| face)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut record_links = |sections: [&[f32]; 2],
                                start: &[f64],
                                checked: (&[f64], &[bool]),
                                flows: &[Vec<f32>],
                                cadence| {
            for (i, (((series, map), weir), transfers)) in series
                .iter_mut()
                .zip(&self.lateral_maps)
                .zip(&self.river.mesh_laterals)
                .zip(flows)
                .enumerate()
            {
                let stages = if checked.0.is_empty() || !checked.1[i] {
                    start
                } else {
                    checked.0
                };
                series.record(
                    map,
                    weir,
                    sections,
                    (mesh, stages, &self.receivers[i]),
                    (transfers, None, None, MeshPipe::default()),
                    cadence,
                );
            }
        };
        let fd_output = Engine::new(&self.river)
            .run_with_mesh(|river, clock| {
                if clock.main_step == Some(1) {
                    volume.start = total_storage(area, &swe.state().stage);
                    output.iterations.push(diagnostic);
                    record_summary_at(
                        output.summary.as_mut().expect("requested SWE-ELM summary"),
                        area,
                        &swe,
                        0.0,
                        diagnostic,
                        &mut velocity_started,
                    );
                    record(
                        &mut output,
                        area,
                        &swe,
                        AdditionalOutputs::default(),
                        controls.seconds as f32,
                        true,
                        true,
                        true,
                        None,
                        Default::default(),
                    );
                    output.stream_slim(&area.name).map_err(Refusal::invalid)?;
                    computation_times.push(model.start);
                    transfers.push(flow_by_piece.clone());
                    let sections = if self.river.params.warmup_steps == 0 {
                        [&river.zold[..], &river.qold[..]]
                    } else {
                        [&river.asm.z[..], &river.asm.q[..]]
                    };
                    record_links(
                        sections,
                        &swe.state().stage,
                        (&[], &[]),
                        &flow_by_piece,
                        [true; 3],
                    );
                }
                start_stage.clone_from(&swe.state().stage);
                sample_tailwater(mesh, &self.receivers, &start_stage, &mut tailwater);
                let elapsed = clock
                    .main_step
                    .map_or(0, |step| step as i64 * model.base_step_seconds());
                let seconds = f64::from(clock.seconds);
                let trial_controls = crate::swe_elm::step::StepControls {
                    seconds,
                    ..controls
                };
                let maximum = if clock.main_step.is_some() {
                    self.iterations.maximum
                } else {
                    0
                };
                let checkpoint = (maximum > 0).then(|| {
                    initial_tailwater.clone_from_slice(&tailwater);
                    previous_residual.fill(0.0);
                    (
                        swe.checkpoint(),
                        river.zold.clone(),
                        river.zd.clone(),
                        river.qold.clone(),
                    )
                });
                let mut retries = 0;
                relaxed.fill(false);
                let iteration = loop {
                    let iteration =
                        river.step_with_mesh_tailwater(clock, &tailwater, &mut flow_by_piece)?;
                    face_transfers(
                        &self.receivers,
                        &flow_by_piece,
                        &mut face_totals,
                        &mut face_flows,
                    );
                    diagnostic = swe
                        .step_coupled(
                            elapsed as f64,
                            None,
                            trial_controls,
                            &face_flows,
                            &perimeter,
                        )
                        .map_err(Refusal::invalid)?
                        .diagnostic;
                    let Some((swe_start, stage, exact_stage, discharge)) = &checkpoint else {
                        break iteration;
                    };
                    if retries == maximum {
                        break iteration;
                    }
                    sample_tailwater(
                        mesh,
                        &self.receivers,
                        &swe.state().stage,
                        &mut checked_tailwater,
                    );
                    self.check_transfers(river, &checked_tailwater, &mut checked_flows);
                    let mut retry = false;
                    for (i, (prior, checked)) in
                        flow_by_piece.iter().zip(&checked_flows).enumerate()
                    {
                        if let Some(residual) = self.iterations.flow_error(prior, checked) {
                            let weights = CouplingIterations::weights(
                                retries,
                                residual,
                                previous_residual[i],
                            );
                            CouplingIterations::relax(
                                &mut tailwater[i],
                                &checked_tailwater[i],
                                &initial_tailwater[i],
                                &self.receivers[i],
                                &mesh.cells,
                                weights,
                            );
                            previous_residual[i] = residual;
                            relaxed[i] = true;
                            retry = true;
                        }
                    }
                    if !retry {
                        break iteration;
                    }
                    river.discard_sweep(iteration);
                    river.zold.copy_from_slice(stage);
                    river.zd.copy_from_slice(exact_stage);
                    river.qold.copy_from_slice(discharge);
                    swe.restore(swe_start);
                    retries += 1;
                };
                for ((weir, link), tail) in self
                    .river
                    .mesh_laterals
                    .iter()
                    .zip(&self.receivers)
                    .zip(&tailwater)
                {
                    wetted.clear();
                    let mut total = 0.0f32;
                    let mut spans = Vec::<(usize, [f32; 2])>::new();
                    for ((piece, &(face, _)), &tail) in weir.pieces.iter().zip(link).zip(tail) {
                        for call in weir.weir_calls(piece, &river.asm.z, tail).calls {
                            let before = total;
                            total +=
                                (0.5 * (call.end - call.start)) * (call.head[0] + call.head[1]);
                            match spans.iter_mut().find(|entry| entry.0 == face) {
                                Some(entry) => entry.1[1] = total,
                                None => spans.push((face, [before, total])),
                            }
                        }
                    }
                    wetted.extend(spans.into_iter().filter_map(|(face, [before, after])| {
                        face_flows
                            .iter()
                            .any(|&(index, flow)| index == face && flow != 0.0)
                            .then_some((face, after - before))
                    }));
                    swe.record_lateral_velocities(&wetted);
                }
                if clock.main_step.is_some() {
                    let base = elapsed % model.output_seconds == 0;
                    let hydrograph = elapsed % self.hydrograph_seconds == 0;
                    let profile = elapsed % self.profile_seconds == 0;
                    if base || hydrograph || profile {
                        record_links(
                            [&river.asm.z, &river.asm.q],
                            &start_stage,
                            (&swe.state().stage, &relaxed),
                            &flow_by_piece,
                            [base, hydrograph, profile],
                        );
                    }
                    for (flows, weir) in flow_by_piece.iter().zip(&self.river.mesh_laterals) {
                        let transfer = structure_transfer(
                            weir.pieces.iter().map(|piece| piece.tailwater_points),
                            flows,
                        );
                        let transferred = f64::from(transfer) * seconds;
                        if transfer > 0.0 {
                            volume.internal_inflow += transferred;
                        } else {
                            internal_outflow_ft3 -= transferred;
                        }
                    }
                    volume.accept(area, boundaries, &swe, elapsed as f64, seconds);
                    coupling_retries.push(retries);
                    output.iterations.push(diagnostic);
                    record_summary_at(
                        output.summary.as_mut().expect("requested SWE-ELM summary"),
                        area,
                        &swe,
                        elapsed as f64,
                        diagnostic,
                        &mut velocity_started,
                    );
                    computation_times.push(model.start + elapsed);
                    if base || hydrograph {
                        record(
                            &mut output,
                            area,
                            &swe,
                            AdditionalOutputs::default(),
                            seconds as f32,
                            base,
                            hydrograph,
                            false,
                            None,
                            Default::default(),
                        );
                    }
                    if base {
                        output.stream_slim(&area.name).map_err(Refusal::invalid)?;
                        transfers.push(flow_by_piece.clone());
                    }
                }
                Ok(iteration)
            })
            .map_err(|err| err.to_string())?;
        let end_storage = total_storage(area, &swe.state().stage);
        let area_volumes = CoupledAreaVolumes {
            start: volume.start,
            end: end_storage,
            boundary_in: volume.inflow,
            boundary_out: volume.outflow,
        };
        let internal_inflow_ft3 = volume.internal_inflow;
        volume.outflow += internal_outflow_ft3;
        output.volume_accounting = volume.finish(end_storage);
        let mesh = Output {
            step_seconds: vec![model.base_step_seconds() as f32; times.len()],
            times,
            computation_times,
            storage_connection: Vec::new(),
            mesh_links: Vec::new(),
            mesh_link_steps: Vec::new(),
            same_mesh_steps: Vec::new(),
            pool_results: None,
            areas: vec![output],
            calibration_regions: None,
            warmup: None,
        };
        Ok(LateralCoupledOutput {
            river: fd_output,
            mesh,
            transfers,
            coupling_retries,
            lateral_series: series,
            breach_starts: Vec::new(),
            internal_inflow_ft3,
            internal_outflow_ft3,
            area_volumes,
        })
    }
}

#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the verified P7 plan HDF and its compiled sidecars"]
    fn a_dry_lateral_trial_replays_from_the_same_checkpoint() {
        let path = std::path::PathBuf::from(std::env::var_os("FAST_UNSTEADY_P7_PLAN").unwrap());
        let bundle = Bundle::open(&path, None).unwrap();
        let model = LateralCoupledModel::read_swe(&bundle).unwrap();
        let area = &model.mesh.geometry.areas[0];
        let controls = fixed_step_controls(&bundle, &model.mesh).unwrap();
        let mut mesh = SweElm::new(
            &bundle.h5,
            area,
            &model.mesh.boundaries[0],
            crate::dw::faer_solver(),
            crate::dw::faer_solver(),
        )
        .unwrap();
        let (face, cell) = model.receivers[0][0];
        let stage_start = mesh.state().stage[cell];
        assert_eq!(
            stage_start,
            f64::from(area.mesh.cells[cell].minimum_elevation)
        );

        let bits = |mesh: &SweElm<'_>| {
            mesh.state()
                .stage
                .iter()
                .chain(&mesh.state().normal_velocity)
                .chain(mesh.output_discharge())
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let start = bits(&mesh);
        let checkpoint = mesh.checkpoint();
        let elapsed = controls.seconds;
        let trial = |mesh: &mut SweElm<'_>| {
            mesh.step_coupled(elapsed, None, controls, &[(face, 2.0)], &[face])
                .unwrap()
        };
        let first = trial(&mut mesh);
        assert!(mesh.state().stage[cell] > stage_start);
        let after = bits(&mesh);
        mesh.restore(&checkpoint);
        assert_eq!(start, bits(&mesh));
        let retry = trial(&mut mesh);
        assert_eq!(first.pressure_solves, retry.pressure_solves);
        assert_eq!(after, bits(&mesh));
    }
}
