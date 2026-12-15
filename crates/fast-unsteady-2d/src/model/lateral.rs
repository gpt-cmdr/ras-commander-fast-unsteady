//! Classic finite-difference reaches connected to one 2D mesh.

mod calibration;
pub(super) mod results;
mod swe;

use super::exchange::{
    CouplingIterations, LateralExchangeMap, face_transfers, sample_tailwater, structure_transfer,
};
use super::{Model, Output, VolumeTally};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::{Refusal, engine::Engine, model::Model as River};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::{time::axis, twod::DssIntervals};
use results::{LateralOutputMap, LateralSeries, wetted_weir_faces};

/// A single reach and mesh linked by broad-crested lateral structures.
#[derive(Debug)]
pub struct LateralCoupledModel {
    pub river: River,
    pub mesh: Model,
    receivers: Vec<Vec<(usize, usize)>>,
    iterations: CouplingIterations,
    hydrograph_seconds: i64,
    profile_seconds: i64,
    lateral_maps: Vec<LateralOutputMap>,
}

#[derive(Debug)]
pub struct LateralCoupledOutput {
    pub river: fast_unsteady_fd1d::engine::Output,
    pub mesh: Output,
    /// Base-output rows by structure and hydraulic crest piece, in cfs into the mesh.
    pub transfers: Vec<Vec<Vec<f32>>>,
    /// Additional coupling sweeps performed at each main computation step.
    pub coupling_retries: Vec<u32>,
    lateral_series: Vec<LateralSeries>,
    internal_inflow_ft3: f64,
    internal_outflow_ft3: f64,
    /// Starting and ending area storage and external boundary fluxes, in cubic feet.
    area_volumes: fast_unsteady_fd1d::report::CoupledAreaVolumes,
}

impl LateralCoupledModel {
    pub fn read(bundle: &Bundle) -> Result<Self, String> {
        Self::read_equation(bundle, "Diffusion Wave")
    }

    fn read_equation(bundle: &Bundle, equation: &str) -> Result<Self, String> {
        let mut river = River::from_coupled_bundle(bundle).map_err(|error| error.to_string())?;
        let mesh = Model::read_with_reach(bundle, true, equation)?;
        let iterations = CouplingIterations::read(bundle)?;
        for weir in &mut river.mesh_laterals {
            weir.whole_pieces = iterations.maximum > 0;
        }
        if mesh.geometry.areas.len() != 1
            || river.mesh_laterals.is_empty()
            || mesh.native_courant.is_some()
            || mesh.precipitation.is_some()
            || mesh.areas[0].step.theta != 1.0
            || river.params.theta != 1.0
            || river.params.warmup_dt_s != river.params.dt_s
        {
            return Err("lateral coupling requires one fixed-step mesh with theta 1".into());
        }
        if iterations.maximum > 0 && !river.supports_mesh_retries() {
            return Err("lateral coupling retries require a reach without bridges, inline structures or storage".into());
        }

        let area = &mesh.geometry.areas[0];
        let exchange_map = LateralExchangeMap::new(&area.mesh, &mesh.boundaries[0]);
        let mut receivers = Vec::with_capacity(river.mesh_laterals.len());
        let mut lateral_maps = Vec::with_capacity(river.mesh_laterals.len());
        for weir in &river.mesh_laterals {
            if weir.area != area.name {
                return Err(format!(
                    "{}: unknown receiving area {}",
                    weir.name, weir.area
                ));
            }
            receivers.push(exchange_map.receivers(
                &weir.name,
                weir.pieces.iter().map(|piece| piece.tailwater_points),
            )?);
            lateral_maps.push(LateralOutputMap::new(weir, exchange_map.edges())?);
        }
        let dss = DssIntervals::read(bundle, mesh.base_step_seconds)?;
        Ok(Self {
            river,
            mesh,
            receivers,
            iterations,
            hydrograph_seconds: dss.hydrograph_seconds,
            profile_seconds: dss.profile_seconds,
            lateral_maps,
        })
    }

    pub fn run(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
    ) -> Result<LateralCoupledOutput, String> {
        self.run_with_threads(make_solver, 1)
    }

    /// `run` with `threads` workers for the 2D cell and face loops. The result is the
    /// one-thread result bit for bit.
    pub fn run_with_threads(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
        threads: usize,
    ) -> Result<LateralCoupledOutput, String> {
        let model = &self.mesh;
        let times = axis(model.start, model.end, model.output_seconds)?;
        let workers = super::worker_pool(threads)?;
        let mut area = model.start_area(0, times.len(), make_solver(), true, workers, None)?;
        // As for a storage connection, the first DW solves use the reduced active domain seeded
        // by external boundary cells and every lateral receiving cell.
        let mesh = &area.geometry.mesh;
        let mut seeds: Vec<_> = model.boundaries[0]
            .iter()
            .flat_map(|line| line.faces.iter().map(|face| face.index))
            .filter_map(|face| mesh.boundary_cell(face).map(|(cell, _)| cell))
            .chain(self.receivers.iter().flatten().map(|&(_, cell)| cell))
            .collect();
        seeds.sort_unstable();
        seeds.dedup();
        area.engine.set_active_boundary_cells(seeds);
        let mut river = Engine::new(&self.river);
        let mut computation_times = Vec::with_capacity(self.river.steps + 1);
        let mut transfers = Vec::with_capacity(times.len());
        let mut coupling_retries = Vec::with_capacity(self.river.steps);
        let mut lateral_series: Vec<LateralSeries> = self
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
        let mut face_flows = Vec::new();
        let mut face_totals = Vec::<(usize, f32)>::new();
        let mut checked_flows = flow_by_piece.clone();
        let mut updated_tailwater = tailwater.clone();
        let mut initial_tailwater = tailwater.clone();
        let mut previous_residual = vec![0.0; self.receivers.len()];
        let mut errors = vec![None; self.receivers.len()];
        let mut relaxed = vec![false; self.receivers.len()];
        let mut record_laterals =
            |sections: [&[f32]; 2],
             area: &super::AreaRun<'_>,
             flows: &[Vec<f32>],
             cadence,
             checked: Option<(&[bool], &[f64])>| {
                for (i, (((series, map), weir), flows)) in lateral_series
                    .iter_mut()
                    .zip(&self.lateral_maps)
                    .zip(&self.river.mesh_laterals)
                    .zip(flows)
                    .enumerate()
                {
                    let stages = checked
                        .filter(|(relaxed, _)| relaxed[i])
                        .map_or(&area.state.stage[..], |(_, stages)| stages);
                    series.record(
                        map,
                        weir,
                        sections,
                        (&area.geometry.mesh, stages),
                        flows,
                        cadence,
                    );
                }
            };
        let fd_output = river
            .run_with_mesh(|river, clock| {
                if clock.main_step == Some(1) {
                    area.volume = VolumeTally {
                        initial_storage: area.storage(),
                        book_withdrawals: area.volume.book_withdrawals,
                        ..VolumeTally::default()
                    };
                    area.output.iterations[0] = area.engine.diagnostics();
                    area.record(true, true)?;
                    computation_times.push(model.start);
                    transfers.push(flow_by_piece.clone());
                    let sections = if self.river.params.warmup_steps == 0 {
                        [&river.zold[..], &river.qold[..]]
                    } else {
                        [&river.asm.z[..], &river.asm.q[..]]
                    };
                    record_laterals(sections, &area, &flow_by_piece, [true; 3], None);
                }
                sample_tailwater(
                    &area.geometry.mesh,
                    &self.receivers,
                    &area.state.stage,
                    &mut tailwater,
                );
                let elapsed = clock
                    .main_step
                    .map_or(0, |step| step as i64 * model.base_step_seconds);
                let seconds = f64::from(clock.seconds);
                let base = elapsed % model.output_seconds == 0;
                let hydrograph = elapsed % self.hydrograph_seconds == 0;
                let profile = elapsed % self.profile_seconds == 0;
                let maximum = if clock.main_step.is_some() {
                    self.iterations.maximum
                } else {
                    0
                };
                let saved = (maximum > 0).then(|| {
                    previous_residual.fill(0.0);
                    initial_tailwater.clone_from_slice(&tailwater);
                    (river.zold.clone(), river.zd.clone(), river.qold.clone())
                });
                let mut retries = 0;
                relaxed.fill(false);
                let (iteration, state) = loop {
                    let iteration =
                        river.step_with_mesh_tailwater(clock, &tailwater, &mut flow_by_piece)?;
                    face_transfers(
                        &self.receivers,
                        &flow_by_piece,
                        &mut face_totals,
                        &mut face_flows,
                    );
                    let state = area
                        .advance(elapsed as f64, seconds, None, &face_flows)
                        .map_err(Refusal::invalid)?;
                    let Some((stage, exact_stage, discharge)) = saved.as_ref() else {
                        break (iteration, state);
                    };
                    if retries == maximum {
                        break (iteration, state);
                    }
                    sample_tailwater(
                        &area.geometry.mesh,
                        &self.receivers,
                        &state.stage,
                        &mut updated_tailwater,
                    );
                    self.check_transfers(river, &updated_tailwater, &mut checked_flows);
                    for ((error, previous), checked) in
                        errors.iter_mut().zip(&flow_by_piece).zip(&checked_flows)
                    {
                        *error = self.iterations.flow_error(previous, checked);
                    }
                    if errors.iter().all(Option::is_none) {
                        break (iteration, state);
                    }
                    for i in 0..tailwater.len() {
                        if let Some(residual) = errors[i] {
                            let weights = CouplingIterations::weights(
                                retries,
                                residual,
                                previous_residual[i],
                            );
                            CouplingIterations::relax(
                                &mut tailwater[i],
                                &updated_tailwater[i],
                                &initial_tailwater[i],
                                &self.receivers[i],
                                &area.geometry.mesh.cells,
                                weights,
                            );
                            previous_residual[i] = residual;
                            relaxed[i] = true;
                        }
                    }
                    river.discard_sweep(iteration);
                    area.count_discarded_solve();
                    river.zold.copy_from_slice(stage);
                    river.zd.copy_from_slice(exact_stage);
                    river.qold.copy_from_slice(discharge);
                    retries += 1;
                };
                // Native reports a receiving face's velocity from the wetted weir-call area that
                // feeds it, using the same critical-section bound as storage connections. The
                // area is the change in the structure's running float32 call-area total across
                // that face's calls.
                for ((weir, link), tail) in self
                    .river
                    .mesh_laterals
                    .iter()
                    .zip(&self.receivers)
                    .zip(&tailwater)
                {
                    let (faces, wetted) = wetted_weir_faces(weir, link, &river.asm.z, tail);
                    area.forcing
                        .record_connection_velocities(faces, &state.discharge, &wetted);
                }
                if clock.main_step.is_some() && (base || hydrograph || profile) {
                    record_laterals(
                        [&river.asm.z[..], &river.asm.q[..]],
                        &area,
                        &flow_by_piece,
                        [base, hydrograph, profile],
                        Some((&relaxed[..], &state.stage[..])),
                    );
                }
                if clock.main_step.is_some() {
                    for (flows, weir) in flow_by_piece.iter().zip(&self.river.mesh_laterals) {
                        let total = structure_transfer(
                            weir.pieces.iter().map(|piece| piece.tailwater_points),
                            flows,
                        );
                        let volume = f64::from(total) * seconds;
                        if total > 0.0 {
                            area.volume.internal_inflow += volume;
                        } else {
                            area.volume.internal_outflow -= volume;
                        }
                    }
                    area.volume.accept(
                        &area.forcing,
                        &area.state,
                        &state,
                        &area.sources,
                        elapsed as f64,
                        area.controls,
                    );
                }
                area.state = state;
                area.last_step_seconds = seconds;
                area.forcing.accept_flow_stages();
                if clock.main_step.is_some() {
                    coupling_retries.push(retries);
                    area.output.iterations.push(area.engine.diagnostics());
                    area.record_summary(elapsed);
                    computation_times.push(model.start + elapsed);
                    if base || hydrograph {
                        area.record(base, hydrograph)?;
                    }
                    if base {
                        transfers.push(flow_by_piece.clone());
                    }
                }
                Ok(iteration)
            })
            .map_err(|error| error.to_string())?;

        let internal_inflow_ft3 = area.volume.internal_inflow;
        let area_volumes = fast_unsteady_fd1d::report::CoupledAreaVolumes {
            start: area.volume.initial_storage,
            end: area.storage(),
            boundary_in: area.volume.flux_in,
            boundary_out: area.volume.flux_out,
        };
        area.output.volume_accounting = area.volume.finish(area.storage());
        let mesh = Output {
            step_seconds: vec![model.base_step_seconds as f32; times.len()],
            times,
            computation_times,
            storage_connection: Vec::new(),
            mesh_links: Vec::new(),
            mesh_link_steps: Vec::new(),
            same_mesh_steps: Vec::new(),
            pool_results: None,
            areas: vec![area.output],
            calibration_regions: None,
        };
        Ok(LateralCoupledOutput {
            river: fd_output,
            mesh,
            transfers,
            coupling_retries,
            lateral_series,
            internal_inflow_ft3,
            internal_outflow_ft3: 0.0,
            area_volumes,
        })
    }

    fn check_transfers(
        &self,
        river: &Engine<'_>,
        tailwater: &[Vec<Option<f32>>],
        flows: &mut [Vec<f32>],
    ) {
        for ((weir, tailwater), flows) in self.river.mesh_laterals.iter().zip(tailwater).zip(flows)
        {
            for ((piece, &tail), flow) in weir.pieces.iter().zip(tailwater).zip(flows) {
                *flow = weir.hydraulics(piece, &river.zold, tail).0;
            }
        }
    }
}
