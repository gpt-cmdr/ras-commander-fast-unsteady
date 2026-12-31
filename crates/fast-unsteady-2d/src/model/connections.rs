//! Connection stepping, moved out of `Model::run_with_hydrograph`.
//!
//! One owner for what the step loop does for connections: the linked meshes' combined warm-up
//! (R1), each trial's connection face flows (R2: the storage pool's trial and the mesh links'
//! exchanges), the accepted step's booking (R3), and the per-step and per-output samples the
//! writers take. Same-mesh gates stay inside `AreaRun::advance`. This is a pure move: the
//! fixed-step loop calls these methods at the places the code stood, in the same order.

use super::warmup_rows::ramped;
use super::{AreaFlows, AreaRun, Model, link_flows};
use crate::breach::Progress;
use crate::coupling::{ConnectionSample, ConnectionStep, PoolRun, warmup_outflow_fraction};
use crate::dw::Step;
use crate::mesh_connection::MeshExchange;
use fast_unsteady_results::twod::{MeshLinkSample, PoolResult, PoolVolume};

/// The connection face flows of one trial step.
pub(crate) struct StepFlows {
    /// The storage pool's trial (`None` without a pool connection).
    trial: Option<ConnectionStep>,
    /// The pool connection's area.
    pool_area: Option<usize>,
    /// Signed face transfers of the mesh links per area (empty without mesh links).
    linked: AreaFlows,
    /// The exchange of every mesh link (empty without mesh links).
    exchanges: Vec<MeshExchange>,
}

impl StepFlows {
    /// The connection face flows area `area` takes in this trial.
    pub(crate) fn face_flows(&self, area: usize) -> &[(usize, f64)] {
        match self.linked.get(area) {
            Some(flows) => flows.as_slice(),
            None => self
                .trial
                .as_ref()
                .filter(|_| self.pool_area == Some(area))
                .map_or(&[][..], |step| step.face_flows.as_slice()),
        }
    }
}

/// What the writers take from the connections of a run.
pub(crate) struct ConnectionSteps {
    /// The pool connection's accepted sample per output row.
    pub(crate) storage_connection: Vec<ConnectionSample>,
    /// Per output row and mesh link: the accepted exchange and the gate opening.
    pub(crate) mesh_links: Vec<Vec<(MeshExchange, f32)>>,
    /// Exchange of every linked connection at the start and after each accepted step.
    pub(crate) mesh_link_steps: Vec<Vec<MeshExchange>>,
    /// Rows of every same-mesh connection (area order) at the start and after each step.
    pub(crate) same_mesh_steps: Vec<Vec<MeshLinkSample>>,
    pub(crate) pool_results: Option<PoolResult>,
}

/// The connection state of one run of the step loop.
pub(crate) struct ConnectionStepper<'m> {
    model: &'m Model,
    pool: Option<PoolRun<'m>>,
    pool_area: Option<usize>,
    /// Each area's stages at the start of the previous step (empty without mesh links or a
    /// storage connection).
    previous_stages: Vec<Vec<f64>>,
    last_exchanges: Vec<(MeshExchange, f32)>,
    /// The breach of every mesh link after the last accepted step.
    breaches: Vec<Progress>,
    link_steps: Vec<Vec<MeshExchange>>,
    same_mesh_steps: Vec<Vec<MeshLinkSample>>,
    pool_results: Option<PoolResult>,
    storage_connection: Vec<ConnectionSample>,
    link_samples: Vec<Vec<(MeshExchange, f32)>>,
    /// Per combined warm-up row, every mesh link (empty unless the run writes the rows).
    warmup_links: Vec<Vec<MeshLinkSample>>,
}

impl<'m> ConnectionStepper<'m> {
    /// The stepper for areas just started. `pool` is the storage pool's run the pool area was
    /// started with; `rows` is the number of output rows.
    pub(crate) fn new(
        model: &'m Model,
        pool: Option<PoolRun<'m>>,
        runs: &[AreaRun<'_>],
        rows: usize,
    ) -> Self {
        let previous_stages: Vec<Vec<f64>> =
            if model.mesh_links.is_empty() && model.pool_connection.is_none() {
                Vec::new()
            } else {
                runs.iter().map(|run| run.state.stage.clone()).collect()
            };
        Self {
            model,
            pool,
            pool_area: model.pool_connection.as_ref().map(|m| m.area),
            previous_stages,
            last_exchanges: Vec::new(),
            breaches: vec![Progress::default(); model.mesh_links.len()],
            link_steps: Vec::new(),
            same_mesh_steps: Vec::new(),
            pool_results: None,
            storage_connection: Vec::new(),
            link_samples: Vec::with_capacity(rows),
            warmup_links: Vec::new(),
        }
    }

    /// R1: the linked meshes' combined warm-up, at fractions below 1 of the link outflow.
    pub(crate) fn warm_up(
        &mut self,
        runs: &mut [AreaRun<'_>],
        courant: bool,
        hydrograph: bool,
    ) -> Result<(), String> {
        let model = self.model;
        if model.mesh_links.is_empty() {
            return Ok(());
        }
        if courant || model.precipitation.is_some() {
            return Err("two-mesh routing requires a fixed clock without precipitation".into());
        }
        let steps = model.connection_warmup_steps;
        let warmup_guard = (steps > 0).then(crate::bench_window::enter_warmup);
        for step in 1..=steps {
            let fraction = warmup_outflow_fraction(steps - step, steps);
            let (flows, exchanges) = link_flows(
                &model.mesh_links,
                runs,
                &self.previous_stages,
                // The warm-up takes place at time zero, where no breach starts.
                [0.0; 2],
                &self.breaches,
                fraction,
            )?;
            if model.write_warmup {
                // The first row holds the full flow at the state the area warm-up left; each
                // later row the part of its step's flow that the step moved.
                let row = |fraction: f32| -> Vec<_> {
                    model
                        .mesh_links
                        .iter()
                        .zip(&exchanges)
                        .map(|(link, e)| ramped(link.connection.result_sample(e), fraction))
                        .collect()
                };
                if step == 1 {
                    self.warmup_links.push(row(1.0));
                    for (i, run) in runs.iter_mut().enumerate() {
                        run.record_warmup_row(model.areas[i].warm_seconds, None)?;
                    }
                }
                if step < steps {
                    self.warmup_links.push(row(fraction));
                }
            }
            for (stage, run) in self.previous_stages.iter_mut().zip(runs.iter()) {
                stage.clone_from(&run.state.stage);
            }
            self.last_exchanges = model
                .mesh_links
                .iter()
                .zip(&exchanges)
                .map(|(link, e)| (e.clone(), link.opening(0.0)))
                .collect();
            let mut states = Vec::with_capacity(runs.len());
            for (i, run) in runs.iter_mut().enumerate() {
                let seconds = model.areas[i].warm_step_seconds;
                run.last_step_seconds = seconds;
                run.warm_steps += 1;
                states.push(run.advance(0.0, seconds, Some(1.0), &flows[i])?);
            }
            let discharge: Vec<_> = states.iter().map(|s| s.discharge.as_slice()).collect();
            for (link, exchange) in model.mesh_links.iter().zip(&exchanges) {
                link.record_velocities(runs, &discharge, exchange);
            }
            for (run, state) in runs.iter_mut().zip(states) {
                run.state = state;
                run.forcing.accept_flow_stages();
                run.book_warmup_volume(run.last_step_seconds);
                if step == 1 {
                    run.record_starting_state(1, true);
                }
            }
            if step < steps {
                for (i, run) in runs.iter_mut().enumerate() {
                    run.record_warmup_row(model.areas[i].warm_seconds, None)?;
                }
            }
        }
        drop(warmup_guard);
        for run in runs.iter_mut() {
            run.finish_start(hydrograph);
        }
        Ok(())
    }

    /// The mesh-link samples of the combined warm-up rows.
    pub(crate) fn take_warmup_links(&mut self) -> Vec<Vec<MeshLinkSample>> {
        std::mem::take(&mut self.warmup_links)
    }

    /// The step-start rows: the warm-up's last exchange, the same-mesh rows at time zero and
    /// the pool's initial sample (`hydrograph`: the run writes hydrograph output).
    pub(crate) fn begin(&mut self, runs: &[AreaRun<'_>], hydrograph: bool) -> Result<(), String> {
        if !self.last_exchanges.is_empty() {
            self.link_steps
                .push(self.last_exchanges.iter().map(|(e, _)| e.clone()).collect());
        }
        if !self.model.same_mesh_links.is_empty() {
            self.same_mesh_steps.push(same_mesh_rows(runs, 0.0)?);
        }
        self.pool_results = self
            .model
            .pool_connection
            .as_ref()
            .zip(self.pool.as_ref())
            .filter(|_| hydrograph)
            .map(|(model, run)| {
                let initial = run.result_sample();
                let extremes = [[initial.accepted_stage, 0.0]; 2];
                PoolResult {
                    geometry: model.output_geometry.clone(),
                    samples: vec![initial],
                    volume: PoolVolume {
                        storage_start: run.storage_cubic_feet(),
                        sum_rounded_parts: true,
                        ..Default::default()
                    },
                    extremes,
                }
            });
        Ok(())
    }

    /// R2: the connection face flows of a trial step of `step` seconds ending at `next`
    /// seconds.
    pub(crate) fn trial(
        &self,
        runs: &[AreaRun<'_>],
        next: f64,
        step: f64,
    ) -> Result<StepFlows, String> {
        let p_trial = crate::prof::phase("model.pool_trial");
        let trial = self
            .pool
            .as_ref()
            .zip(self.pool_area)
            .map(|(pool, i)| {
                let current = runs[i].state.stage.as_slice();
                let previous = self.previous_stages.get(i).map_or(current, Vec::as_slice);
                pool.trial_with_face_stages(next, step, current, previous, 1.0)
            })
            .transpose()?;
        drop(p_trial);
        let (linked, exchanges) = if self.model.mesh_links.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            link_flows(
                &self.model.mesh_links,
                runs,
                &self.previous_stages,
                [next - step, next],
                &self.breaches,
                1.0,
            )?
        };
        Ok(StepFlows {
            trial,
            pool_area: self.pool_area,
            linked,
            exchanges,
        })
    }

    /// R3, before the areas accept `accepted`: book the step's mesh-link and pool transfers
    /// and keep the step-start stages.
    pub(crate) fn accept(
        &mut self,
        runs: &mut [AreaRun<'_>],
        accepted: &[Step],
        flows: StepFlows,
        next: f64,
        step: f64,
    ) {
        let model = self.model;
        let StepFlows {
            trial, exchanges, ..
        } = flows;
        if !exchanges.is_empty() {
            let hour = (next / 3600.0) as f32;
            self.last_exchanges = model
                .mesh_links
                .iter()
                .zip(&exchanges)
                .map(|(link, e)| (e.clone(), link.opening(hour)))
                .collect();
            let discharge: Vec<_> = accepted.iter().map(|s| s.discharge.as_slice()).collect();
            for (state, exchange) in self.breaches.iter_mut().zip(&exchanges) {
                if let Some(breach) = exchange.breach {
                    *state = breach.progress;
                }
            }
            for (link, exchange) in model.mesh_links.iter().zip(&exchanges) {
                link.record_velocities(runs, &discharge, exchange);
                let total = exchange.outlet_cfs() + exchange.weir_cfs + exchange.pipe_cfs();
                let transfer = f64::from(total) * step;
                runs[link.connection.tailwater.area].volume.internal_inflow += transfer;
                // The headwater side books its own float32 total (crest faces, then the gate),
                // which can differ from the tailwater's by one ulp.
                runs[link.connection.headwater.area].volume.internal_outflow +=
                    f64::from(exchange.headwater_cfs) * step;
            }
            self.link_steps.push(exchanges);
        }
        if let Some((pool, trial)) = self.pool.as_mut().zip(trial) {
            let index = self.pool_area.unwrap();
            let area = &mut runs[index];
            area.forcing.record_connection_velocities(
                pool.all_connection_faces().iter().copied(),
                &accepted[index].discharge,
                &trial.connection_areas,
            );
            // Booked in a run without results too: its water balance needs the transfer.
            area.volume.internal_inflow += f64::from(trial.outflow_cfs()) * step;
            if let Some(result) = &mut self.pool_results {
                result.volume.external_inflow += f64::from(trial.sample.inflow_cfs) * step;
            }
            pool.accepted = trial;
            if let Some(result) = &mut self.pool_results {
                let sample = pool.result_sample();
                let level = sample.accepted_stage;
                let days = (next / 3600.0) as f32 / 24.0;
                if level > result.extremes[0][0] {
                    result.extremes[0] = [level, days];
                }
                if level < result.extremes[1][0] {
                    result.extremes[1] = [level, days];
                }
                result.samples.push(sample);
            }
        }
        for (stage, run) in self.previous_stages.iter_mut().zip(runs.iter()) {
            stage.clone_from(&run.state.stage);
        }
    }

    /// R3, after the areas accepted the step ending at `next` seconds: the same-mesh rows.
    pub(crate) fn accepted(&mut self, runs: &[AreaRun<'_>], next: f64) -> Result<(), String> {
        if !self.model.same_mesh_links.is_empty() {
            self.same_mesh_steps.push(same_mesh_rows(runs, next)?);
        }
        Ok(())
    }

    /// Keep one row for a computation interval taken in pieces: the last piece's.
    pub(crate) fn join_last_rows(&mut self) {
        fn join<T>(rows: &mut Vec<T>) {
            if rows.len() >= 2 {
                rows.swap_remove(rows.len() - 2);
            }
        }
        join(&mut self.link_steps);
        join(&mut self.same_mesh_steps);
        if let Some(result) = &mut self.pool_results {
            join(&mut result.samples);
        }
    }

    /// The samples of an output row.
    pub(crate) fn record_output(&mut self) {
        if let Some(pool) = &self.pool {
            self.storage_connection.push(pool.accepted.sample);
        }
        if !self.model.mesh_links.is_empty() {
            self.link_samples.push(self.last_exchanges.clone());
        }
    }

    /// The writers' series, with the pool's volume closed against the areas' final state.
    pub(crate) fn finish(self, runs: &[AreaRun<'_>]) -> ConnectionSteps {
        let mut pool_results = self.pool_results;
        if let Some((result, pool)) = pool_results.as_mut().zip(self.pool.as_ref()) {
            result.volume.storage_end = pool.storage_cubic_feet();
            result.volume.boundary_inflow = runs.iter().map(|r| r.volume.flux_in).sum();
            result.volume.boundary_outflow = runs.iter().map(|r| r.volume.flux_out).sum();
            result.volume.mesh_start = runs.iter().map(|r| r.volume.initial_storage).sum();
            result.volume.mesh_end = runs.iter().map(AreaRun::storage).sum();
        }
        ConnectionSteps {
            storage_connection: self.storage_connection,
            mesh_links: self.link_samples,
            mesh_link_steps: self.link_steps,
            same_mesh_steps: self.same_mesh_steps,
            pool_results,
        }
    }
}

/// Rows of every same-mesh connection, in area order, at `seconds`. The Courant loop takes them
/// too, once at the start and once after each accepted step.
pub(crate) fn same_mesh_rows(
    runs: &[AreaRun<'_>],
    seconds: f64,
) -> Result<Vec<MeshLinkSample>, String> {
    let mut rows = Vec::new();
    for run in runs {
        rows.extend(run.same_mesh_samples((seconds / 3600.0) as f32)?);
    }
    Ok(rows)
}
