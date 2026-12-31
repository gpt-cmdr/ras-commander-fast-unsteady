//! Fixed-step 1D finite-volume exchange with one diffusion-wave mesh.

use super::exchange::{CouplingIterations, LateralExchangeMap, face_transfers, sample_tailwater};
use super::lateral::results::{
    LateralOutputMap, LateralOutputs, LateralSeries, append_mesh_outputs, wetted_weir_faces,
};
use super::{AreaRun, Model, Output, VolumeTally};
use fast_unsteady_bundle::{Bundle, hdf::Value};
use fast_unsteady_fd1d::engine::Output as RiverOutput;
use fast_unsteady_fd1d::lateral_mesh::{self, LateralMesh, MeshPipe};
use fast_unsteady_fd1d::report::{CoupledAreaVolumes, coupled_volume_error};
use fast_unsteady_fv1d::boundary::{self, Boundary};
use fast_unsteady_fv1d::clock::Schedule;
use fast_unsteady_fv1d::continuity::IterationLimits;
use fast_unsteady_fv1d::grid::{Face, Grid};
use fast_unsteady_fv1d::plan::{self, MeshLateral, MeshTrial};
use fast_unsteady_fv1d::step::{CellInflows, WetStepSolution};
use fast_unsteady_h5::build::{attr_f32, attr_str};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::{
    ResultsTree, UNSTEADY,
    time::{Instant, axis_within},
    twod::DssIntervals,
};
use std::collections::BTreeMap;

pub(crate) struct FvLateralModel {
    pub mesh: Model,
    xs: Vec<[String; 4]>,
    weirs: Vec<LateralMesh>,
    receivers: Vec<Vec<(usize, usize)>>,
    volume_rows: Vec<Vec<usize>>,
    maps: Vec<LateralOutputMap>,
    iterations: CouplingIterations,
    dss: DssIntervals,
}

impl FvLateralModel {
    pub fn read(bundle: &Bundle, structures: u64) -> Result<Self, String> {
        let parameters = &bundle.summary.plan_parameters;
        if parameters.get("1D Methodology").and_then(Value::as_text) != Some("Finite Volume")
            || parameters.get("1D Theta").and_then(Value::as_f64) != Some(1.0)
            || bundle.summary.units_system != "US Customary"
        {
            return Err("FV lateral exchange requires a US Customary theta-one FV reach".into());
        }
        let mesh = Model::read_with_reach(bundle, true, "Diffusion Wave")?;
        if mesh.geometry.areas.len() != 1
            || mesh.native_courant.is_some()
            || mesh.precipitation.is_some()
            || mesh.areas[0].step.theta != 1.0
            || mesh.pool_connection.is_some()
            || mesh.mesh_link_count() != 0
            || mesh.same_mesh_count() != 0
        {
            return Err("FV lateral exchange requires one fixed-step theta-one mesh".into());
        }
        Schedule::read(&bundle.summary)?;
        let warmup_steps = parameters
            .get("1D-2D Number of Warmup Steps")
            .and_then(Value::as_f64)
            .unwrap_or_default();
        let warmup_hours = parameters
            .get("1D-2D Warmup Time Step (hours)")
            .and_then(Value::as_f64)
            .unwrap_or_default();
        if warmup_steps > 0.0
            && warmup_hours > 0.0
            && (warmup_hours as f32) * 3600.0 != mesh.base_step_seconds() as f32
        {
            return Err(
                "FV lateral exchange requires the computation interval during warm-up".into(),
            );
        }
        IterationLimits::read(&bundle.summary)?;
        let grid = Grid::read(&bundle.h5)?;
        let xs = bundle.cross_sections().map_err(|error| error.to_string())?;
        if !grid.is_single_reach() || grid.faces().len() < 2 || grid.faces().len() != xs.len() {
            return Err("FV lateral exchange requires one unbranched river reach".into());
        }
        let boundaries = boundary::read(&bundle.h5, &grid)?;
        if !matches!(
            boundaries.first(),
            Some(Some(Boundary::FlowHydrograph { .. }))
        ) || !matches!(boundaries.last(), Some(Some(Boundary::NormalDepth { .. })))
            || boundaries[1..boundaries.len() - 1]
                .iter()
                .any(Option::is_some)
        {
            return Err("FV lateral exchange requires an upstream flow hydrograph and downstream normal depth".into());
        }
        let iterations = CouplingIterations::read(bundle)?;
        let mut weirs = lateral_mesh::read_geometry(bundle, &xs).map_err(|e| e.to_string())?;
        if weirs.is_empty() || weirs.len() as u64 != structures {
            return Err("all structures must be broad-crested mesh laterals".into());
        }
        let area = &mesh.geometry.areas[0];
        let exchange_map = LateralExchangeMap::new(&area.mesh, &mesh.boundaries[0]);
        let mut owners = BTreeMap::new();
        let mut receivers = Vec::with_capacity(weirs.len());
        let mut volume_rows = Vec::with_capacity(weirs.len());
        let mut maps = Vec::with_capacity(weirs.len());
        for (link, weir) in weirs.iter_mut().enumerate() {
            if weir.area != area.name {
                return Err(format!(
                    "{}: unknown receiving area {}",
                    weir.name, weir.area
                ));
            }
            weir.whole_pieces = iterations.maximum > 0;
            let mapped = exchange_map.receivers(
                &weir.name,
                weir.pieces.iter().map(|piece| piece.tailwater_points),
            )?;
            for &(face, _) in &mapped {
                if owners.insert(face, link).is_some_and(|owner| owner != link) {
                    return Err(format!(
                        "{}: mesh face {face} belongs to two laterals",
                        weir.name
                    ));
                }
            }
            // A piece is already cut at the points on the cross-section axis. Its two
            // bounding sections must border the same physical FV control volume.
            volume_rows.push(
                weir.pieces
                    .iter()
                    .map(|piece| shared_volume_row(grid.faces(), piece.headwater_ends))
                    .collect::<Result<Vec<_>, _>>()?,
            );
            receivers.push(mapped);
            maps.push(LateralOutputMap::new(weir, exchange_map.edges())?);
        }
        let dss = DssIntervals::read(bundle, mesh.base_step_seconds())?;
        Ok(Self {
            mesh,
            xs,
            weirs,
            receivers,
            volume_rows,
            maps,
            iterations,
            dss,
        })
    }

    pub fn lateral_count(&self) -> u64 {
        self.weirs.len() as u64
    }

    #[allow(dead_code)]
    pub fn solve(
        &self,
        bundle: &Bundle,
        river_solver: &mut dyn LinearSolver,
        mesh_solver: Box<dyn LinearSolver>,
    ) -> Result<(ResultsTree, Output), String> {
        self.solve_with_stop(bundle, river_solver, mesh_solver, None)
    }

    pub fn solve_with_stop(
        &self,
        bundle: &Bundle,
        river_solver: &mut dyn LinearSolver,
        mesh_solver: Box<dyn LinearSolver>,
        stop_end: Option<Instant>,
    ) -> Result<(ResultsTree, Output), String> {
        crate::volume_balance::refuse("a plan that couples a 2D area to a 1D reach")?;
        let model = &self.mesh;
        let times = axis_within(model.start, model.end, model.output_seconds)?;
        let mut area = model.start_area(0, times.len(), mesh_solver, true, None, None)?;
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
        let mut run = FvMeshRun {
            model: self,
            area,
            series: self.maps.iter().map(|_| LateralSeries::default()).collect(),
            computation_times: vec![model.start],
            river_balance: RiverOutput::default(),
            warmup_transfers: self
                .weirs
                .iter()
                .map(|weir| vec![0.0; weir.pieces.len()])
                .collect(),
        };
        let mut tree =
            plan::solve_mesh_lateral_with_stop(bundle, river_solver, &mut run, stop_end)?.tree;
        let _results_phase = crate::phases::enter(crate::phases::Phase::Results);
        let mesh_balance = CoupledAreaVolumes {
            start: run.area.volume.initial_storage,
            end: run.area.storage(),
            boundary_in: run.area.volume.flux_in,
            boundary_out: run.area.volume.flux_out,
        };
        run.area.output.volume_accounting = run.area.volume.finish(mesh_balance.end);
        let output = Output {
            step_seconds: vec![model.base_step_seconds() as f32; times.len()],
            times,
            computation_times: run.computation_times,
            storage_connection: Vec::new(),
            mesh_links: Vec::new(),
            mesh_link_steps: Vec::new(),
            same_mesh_steps: Vec::new(),
            pool_results: None,
            areas: vec![run.area.output],
            calibration_regions: None,
            warmup: None,
        };
        let laterals = LateralOutputs {
            xs: &self.xs,
            weirs: &self.weirs,
            geometry: &model.geometry,
            maps: &self.maps,
            series: &run.series,
            breach_starts: &[],
        };
        laterals.write_schematic_nodes(bundle, &mut tree, &[])?;
        laterals.write_series(&mut tree);
        append_mesh_outputs(&mut tree, model.fixed_step_result_tree(bundle, &output)?);
        write_volume(&mut tree, &run.river_balance, mesh_balance);
        fast_unsteady_results::twod::add_compute_messages(&mut tree);
        Ok((tree, output))
    }
}

fn shared_volume_row(faces: &[Face], [upstream, downstream]: [usize; 2]) -> Result<usize, String> {
    faces
        .get(upstream)
        .and_then(|face| face.downstream)
        .filter(|&row| {
            upstream != downstream
                && faces
                    .get(downstream)
                    .is_some_and(|f| f.upstream == Some(row))
        })
        .ok_or_else(|| {
            format!("lateral faces {upstream} and {downstream} do not bound one FV volume")
        })
}

struct FvMeshRun<'a> {
    model: &'a FvLateralModel,
    area: AreaRun<'a>,
    series: Vec<LateralSeries>,
    computation_times: Vec<i64>,
    river_balance: RiverOutput,
    warmup_transfers: Vec<Vec<f32>>,
}

impl MeshLateral for FvMeshRun<'_> {
    fn initialize(&mut self, face_stages_ft: &[f32]) -> Result<(), String> {
        let mesh = &self.area.geometry.mesh;
        let mut tailwater = self.empty_rows(None);
        sample_tailwater(
            mesh,
            &self.model.receivers,
            &self.area.state.stage,
            &mut tailwater,
        );
        if self.model.weirs.iter().zip(&tailwater).any(|(weir, tail)| {
            weir.pieces
                .iter()
                .zip(tail)
                .any(|(piece, &tail)| weir.hydraulics(piece, face_stages_ft, tail).0 != 0.0)
        }) {
            return Err("FV mesh laterals must be dry during steady startup".into());
        }
        Ok(())
    }

    fn record_main_start(&mut self, stages_ft: &[f32], flows_cfs: &[f32]) -> Result<(), String> {
        self.area.volume = VolumeTally {
            initial_storage: self.area.storage(),
            book_withdrawals: self.area.volume.book_withdrawals,
            ..VolumeTally::default()
        };
        self.area.output.iterations[0] = self.area.engine.diagnostics();
        self.area.record(true, true)?;
        for ((((series, weir), map), flows), receivers) in self
            .series
            .iter_mut()
            .zip(&self.model.weirs)
            .zip(&self.model.maps)
            .zip(&self.warmup_transfers)
            .zip(&self.model.receivers)
        {
            series.record(
                map,
                weir,
                [stages_ft, flows_cfs],
                (&self.area.geometry.mesh, &self.area.state.stage, receivers),
                (flows, None, None, MeshPipe::default()),
                [true; 3],
            );
        }
        Ok(())
    }

    fn advance(
        &mut self,
        trial: MeshTrial<'_>,
        solver: &mut dyn LinearSolver,
    ) -> Result<WetStepSolution, String> {
        let model = self.model;
        let mesh = &self.area.geometry.mesh;
        let elapsed = trial
            .main_step
            .map_or(0, |step| step as i64 * model.mesh.base_step_seconds());
        let seconds = trial.time.dt_seconds;
        let mut held = self.empty_rows(None);
        sample_tailwater(mesh, &model.receivers, &self.area.state.stage, &mut held);
        let initial = held.clone();
        let mut checked = held.clone();
        let mut residuals = vec![0.0; model.weirs.len()];
        let mut relaxed_links = vec![false; model.weirs.len()];
        let mut face_totals = Vec::new();
        let mut transfers = Vec::new();
        let mut accepted_flows = self.empty_rows(0.0);
        let mut discarded_solves = 0;
        let maximum = if trial.main_step.is_some() {
            model.iterations.maximum
        } else {
            0
        };
        let mut retries = 0;
        let (mut river, mesh_trial) = loop {
            let mut rating = FvRating {
                model,
                held: &held,
                flows: &mut accepted_flows,
                face_totals: &mut face_totals,
                transfers: &mut transfers,
            };
            let river = trial.river.advance_with_mesh_lateral(
                solver,
                trial.previous,
                seconds,
                trial.time.elapsed_hours,
                &mut rating,
            )?;
            let reach_rate = river.lateral_inflows_cfs.iter().sum::<f64>();
            let (mesh_rate, magnitude) = transfers
                .iter()
                .fold((0.0, 0.0), |(sum, abs), &(_, q)| (sum + q, abs + q.abs()));
            if (reach_rate + mesh_rate).abs() > 1e-12 * magnitude.max(1.0) {
                return Err("FV and mesh lateral continuity terms do not balance".into());
            }
            let mesh_trial = self
                .area
                .advance(elapsed as f64, seconds, None, &transfers)?;
            if retries == maximum {
                break (river, mesh_trial);
            }
            sample_tailwater(mesh, &model.receivers, &mesh_trial.stage, &mut checked);
            let stages: Vec<_> = river
                .face_stage_ft
                .iter()
                .map(|&stage| stage as f32)
                .collect();
            let mut retry = false;
            for (index, weir) in model.weirs.iter().enumerate() {
                let updated = weir
                    .pieces
                    .iter()
                    .zip(&checked[index])
                    .map(|(piece, &tail)| weir.hydraulics(piece, &stages, tail).0)
                    .collect::<Vec<_>>();
                if let Some(residual) = model
                    .iterations
                    .flow_error(&accepted_flows[index], &updated)
                {
                    let weights = CouplingIterations::weights(retries, residual, residuals[index]);
                    CouplingIterations::relax(
                        &mut held[index],
                        &checked[index],
                        &initial[index],
                        &model.receivers[index],
                        &mesh.cells,
                        weights,
                    );
                    residuals[index] = residual;
                    relaxed_links[index] = true;
                    retry = true;
                }
            }
            if !retry {
                break (river, mesh_trial);
            }
            // Both trials start from the accepted checkpoints. Only work counters survive here.
            self.area.count_discarded_solve();
            discarded_solves += river.solves;
            retries += 1;
        };
        river.solves += discarded_solves;
        let stages: Vec<_> = river
            .face_stage_ft
            .iter()
            .map(|&stage| stage as f32)
            .collect();
        // The DW face writer uses the wetted area of the same weir calls that provided flow.
        for ((weir, receivers), tailwater) in model.weirs.iter().zip(&model.receivers).zip(&held) {
            let (faces, wetted) = wetted_weir_faces(weir, receivers, &stages, tailwater);
            self.area
                .forcing
                .record_connection_velocities(faces, &mesh_trial.discharge, &wetted);
        }
        if trial.main_step.is_some() {
            let cadence = [
                elapsed % model.mesh.output_seconds == 0,
                elapsed % model.dss.hydrograph_seconds == 0,
                elapsed % model.dss.profile_seconds == 0,
            ];
            if cadence.into_iter().any(|due| due) {
                let flows: Vec<_> = river
                    .face_discharge_cfs
                    .iter()
                    .map(|&flow| flow as f32)
                    .collect();
                for (index, series) in self.series.iter_mut().enumerate() {
                    let tail = if relaxed_links[index] {
                        &mesh_trial.stage
                    } else {
                        &self.area.state.stage
                    };
                    series.record(
                        &model.maps[index],
                        &model.weirs[index],
                        [&stages, &flows],
                        (mesh, tail, &model.receivers[index]),
                        (&accepted_flows[index], None, None, MeshPipe::default()),
                        cadence,
                    );
                }
            }
            for &(_, rate) in &transfers {
                if rate >= 0.0 {
                    self.area.volume.internal_inflow += rate * seconds;
                } else {
                    self.area.volume.internal_outflow -= rate * seconds;
                }
            }
            self.area.volume.accept(
                &self.area.forcing,
                &self.area.state,
                &mesh_trial,
                &self.area.sources,
                elapsed as f64,
                self.area.controls,
            );
        } else {
            self.warmup_transfers = accepted_flows;
        }
        self.area.state = mesh_trial;
        self.area.last_step_seconds = seconds;
        self.area.forcing.accept_flow_stages();
        if trial.main_step.is_some() {
            self.area
                .output
                .iterations
                .push(self.area.engine.diagnostics());
            self.area.record_summary(elapsed);
            self.computation_times.push(model.mesh.start + elapsed);
            let base = elapsed % model.mesh.output_seconds == 0;
            let hydrograph = elapsed % model.dss.hydrograph_seconds == 0;
            if base || hydrograph {
                self.area.record(base, hydrograph)?;
            }
        }
        Ok(river)
    }

    fn record_river_balance(&mut self, river: &RiverOutput) {
        self.river_balance.volume_start = river.volume_start;
        self.river_balance.volume_end = river.volume_end;
        self.river_balance.flux_in = river.flux_in;
        self.river_balance.flux_out = river.flux_out;
        self.river_balance.bc_in_af = river.bc_in_af;
        self.river_balance.bc_out_af = river.bc_out_af;
    }
}

impl FvMeshRun<'_> {
    fn empty_rows<T: Clone>(&self, value: T) -> Vec<Vec<T>> {
        self.model
            .weirs
            .iter()
            .map(|weir| vec![value.clone(); weir.pieces.len()])
            .collect()
    }
}

struct FvRating<'a> {
    model: &'a FvLateralModel,
    held: &'a [Vec<Option<f32>>],
    flows: &'a mut [Vec<f32>],
    face_totals: &'a mut Vec<(usize, f32)>,
    transfers: &'a mut Vec<(usize, f64)>,
}

impl CellInflows for FvRating<'_> {
    fn evaluate(&mut self, face_stages_ft: &[f64], inflows_cfs: &mut [f64]) -> Result<(), String> {
        let stages: Vec<_> = face_stages_ft.iter().map(|&stage| stage as f32).collect();
        for ((weir, tail), rates) in self
            .model
            .weirs
            .iter()
            .zip(self.held)
            .zip(self.flows.iter_mut())
        {
            for ((piece, &tail), rate) in weir.pieces.iter().zip(tail).zip(rates) {
                *rate = weir.hydraulics(piece, &stages, tail).0;
            }
        }
        face_transfers(
            &self.model.receivers,
            self.flows,
            self.face_totals,
            self.transfers,
        );
        apply_river_exchanges(
            &self.model.receivers,
            &self.model.volume_rows,
            self.flows,
            self.transfers,
            inflows_cfs,
        );
        Ok(())
    }
}

fn apply_river_exchanges(
    receivers: &[Vec<(usize, usize)>],
    rows: &[Vec<usize>],
    rates: &[Vec<f32>],
    transfers: &[(usize, f64)],
    inflows_cfs: &mut [f64],
) {
    let mut face_sums = BTreeMap::<usize, (f64, usize)>::new();
    for ((receivers, rows), rates) in receivers.iter().zip(rows).zip(rates) {
        for ((&(face, _), &row), &rate) in receivers.iter().zip(rows).zip(rates) {
            if rate == 0.0 {
                continue;
            }
            let rate = f64::from(rate);
            inflows_cfs[row] -= rate;
            let sum = face_sums.entry(face).or_default();
            sum.0 += rate;
            sum.1 = row;
        }
    }
    // Assign the rounding residue of the mesh's ordered f32 sum to the last contributing row.
    for &(face, rounded) in transfers {
        let (sum, row) = face_sums[&face];
        inflows_cfs[row] += sum - rounded;
    }
}

fn write_volume(tree: &mut ResultsTree, river: &RiverOutput, mesh: CoupledAreaVolumes) {
    let acre_feet = |ft3: f64| ft3 / 43_560.0;
    let (error, percent) = coupled_volume_error(river, mesh);
    let path = format!("{UNSTEADY}/Summary/Volume Accounting");
    tree.groups.retain(|(name, _)| name != &path);
    tree.groups.push((
        path,
        vec![
            attr_f32("Error", error),
            attr_f32("Error Percent", percent),
            attr_f32(
                "Total Boundary Flux of Water In",
                (river.flux_in + acre_feet(mesh.boundary_in)) as f32,
            ),
            attr_f32(
                "Total Boundary Flux of Water Out",
                (river.flux_out + acre_feet(mesh.boundary_out)) as f32,
            ),
            attr_f32(
                "Volume Starting",
                (river.volume_start + acre_feet(mesh.start)) as f32,
            ),
            attr_f32(
                "Volume Ending",
                (river.volume_end + acre_feet(mesh.end)) as f32,
            ),
            attr_str("Vol Accounting in", "Acre Feet"),
        ],
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_face_pairs_resolve_to_physical_volume_rows() {
        let faces = [
            Face {
                upstream: None,
                downstream: Some(1),
            },
            Face {
                upstream: Some(1),
                downstream: Some(0),
            },
            Face {
                upstream: Some(0),
                downstream: None,
            },
        ];
        assert_eq!(shared_volume_row(&faces, [0, 1]), Ok(1));
        assert_eq!(shared_volume_row(&faces, [1, 2]), Ok(0));
        assert!(shared_volume_row(&faces, [0, 2]).is_err());
        assert!(shared_volume_row(&faces, [3, 2]).is_err());
    }

    #[test]
    fn fv_rows_and_the_mesh_exchange_the_same_signed_flow() {
        let receivers = [vec![(2, 0), (2, 0), (4, 1), (5, 2)]];
        let rows = [vec![0, 1, 1, 2]];
        let rates = [vec![59.3, 3.8, -2.75, 0.0]];
        let mut totals = Vec::new();
        let mut transfers = Vec::new();
        face_transfers(&receivers, &rates, &mut totals, &mut transfers);
        let mut inflows = [0.0; 3];
        apply_river_exchanges(&receivers, &rows, &rates, &transfers, &mut inflows);
        assert_eq!(inflows[0], -f64::from(rates[0][0]));
        assert_eq!(inflows[2], 0.0);
        assert_eq!(
            transfers.iter().map(|&(_, flow)| flow).sum::<f64>() + inflows.iter().sum::<f64>(),
            0.0
        );
    }
}
