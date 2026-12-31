//! Classic finite-difference reaches connected to one or more 2D meshes by lateral weirs.

mod calibration;
pub(super) mod results;
mod swe;

use super::exchange::{
    CouplingIterations, LateralExchangeMap, face_transfers, sample_tailwater, structure_transfer,
};
use super::{Model, Output, VolumeTally};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::{
    Refusal, engine::Engine, lateral_mesh::LateralMesh, model::Model as River,
};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::{
    BreachStart,
    time::{Instant, axis_within},
    twod::DssIntervals,
};
use results::{LateralOutputMap, LateralSeries, wetted_weir_faces};

/// A single reach and one or more meshes linked by broad-crested lateral structures. The
/// reach may also carry lateral weirs into storage-area pools, which the FD model solves.
#[derive(Debug)]
pub struct LateralCoupledModel {
    pub river: River,
    pub mesh: Model,
    receivers: Vec<Vec<(usize, usize)>>,
    /// Receiving 2D area of each mesh lateral, by index in the mesh model.
    weir_areas: Vec<usize>,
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
    breach_starts: Vec<Option<BreachStart>>,
    internal_inflow_ft3: f64,
    internal_outflow_ft3: f64,
    /// Starting and ending area storage and external boundary fluxes, in cubic feet.
    area_volumes: fast_unsteady_fd1d::report::CoupledAreaVolumes,
}

impl LateralCoupledModel {
    pub fn read(bundle: &Bundle) -> Result<Self, String> {
        Self::read_with_breach(bundle, false)
    }

    /// [`Self::read`], admitting the breach of a lateral weir into the area
    /// (`--allow-unqualified-feature plan.breach`).
    pub fn read_with_breach(bundle: &Bundle, allow_breach: bool) -> Result<Self, String> {
        Self::read_equation(bundle, "Diffusion Wave", allow_breach)
    }

    /// Whether a lateral weir of the plan breaches.
    pub fn has_breach(&self) -> bool {
        let mut weirs = self.river.mesh_laterals.iter();
        weirs.any(|weir| weir.breach_station().is_some())
    }

    fn read_equation(bundle: &Bundle, equation: &str, allow_breach: bool) -> Result<Self, String> {
        let mut river = River::from_coupled_bundle_with_breach(bundle, allow_breach)
            .map_err(|error| error.to_string())?;
        let mut mesh = Model::read_with_breached_reach(bundle, equation, allow_breach)?;
        if equation == "Diffusion Wave" {
            mesh.calibration = super::regions::CalibrationRegions::read(bundle, &mesh.geometry)?;
        }
        let iterations = CouplingIterations::read(bundle)?;
        for weir in &mut river.mesh_laterals {
            weir.whole_pieces = iterations.maximum > 0;
        }
        if mesh.geometry.areas.is_empty()
            || river.mesh_laterals.is_empty()
            || mesh.native_courant.is_some()
            || mesh.precipitation.is_some()
            || mesh.areas.iter().any(|area| area.step.theta != 1.0)
            || river.params.theta != 1.0
            || river.params.warmup_dt_s != river.params.dt_s
        {
            return Err("lateral coupling requires fixed-step meshes with theta 1".into());
        }
        if iterations.maximum > 0 && !river.supports_mesh_retries() {
            return Err("lateral coupling retries require a reach without bridges, inline structures or storage".into());
        }
        let several = mesh.geometry.areas.len() > 1;
        let breach = river
            .mesh_laterals
            .iter()
            .any(|weir| weir.breach_station().is_some());
        if breach && (several || iterations.maximum > 0) {
            return Err(
                "a lateral breach requires one 2D area and zero 1D/2D iterations (plan.breach)"
                    .into(),
            );
        }
        // Pools beside the mesh laterals are admitted with the multi-area form only.
        if !several && river.pool_count() != 0 {
            return Err(
                "lateral coupling with storage-area pools requires several 2D areas (geometry.coupled_2d_multiple_areas)".into(),
            );
        }
        if several && iterations.maximum > 0 {
            return Err(
                "lateral coupling with several 2D areas requires zero 1D/2D iterations".into(),
            );
        }
        if several && mesh.areas.iter().any(|area| area.warm_seconds != 0) {
            return Err(
                "lateral coupling with several 2D areas requires no separate mesh warm-up".into(),
            );
        }

        let exchange_maps: Vec<_> = mesh
            .geometry
            .areas
            .iter()
            .zip(&mesh.boundaries)
            .map(|(area, lines)| LateralExchangeMap::new(&area.mesh, lines))
            .collect();
        let mut receivers = Vec::with_capacity(river.mesh_laterals.len());
        let mut weir_areas = Vec::with_capacity(river.mesh_laterals.len());
        let mut lateral_maps = Vec::with_capacity(river.mesh_laterals.len());
        for weir in &river.mesh_laterals {
            let index = mesh
                .geometry
                .areas
                .iter()
                .position(|area| area.name == weir.area)
                .ok_or_else(|| format!("{}: unknown receiving area {}", weir.name, weir.area))?;
            let exchange_map = &exchange_maps[index];
            receivers.push(exchange_map.receivers(
                &weir.name,
                weir.pieces.iter().map(|piece| piece.tailwater_points),
            )?);
            weir_areas.push(index);
            lateral_maps.push(LateralOutputMap::new(weir, exchange_map.edges())?);
        }
        let dss = DssIntervals::read(bundle, mesh.base_step_seconds())?;
        Ok(Self {
            river,
            mesh,
            receivers,
            weir_areas,
            iterations,
            hydrograph_seconds: dss.hydrograph_seconds,
            profile_seconds: dss.profile_seconds,
            lateral_maps,
        })
    }

    /// The number of 2D areas the reach's laterals reach.
    pub fn area_count(&self) -> usize {
        self.mesh.geometry.areas.len()
    }

    /// Shorten both the 1D reach and the 2D mesh window to `end`.
    pub fn cap_window(&mut self, bundle: &Bundle, end: Instant) -> Result<(), String> {
        self.river.cap_window(bundle, end)?;
        self.mesh.end = end;
        Ok(())
    }

    /// Sample each lateral's receiving cells from the stages of its own area.
    fn sample_all(
        &self,
        receivers: &[Vec<(usize, usize)>],
        areas: &[super::AreaRun<'_>],
        tailwater: &mut [Vec<Option<f32>>],
    ) {
        if let [area] = areas {
            sample_tailwater(&area.geometry.mesh, receivers, &area.state.stage, tailwater);
            return;
        }
        for (i, &a) in self.weir_areas.iter().enumerate() {
            sample_tailwater(
                &areas[a].geometry.mesh,
                &receivers[i..=i],
                &areas[a].state.stage,
                &mut tailwater[i..=i],
            );
        }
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
        crate::volume_balance::refuse("a plan that couples a 2D area to a 1D reach")?;
        let model = &self.mesh;
        let times = axis_within(model.start, model.end, model.output_seconds)?;
        let workers = super::worker_pool(threads)?;
        let count = model.geometry.areas.len();
        let mut areas = Vec::with_capacity(count);
        for index in 0..count {
            let mut area = model.start_area(
                index,
                times.len(),
                make_solver(),
                true,
                workers.clone(),
                None,
            )?;
            // As for a storage connection, the first DW solves use the reduced active domain
            // seeded by external boundary cells and every lateral receiving cell of the area.
            let mesh = &area.geometry.mesh;
            let mut seeds: Vec<_> = model.boundaries[index]
                .iter()
                .flat_map(|line| line.faces.iter().map(|face| face.index))
                .filter_map(|face| mesh.boundary_cell(face).map(|(cell, _)| cell))
                .chain(
                    self.receivers
                        .iter()
                        .zip(&self.weir_areas)
                        .filter(|&(_, &area)| area == index)
                        .flat_map(|(link, _)| link.iter().map(|&(_, cell)| cell)),
                )
                .collect();
            seeds.sort_unstable();
            seeds.dedup();
            area.engine.set_active_boundary_cells(seeds);
            areas.push(area);
        }
        let mut region_run = model
            .calibration
            .as_ref()
            .map(|geometry| super::regions::RegionRun::new(geometry, &mut areas));
        let mut region_hours = 0.0_f64;
        let mut scratch = AreaScratch::new(self);
        let mut states: Vec<crate::dw::Step> = Vec::with_capacity(count);
        let mut river = Engine::new(&self.river);
        let mut computation_times = Vec::with_capacity(self.river.steps + 1);
        let mut transfers = Vec::with_capacity(times.len());
        let mut coupling_retries = Vec::with_capacity(self.river.steps);
        let mut lateral_series: Vec<LateralSeries> = self
            .lateral_maps
            .iter()
            .map(|_| LateralSeries::default())
            .collect();
        // The receiving faces and cells of the crest pieces as they stand: an opening breach
        // changes the pieces of its lateral.
        let mut receivers = self.receivers.clone();
        let mut flow_by_piece: Vec<_> =
            receivers.iter().map(|link| vec![0.0; link.len()]).collect();
        let mut tailwater: Vec<_> = self
            .receivers
            .iter()
            .map(|link| vec![None; link.len()])
            .collect();
        // One culvert state per lateral with a culvert group, in lateral order, with the lateral
        // index, its area and its outlet face and cell.
        let culvert_outlets: Vec<(usize, usize, usize, usize)> = self
            .lateral_maps
            .iter()
            .enumerate()
            .filter_map(|(i, map)| {
                map.culvert_outlet
                    .map(|(face, cell)| (i, self.weir_areas[i], face, cell))
            })
            .collect();
        let mut culverts =
            vec![fast_unsteady_fd1d::lateral_mesh::MeshCulvert::default(); culvert_outlets.len()];
        let culvert_rows = |culverts: &[fast_unsteady_fd1d::lateral_mesh::MeshCulvert],
                            start: bool|
         -> Vec<Option<[f32; 5]>> {
            let mut rows = vec![None; self.river.mesh_laterals.len()];
            for (state, &(i, ..)) in culverts.iter().zip(&culvert_outlets) {
                rows[i] = if start {
                    self.river.mesh_laterals[i].culvert_start_values()
                } else {
                    Some(state.values)
                };
            }
            rows
        };
        // One gate state per lateral with a gate group, in lateral order, with the lateral index,
        // its area, each opening's outlet faces, cells and widths, and the gate invert.
        type Outlets<'a> = &'a [Vec<(usize, usize, f32)>];
        let gate_outlets: Vec<(usize, usize, Outlets<'_>, f32)> = self
            .lateral_maps
            .iter()
            .enumerate()
            .filter(|(_, map)| !map.gate_outlets.is_empty())
            .map(|(i, map)| {
                let invert = self.river.mesh_laterals[i]
                    .gate_invert()
                    .unwrap_or(f32::MIN);
                (i, self.weir_areas[i], &map.gate_outlets[..], invert)
            })
            .collect();
        let mut gates: Vec<_> = gate_outlets
            .iter()
            .map(
                |&(_, _, outlets, _)| fast_unsteady_fd1d::lateral_mesh::MeshGate {
                    tailwater: vec![0.0; outlets.len()],
                    flows: vec![0.0; outlets.len()],
                    values: [0.0; 6],
                },
            )
            .collect();
        let gate_rows = |gates: &[fast_unsteady_fd1d::lateral_mesh::MeshGate],
                         start: bool|
         -> Vec<Option<(Vec<f32>, [f32; 6])>> {
            let mut rows = vec![None; self.river.mesh_laterals.len()];
            for (state, &(i, ..)) in gates.iter().zip(&gate_outlets) {
                rows[i] = if start {
                    self.river.mesh_laterals[i]
                        .gate_start_values()
                        .map(|values| (vec![0.0; state.flows.len()], values))
                } else {
                    Some((state.flows.clone(), state.values))
                };
            }
            rows
        };
        let mut face_flows = vec![Vec::new(); count];
        let mut face_totals = Vec::<(usize, f32)>::new();
        let mut checked_flows = flow_by_piece.clone();
        let mut updated_tailwater = tailwater.clone();
        let mut initial_tailwater = tailwater.clone();
        let mut previous_residual = vec![0.0; self.receivers.len()];
        let mut errors = vec![None; self.receivers.len()];
        let mut relaxed = vec![false; self.receivers.len()];
        let weir_areas = &self.weir_areas;
        let mut record_laterals =
            |river: &Engine<'_>,
             receivers: &[Vec<(usize, usize)>],
             sections: [&[f32]; 2],
             areas: &[super::AreaRun<'_>],
             flows: &[Vec<f32>],
             culvert_values: &[Option<[f32; 5]>],
             gate_values: &[Option<(Vec<f32>, [f32; 6])>],
             cadence,
             checked: Option<(&[bool], &[f64])>| {
                for (i, (((((series, map), weir), flows), &culvert), gate)) in lateral_series
                    .iter_mut()
                    .zip(&self.lateral_maps)
                    .zip(river.mesh_laterals())
                    .zip(flows)
                    .zip(culvert_values)
                    .zip(gate_values)
                    .enumerate()
                {
                    let gate = gate
                        .as_ref()
                        .map(|(flows, values)| (flows.as_slice(), *values));
                    let area = &areas[weir_areas[i]];
                    let stages = checked
                        .filter(|(relaxed, _)| relaxed[i])
                        .map_or(&area.state.stage[..], |(_, stages)| stages);
                    series.record(
                        map,
                        weir,
                        sections,
                        (&area.geometry.mesh, stages, &receivers[i]),
                        (flows, culvert, gate, river.mesh_pipes()[i]),
                        cadence,
                    );
                }
            };
        let fd_output = river
            .run_with_mesh(|river, clock| {
                if clock.main_step == Some(1) {
                    for area in &mut areas {
                        area.volume = VolumeTally {
                            initial_storage: area.storage(),
                            book_withdrawals: area.volume.book_withdrawals,
                            ..VolumeTally::default()
                        };
                        area.output.iterations[0] = area.engine.diagnostics();
                        area.record(true, true)?;
                    }
                    if let Some(regions) = &mut region_run {
                        regions.write(0, 0.0, &areas);
                        regions.write(1, 0.0, &areas);
                    }
                    computation_times.push(model.start);
                    transfers.push(flow_by_piece.clone());
                    let sections = if self.river.params.warmup_steps == 0 {
                        [&river.zold[..], &river.qold[..]]
                    } else {
                        [&river.asm.z[..], &river.asm.q[..]]
                    };
                    record_laterals(
                        river,
                        &receivers,
                        sections,
                        &areas,
                        &flow_by_piece,
                        &culvert_rows(&culverts, true),
                        &gate_rows(&gates, true),
                        [true; 3],
                        None,
                    );
                }
                for i in river.advance_mesh_breaches(clock)? {
                    receivers[i] = piece_receivers(
                        &self.river.mesh_laterals[i],
                        &self.receivers[i],
                        &river.mesh_laterals()[i],
                    );
                    flow_by_piece[i] = vec![0.0; receivers[i].len()];
                    tailwater[i] = vec![None; receivers[i].len()];
                }
                self.sample_all(&receivers, &areas, &mut tailwater);
                // A breach that is still a pipe discharges against the cell behind its station.
                for (i, pipe) in river.mesh_pipes_mut().iter_mut().enumerate() {
                    if let Some((_, cell)) = self.lateral_maps[i].breach_outlet {
                        pipe.tailwater = areas[self.weir_areas[i]].state.stage[cell] as f32;
                    }
                }
                // A culvert discharges against the held stage of its outlet cell.
                for (state, &(_, a, _, cell)) in culverts.iter_mut().zip(&culvert_outlets) {
                    state.tailwater = areas[a].state.stage[cell] as f32;
                }
                // So does each gate opening, against the width-weighted held stage of the cells
                // its span crosses that stand above the gate invert (all of them when none
                // does), as HEC-RAS 7.0.2 reports it.
                for (state, &(_, a, outlets, invert)) in gates.iter_mut().zip(&gate_outlets) {
                    for (tail, pieces) in state.tailwater.iter_mut().zip(outlets) {
                        let stage = |cell: usize| areas[a].state.stage[cell] as f32;
                        *tail = opening_tailwater(pieces, stage, invert);
                    }
                }
                let elapsed = clock
                    .main_step
                    .map_or(0, |step| step as i64 * model.base_step_seconds());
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
                let iteration =
                    loop {
                        let iteration = river.step_with_mesh_exchange(
                            clock,
                            &tailwater,
                            &mut flow_by_piece,
                            &mut culverts,
                            &mut gates,
                        )?;
                        scratch.transfers(
                            &receivers,
                            &flow_by_piece,
                            &mut face_totals,
                            &mut face_flows,
                        );
                        // The culvert flow enters its outlet cell through the receiving face of
                        // the tailwater interval that holds the barrels.
                        let culvert_faces = culverts
                            .iter()
                            .zip(&culvert_outlets)
                            .map(|(state, &(_, a, face, _))| (a, face, state.values[0]));
                        // Each gate opening's flow enters through the receiving faces of the
                        // tailwater intervals its span crosses, shared by width.
                        let gate_faces = gates.iter().zip(&gate_outlets).flat_map(
                            |(state, &(_, a, outlets, _))| {
                                state
                                    .flows
                                    .iter()
                                    .zip(outlets)
                                    .flat_map(move |(&q, pieces)| {
                                        let width: f32 = pieces.iter().map(|piece| piece.2).sum();
                                        pieces.iter().map(move |&(face, _, share)| {
                                            let q = if pieces.len() == 1 {
                                                q
                                            } else {
                                                q * (share / width)
                                            };
                                            (a, face, q)
                                        })
                                    })
                            },
                        );
                        let pipe_faces =
                            river
                                .mesh_pipes()
                                .iter()
                                .enumerate()
                                .filter_map(|(i, pipe)| {
                                    let (face, _) = self.lateral_maps[i].breach_outlet?;
                                    Some((self.weir_areas[i], face, pipe.flow))
                                });
                        for (a, face, q) in culvert_faces.chain(gate_faces).chain(pipe_faces) {
                            let q = f64::from(q);
                            if q == 0.0 {
                                continue;
                            }
                            match face_flows[a].iter_mut().find(|entry| entry.0 == face) {
                                Some(entry) => entry.1 += q,
                                None => face_flows[a].push((face, q)),
                            }
                        }
                        states.clear();
                        for (area, flows) in areas.iter_mut().zip(&face_flows) {
                            states.push(
                                area.advance(elapsed as f64, seconds, None, flows)
                                    .map_err(Refusal::invalid)?,
                            );
                        }
                        let Some((stage, exact_stage, discharge)) = saved.as_ref() else {
                            break iteration;
                        };
                        if retries == maximum {
                            break iteration;
                        }
                        // Retries are admitted with a single area only (see `read_equation`).
                        let area = &mut areas[0];
                        let state = &states[0];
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
                            break iteration;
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
                for (((weir, link), tail), &a) in river
                    .mesh_laterals()
                    .iter()
                    .zip(&receivers)
                    .zip(&tailwater)
                    .zip(&self.weir_areas)
                {
                    let (faces, wetted) = wetted_weir_faces(weir, link, &river.asm.z, tail);
                    areas[a].forcing.record_connection_velocities(
                        faces,
                        &states[a].discharge,
                        &wetted,
                    );
                }
                if clock.main_step.is_some() && (base || hydrograph || profile) {
                    // Relaxed tailwater is sampled from the single area's trial stages.
                    record_laterals(
                        river,
                        &receivers,
                        [&river.asm.z[..], &river.asm.q[..]],
                        &areas,
                        &flow_by_piece,
                        &culvert_rows(&culverts, false),
                        &gate_rows(&gates, false),
                        [base, hydrograph, profile],
                        Some((&relaxed[..], &states[0].stage[..])),
                    );
                }
                if clock.main_step.is_some() {
                    for (((flows, weir), pipe), &a) in flow_by_piece
                        .iter()
                        .zip(river.mesh_laterals())
                        .zip(river.mesh_pipes())
                        .zip(&self.weir_areas)
                    {
                        let total = structure_transfer(
                            weir.pieces.iter().map(|piece| piece.tailwater_points),
                            flows,
                        ) + pipe.flow;
                        let volume = f64::from(total) * seconds;
                        if total > 0.0 {
                            areas[a].volume.internal_inflow += volume;
                        } else {
                            areas[a].volume.internal_outflow -= volume;
                        }
                    }
                    for (state, &(_, a, ..)) in culverts.iter().zip(&culvert_outlets) {
                        let volume = f64::from(state.values[0]) * seconds;
                        if volume > 0.0 {
                            areas[a].volume.internal_inflow += volume;
                        } else {
                            areas[a].volume.internal_outflow -= volume;
                        }
                    }
                    // A gate group's volume is booked from its signed total, as one structure.
                    for (state, &(_, a, ..)) in gates.iter().zip(&gate_outlets) {
                        let volume = f64::from(state.values[0]) * seconds;
                        if volume > 0.0 {
                            areas[a].volume.internal_inflow += volume;
                        } else {
                            areas[a].volume.internal_outflow -= volume;
                        }
                    }
                    for (area, state) in areas.iter_mut().zip(&states) {
                        area.volume.accept(
                            &area.forcing,
                            &area.state,
                            state,
                            &area.sources,
                            elapsed as f64,
                            area.controls,
                        );
                    }
                }
                for (area, state) in areas.iter_mut().zip(states.drain(..)) {
                    area.state = state;
                    area.last_step_seconds = seconds;
                    area.forcing.accept_flow_stages();
                }
                // A warm-up step sets the rates of the first row but adds nothing to the totals,
                // as in a 2D-only run.
                if let Some(regions) = &mut region_run {
                    let hours = clock.main_step.map_or(0.0, |_| seconds / 3600.0);
                    region_hours += hours;
                    regions.step(&areas, hours);
                    if clock.main_step.is_some() {
                        for (slot, due) in [base, hydrograph].into_iter().enumerate() {
                            if due {
                                regions.write(slot, region_hours, &areas);
                            }
                        }
                    }
                }
                if clock.main_step.is_some() {
                    coupling_retries.push(retries);
                    for area in &mut areas {
                        area.output.iterations.push(area.engine.diagnostics());
                        area.record_summary(elapsed);
                    }
                    computation_times.push(model.start + elapsed);
                    if base || hydrograph {
                        for area in &mut areas {
                            area.record(base, hydrograph)?;
                        }
                    }
                    if base {
                        transfers.push(flow_by_piece.clone());
                    }
                }
                Ok(iteration)
            })
            .map_err(|error| error.to_string())?;

        let breach_starts = (0..self.river.mesh_laterals.len())
            .map(|i| {
                let seconds = river.mesh_breach_started_at(i)?;
                Some(BreachStart::new(model.start, seconds))
            })
            .collect();
        // Native sums the areas in float64, in area order.
        let sum = |value: &dyn Fn(&super::AreaRun<'_>) -> f64| {
            areas
                .iter()
                .map(value)
                .reduce(|a, b| a + b)
                .unwrap_or_default()
        };
        let internal_inflow_ft3 = sum(&|area| area.volume.internal_inflow);
        let area_volumes = fast_unsteady_fd1d::report::CoupledAreaVolumes {
            start: sum(&|area| area.volume.initial_storage),
            end: sum(&|area| area.storage()),
            boundary_in: sum(&|area| area.volume.flux_in),
            boundary_out: sum(&|area| area.volume.flux_out),
        };
        let mut outputs = Vec::with_capacity(count);
        for mut area in areas {
            area.output.volume_accounting = area.volume.finish(area.storage());
            outputs.push(area.output);
        }
        let mesh = Output {
            step_seconds: vec![model.base_step_seconds() as f32; times.len()],
            times,
            computation_times,
            storage_connection: Vec::new(),
            mesh_links: Vec::new(),
            mesh_link_steps: Vec::new(),
            same_mesh_steps: Vec::new(),
            pool_results: None,
            areas: outputs,
            calibration_regions: region_run.map(super::regions::RegionRun::finish),
            warmup: None,
        };
        Ok(LateralCoupledOutput {
            river: fd_output,
            mesh,
            transfers,
            coupling_retries,
            lateral_series,
            breach_starts,
            internal_inflow_ft3,
            internal_outflow_ft3: 0.0,
            area_volumes,
        })
    }
}

/// The receiving face and cell of each crest piece of an opened weir. Every piece lies on a
/// tailwater interval that a piece of the `closed` weir, with receivers `link`, also crosses.
fn piece_receivers(
    closed: &LateralMesh,
    link: &[(usize, usize)],
    opened: &LateralMesh,
) -> Vec<(usize, usize)> {
    let receiver = |points: [usize; 2]| {
        let i = closed
            .pieces
            .iter()
            .position(|piece| piece.tailwater_points == points)
            .expect("the closed crest crosses every tailwater interval");
        link[i]
    };
    let pieces = opened.pieces.iter();
    pieces
        .map(|piece| receiver(piece.tailwater_points))
        .collect()
}

/// The tailwater of one gate opening into a 2D area: the width-weighted stage of the cells its
/// span crosses (`(face, cell, width)` pieces), over the cells above the gate `invert`, or over
/// all of them when none is. On Muncie RS 7300 an 8 ft opening at 3600 (3.85 ft over cell 538,
/// 4.15 ft over cell 591) reports HEC-RAS 7.0.2's tailwater within 0.001 ft (median), and cell
/// 538 alone while cell 591 is below the 929.5 ft invert.
#[allow(clippy::unnecessary_lazy_evaluations)]
fn opening_tailwater(
    pieces: &[(usize, usize, f32)],
    stage: impl Fn(usize) -> f32,
    invert: f32,
) -> f32 {
    if let [(_, cell, _)] = pieces {
        return stage(*cell);
    }
    let weighted = |above: bool| {
        let (mut sum, mut width) = (0.0f32, 0.0f32);
        for &(_, cell, share) in pieces {
            let z = stage(cell);
            if !above || z > invert {
                sum += share * z;
                width += share;
            }
        }
        (width > 0.0).then(|| sum / width)
    };
    weighted(true)
        .or_else(|| weighted(false))
        .unwrap_or_else(|| stage(pieces[0].1))
}

/// Per-area copies of the lateral receivers and piece flows. With one area the receivers and
/// flows are used as they are, so the single-area exchange is unchanged.
struct AreaScratch {
    /// Lateral indices of each area, in lateral order.
    weirs: Vec<Vec<usize>>,
    receivers: Vec<Vec<Vec<(usize, usize)>>>,
    flows: Vec<Vec<Vec<f32>>>,
}

impl AreaScratch {
    fn new(model: &LateralCoupledModel) -> Self {
        let count = model.mesh.geometry.areas.len();
        let mut weirs = vec![Vec::new(); count];
        for (i, &a) in model.weir_areas.iter().enumerate() {
            weirs[a].push(i);
        }
        let receivers = weirs
            .iter()
            .map(|list| list.iter().map(|&i| model.receivers[i].clone()).collect())
            .collect();
        let flows = weirs
            .iter()
            .map(|list| {
                list.iter()
                    .map(|&i| vec![0.0; model.receivers[i].len()])
                    .collect()
            })
            .collect();
        Self {
            weirs,
            receivers,
            flows,
        }
    }

    /// Each area's receiving-face transfers, summed by first encounter in lateral order.
    fn transfers(
        &mut self,
        receivers: &[Vec<(usize, usize)>],
        flows: &[Vec<f32>],
        totals: &mut Vec<(usize, f32)>,
        face_flows: &mut [Vec<(usize, f64)>],
    ) {
        if let [only] = face_flows {
            face_transfers(receivers, flows, totals, only);
            return;
        }
        for (a, out) in face_flows.iter_mut().enumerate() {
            for (copy, &i) in self.flows[a].iter_mut().zip(&self.weirs[a]) {
                copy.copy_from_slice(&flows[i]);
            }
            face_transfers(&self.receivers[a], &self.flows[a], totals, out);
        }
    }
}

impl LateralCoupledModel {
    fn check_transfers(
        &self,
        river: &Engine<'_>,
        tailwater: &[Vec<Option<f32>>],
        flows: &mut [Vec<f32>],
    ) {
        for ((weir, tailwater), flows) in self.river.mesh_laterals.iter().zip(tailwater).zip(flows)
        {
            for (index, flow) in flows.iter_mut().enumerate().take(weir.pieces.len()) {
                *flow = weir.hydraulics_in(index, &river.zold, tailwater).0;
            }
        }
    }
}

#[cfg(test)]
mod gate_tailwater {
    use super::opening_tailwater;

    #[test]
    fn one_cell_is_its_stage_and_several_are_weighted_above_the_invert() {
        let stages = [933.25_f32, 929.0, 934.1];
        let stage = |cell: usize| stages[cell];
        assert_eq!(opening_tailwater(&[(7, 0, 8.0)], stage, 929.5), 933.25);
        // Cell 1 below the invert: the other cell alone.
        let one = opening_tailwater(&[(7, 0, 3.85), (8, 1, 4.15)], stage, 929.5);
        assert!((one - 933.25).abs() < 1e-4, "{one}");
        // Both above it: weighted by width.
        let both = opening_tailwater(&[(7, 2, 3.85), (8, 0, 4.15)], stage, 929.5);
        let expected = (3.85 * 934.1 + 4.15 * 933.25) / 8.0;
        assert!((both - expected).abs() < 1e-3, "{both} {expected}");
        // Neither above it: weighted over all.
        let low = opening_tailwater(&[(7, 1, 4.0), (8, 1, 4.0)], stage, 935.0);
        assert_eq!(low, 929.0);
    }
}
