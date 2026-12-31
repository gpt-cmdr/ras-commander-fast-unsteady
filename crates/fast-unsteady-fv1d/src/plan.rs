//! Bundle-to-results path for wet, fixed-step Q1D plans.

use crate::arithmetic::Arithmetic;
use crate::boundary::{self, Boundary};
use crate::clock::{Schedule, StepTime};
use crate::continuity::IterationLimits;
use crate::crossing::read_crossings;
use crate::crossing_output::CrossingOutput;
use crate::grid::Grid;
use crate::initial::FaceProfile;
use crate::node_envelope::NodeEnvelope;
use crate::pool::{HagerWeir, attach_lateral_pool};
use crate::pool_output::{PoolOutput, PoolSample};
use crate::step::{CrossingStep, LateralStep, WetStep, WetStepSolution, WetStepState};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::engine::Output;
use fast_unsteady_fd1d::htab::{read_xs_property, read_xs_tables};
use fast_unsteady_fd1d::outputs::{OutputSpec, reach_volume_crossings};
use fast_unsteady_fd1d::report::volume_accounting_with_storage;
use fast_unsteady_fd1d::steady::XGeometry;
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::bench_window::Progress;
use fast_unsteady_results::phases::{self, Phase};
use fast_unsteady_results::time::{Instant as SimInstant, parse_datetime, parse_interval};
use fast_unsteady_results::{CellStages, DssBlocks, ResultsTree, Values1d, computed_fv1d_through};
use std::time::{Duration, Instant};

pub struct PlanResult {
    pub tree: ResultsTree,
    pub hydraulic_time: Duration,
    pub simulation_steps: usize,
    pub warmup_steps: usize,
    pub solves: usize,
}

/// The reach state and clock for a coupled trial. Each repeat starts at the same accepted state.
pub struct MeshTrial<'a> {
    pub river: &'a WetStep<'a>,
    pub previous: &'a WetStepState,
    pub time: StepTime,
    pub main_step: Option<usize>,
}

/// Connects the existing FV plan clock and result writer to a mesh exchange driver.
pub trait MeshLateral {
    fn initialize(&mut self, face_stages_ft: &[f32]) -> Result<(), String>;
    fn record_main_start(&mut self, stages_ft: &[f32], flows_cfs: &[f32]) -> Result<(), String>;
    fn advance(
        &mut self,
        trial: MeshTrial<'_>,
        solver: &mut dyn LinearSolver,
    ) -> Result<WetStepSolution, String>;
    fn record_river_balance(&mut self, river: &Output);
}

/// Runs a validated lateral mesh route with the standalone FV startup, clock and output sampling.
/// The caller supplies the validated structure and 2D inputs it consumes.
pub fn solve_mesh_lateral(
    bundle: &Bundle,
    solver: &mut dyn LinearSolver,
    coupling: &mut dyn MeshLateral,
) -> Result<PlanResult, String> {
    solve_mesh_lateral_with_stop(bundle, solver, coupling, None)
}

/// [`solve_mesh_lateral`] stopping early at `stop_end` when set.
pub fn solve_mesh_lateral_with_stop(
    bundle: &Bundle,
    solver: &mut dyn LinearSolver,
    coupling: &mut dyn MeshLateral,
    stop_end: Option<SimInstant>,
) -> Result<PlanResult, String> {
    solve_plan(bundle, solver, false, Some(coupling), stop_end, false)
}

/// Runs the supported finite-volume plan and constructs its HDF results tree.
pub fn solve(bundle: &Bundle, solver: &mut dyn LinearSolver) -> Result<PlanResult, String> {
    solve_with_stop(bundle, solver, None)
}

/// [`solve`] stopping early at `stop_end` when set.
pub fn solve_with_stop(
    bundle: &Bundle,
    solver: &mut dyn LinearSolver,
    stop_end: Option<SimInstant>,
) -> Result<PlanResult, String> {
    solve_plan(bundle, solver, false, None, stop_end, false)
}

/// Runs a native-bundle crossing comparison through the experimental FV coupling.
pub fn solve_crossings(
    bundle: &Bundle,
    solver: &mut dyn LinearSolver,
) -> Result<PlanResult, String> {
    solve_crossings_with_stop(bundle, solver, None)
}

/// [`solve_crossings`] stopping early at `stop_end` when set.
pub fn solve_crossings_with_stop(
    bundle: &Bundle,
    solver: &mut dyn LinearSolver,
    stop_end: Option<SimInstant>,
) -> Result<PlanResult, String> {
    solve_plan(bundle, solver, true, None, stop_end, false)
}

/// Explicitly opt in to scalar arithmetic and faer for a standalone downstream stage.
/// No native accuracy grade applies. Coupled and custom solvers retain their existing guard.
#[cfg(feature = "faer")]
pub fn solve_faer_with_stage(bundle: &Bundle, crossings: bool) -> Result<PlanResult, String> {
    solve_faer_stage_with_stop(bundle, crossings, None)
}

/// [`solve_faer_with_stage`] stopping early at `stop_end` when set.
#[cfg(feature = "faer")]
pub fn solve_faer_stage_with_stop(
    bundle: &Bundle,
    crossings: bool,
    stop_end: Option<SimInstant>,
) -> Result<PlanResult, String> {
    solve_plan(
        bundle,
        &mut crate::DefaultSolver::default(),
        crossings,
        None,
        stop_end,
        true,
    )
}

/// The encroachment feature in `caps`, as a refusal message, whatever its support class.
///
/// `solve_plan` acts on the report's refusals only. The FV solver reads the property tables as
/// they are and has no encroachment qualification, so it refuses the encroachment keys even if
/// the bundle report later classifies a form of them as supported for the FD path.
fn encroachment_refusal(
    caps: &fast_unsteady_bundle::capability::CapabilityReport,
) -> Option<String> {
    caps.features
        .iter()
        .find(|f| fast_unsteady_bundle::capability::is_encroachment_key(&f.key))
        .map(|f| format!("{}: {}", f.key, f.detail))
}

fn solve_plan(
    bundle: &Bundle,
    solver: &mut dyn LinearSolver,
    rated: bool,
    mut mesh: Option<&mut dyn MeshLateral>,
    stop_end: Option<SimInstant>,
    allow_faer_stage: bool,
) -> Result<PlanResult, String> {
    let model_phase = phases::enter(Phase::Model);
    let caps = fast_unsteady_bundle::capability::assess(bundle)?;
    if let Some(refused) = caps.refusals().find(|feature| {
        let key = feature.key.as_str();
        !(rated && key == "geometry.structures"
            || mesh.is_some()
                && matches!(
                    key,
                    "geometry.structures"
                        | "geometry.2d_flow_areas"
                        | "geometry.bc_lines"
                        | "geometry.2d_mesh_authoring"
                ))
    }) {
        return Err(format!("{}: {}", refused.key, refused.detail));
    }
    if let Some(refused) = encroachment_refusal(&caps) {
        return Err(refused);
    }
    let lateral = mesh.is_none()
        && caps
            .features
            .iter()
            .any(|feature| feature.key == "geometry.fv_lateral_pool");
    let plan = &bundle.summary.plan;
    let parameters = &bundle.summary.plan_parameters;
    if parameters.get("1D Methodology").and_then(|v| v.as_text()) != Some("Finite Volume")
        || parameters.get("1D Theta").and_then(|v| v.as_f64()) != Some(1.0)
        || parameters.get("HDF Write Warmup").and_then(|v| v.as_text()) == Some("True")
    {
        return Err("Q1D results require a theta-one FV plan with warm-up output disabled".into());
    }
    let comp_s = parse_interval(&plan.computation_interval)?;
    let out_s = parse_interval(&plan.output_interval)?;
    if out_s % comp_s != 0 {
        return Err("Q1D output interval must be a multiple of the computation interval".into());
    }
    let stride = (out_s / comp_s) as usize;
    let grid = Grid::read(&bundle.h5)?;
    let grid = if lateral {
        attach_lateral_pool(bundle, grid)?
    } else if mesh.is_some() {
        grid.with_coupled_terminal_storage(&bundle.h5)?
    } else {
        grid
    };
    let crossing = if rated {
        let crossings = read_crossings(bundle, &grid).map_err(|e| e.to_string())?;
        let structures = bundle.h5.shape("Geometry/Structures/Attributes")?;
        if lateral
            || crossings.is_empty()
            || structures.as_deref() != Some(&[crossings.len() as u64])
        {
            return Err("Q1D crossing comparison requires only bridges and culverts".into());
        }
        crossings
    } else {
        Vec::new()
    };
    let geometry_path = &bundle.summary.execution_sidecar.path;
    let geometry = if rated {
        XGeometry::read_with_crossings(geometry_path)
    } else {
        XGeometry::read_with_lateral(geometry_path, lateral || mesh.is_some())
    }
    .map_err(|e| e.to_string())?;
    let boundaries = boundary::read(&bundle.h5, &grid)?;
    let prescribed_stage = boundaries
        .iter()
        .any(|bc| matches!(bc, Some(Boundary::StageHydrograph { .. })));
    if prescribed_stage
        && !allow_faer_stage
        && !Arithmetic::for_linked_mkl(true, solver.name()).is_native()
    {
        return Err("FV downstream stage hydrographs require linked oneMKL or the standalone faer stage opt-in".into());
    }
    let mut schedule = Schedule::read(&bundle.summary)?;
    if let Some(cap_end) = stop_end {
        let start = parse_datetime(&plan.simulation_start)?;
        schedule.cap_window(start, cap_end)?;
    }
    let weir = lateral.then(|| HagerWeir::read(bundle)).transpose()?;
    let mut pool_output = lateral.then(|| PoolOutput::read(bundle)).transpose()?;
    let mut crossing_output = rated
        .then(|| CrossingOutput::read(bundle, &crossing))
        .transpose()?;
    let mut crossing_samples = Vec::<[f32; 3]>::new();
    let (profile, steady_pool_flow) = if let Some(weir) = &weir {
        weir.computed_profile(bundle, grid.initial_pool_stage_ft().unwrap() as f32)?
    } else if rated {
        (FaceProfile::computed_with_crossings(bundle)?, 0.0)
    } else if mesh.is_some() {
        (FaceProfile::computed_with_dry_mesh_laterals(bundle)?, 0.0)
    } else {
        (FaceProfile::computed(bundle)?, 0.0)
    };
    let cell_stages = if rated {
        profile.cell_stages_with_crossings(&grid, &crossing)?
    } else {
        profile.cell_stages(&grid)?
    };
    let velocities = if mesh.is_some() {
        profile.mesh_velocities_ft_s(&grid, bundle)?
    } else {
        profile.velocities_ft_s(&grid)?
    };
    let mut state = WetStepState::starting(cell_stages, velocities);
    let step = WetStep {
        grid: &grid,
        geometry: &geometry,
        boundaries: &boundaries,
        iteration: IterationLimits::read(&bundle.summary)?,
        gravity_ft_s2: 32.174,
    };
    drop(model_phase);
    let session_phase = phases::enter(Phase::Session);
    step.prepare_solver(solver)?;
    let n = grid.faces().len();
    let ghost_cells: Vec<_> = grid
        .faces()
        .iter()
        .enumerate()
        .filter_map(|(face, f)| match (f.upstream, f.downstream) {
            (Some(cell), None) | (None, Some(cell)) => Some((cell, face)),
            _ => None,
        })
        .collect();
    let cells_per_row = grid.cells().len() + ghost_cells.len();
    let tables = read_xs_tables(&bundle.h5, n).map_err(|e| e.to_string())?;
    let spec = OutputSpec::read(bundle, &tables, comp_s, n).map_err(|e| e.to_string())?;
    let ch = read_xs_property(&bundle.h5, "SLGCH", n).map_err(|e| e.to_string())?;
    let ob = read_xs_property(&bundle.h5, "SLGV", n).map_err(|e| e.to_string())?;
    let volume = |wse: &[f32]| {
        grid.reach_extents()
            .iter()
            .map(|&(first, last)| {
                f64::from(reach_volume_crossings(
                    &tables,
                    &ch,
                    &ob,
                    first,
                    last,
                    wse,
                    |i| crossing.iter().any(|item| item.faces[0] == i),
                ))
            })
            .sum()
    };
    let mut wse = as_f32(&profile.elevation_ft);
    let mut flow = as_f32(&profile.discharge_cfs);
    if let Some(mesh) = mesh.as_deref_mut() {
        mesh.initialize(&wse)?;
    }
    let mut node_envelope = NodeEnvelope::new(&wse, &flow);
    let mut envelope = (wse.clone(), flow.clone());
    let starting_faces = weir.as_ref().map(|_| wse.clone());
    let energy = weir
        .as_ref()
        .map(|weir| weir.starting_energy_heads(&geometry, &wse, &flow))
        .transpose()?;
    let lateral_step = weir
        .as_ref()
        .zip(starting_faces.as_deref())
        .zip(energy.as_deref())
        .map(|((weir, starting_faces), energy)| LateralStep {
            weir,
            starting_face_stage_ft: starting_faces,
            starting_energy_heads_ft: energy,
        });
    let mut out = Output::default();
    out.start_wse = [wse.clone(), Vec::new()];
    out.start_q = [flow.clone(), Vec::new()];
    out.last_iteration = vec![0; n];
    out.max_iteration = vec![0; n];
    let mut channel: Vec<_> = tables
        .iter()
        .zip(wse.iter().zip(&flow))
        .map(|(t, (&z, &q))| {
            let p = t.eval(z).unwrap_or_default();
            if p.a1 > 0.0 { q / p.a1 } else { 0.0 }
        })
        .collect();
    let mut total = vec![0.0; n];
    let mut error = 0.0;
    let mut starts = true;
    let mut time = Duration::ZERO;
    let mut cum_volume = vec![0.0; n];
    let mut cell_history = Vec::new();
    let mut storage_volume = lateral.then_some([0.0; 2]);
    let mut distribution_scratch = [vec![0.0; spec.slices], vec![0.0; spec.slices]];
    out.fd_max = vec![0.0; spec.fdist.len() * spec.slices];
    out.fd_min = vec![3.4e38; spec.fdist.len() * spec.slices];

    if prescribed_stage {
        out.volume_start = volume(&wse);
    }
    let mut progress: Option<Progress> = None;
    let mut warmup_guard: Option<fast_unsteady_results::bench_window::WarmupGuard> = None;
    for (step_index, input) in schedule.steps().enumerate() {
        if input.warmup && warmup_guard.is_none() {
            warmup_guard = Some(fast_unsteady_results::bench_window::enter_warmup());
        }
        if !input.warmup && starts {
            warmup_guard = None;
            if !prescribed_stage {
                out.volume_start = volume(&wse);
            }
            if let Some((pool, lateral)) = pool_output.as_mut().zip(lateral_step) {
                let stage = state.cell_stage_ft[0] as f32;
                storage_volume.as_mut().unwrap()[0] = pool.summary_volume_acre_ft(stage);
                pool.record(
                    lateral.weir,
                    PoolSample {
                        headwater_stage_ft: &wse,
                        headwater_flow_cfs: lateral.weir.headwater_flows(&flow),
                        assembly_stage_ft: stage,
                        previous_stage_ft: stage,
                        accepted_stage_ft: stage,
                        elapsed_days: 0.0,
                    },
                    lateral.starting_energy_heads_ft,
                    steady_pool_flow,
                    [true; 3],
                );
            }
            if let Some(output) = &mut crossing_output {
                let initial = crossing
                    .iter()
                    .enumerate()
                    .map(|(i, item)| {
                        let [up, down] = item.faces;
                        let q = crossing_samples.get(i).map_or(flow[up], |sample| sample[0]);
                        [q, wse[up], wse[down]]
                    })
                    .collect::<Vec<_>>();
                output.record(&initial, [true; 3]);
            }
            if let Some(mesh) = mesh.as_deref_mut() {
                mesh.record_main_start(&wse, &flow)?;
            }
            record(
                &mut out,
                &spec,
                stride,
                0,
                ReportedStep {
                    wse: &wse,
                    flow: &flow,
                    // After warm-up, native's first envelope update reads the
                    // last warm-up step's node values.
                    envelope_wse: &envelope.0,
                    envelope_flow: &envelope.1,
                    total: &total,
                    channel: &channel,
                    volume: &cum_volume,
                    error,
                },
                &mut distribution_scratch,
            );
            record_cells(&mut cell_history, &state, &ghost_cells, &boundaries, 0.0);
            starts = false;
            progress = Some(Progress::start(schedule.simulation_seconds())?);
        }
        let start = Instant::now();
        let next = if let Some(mesh) = mesh.as_deref_mut() {
            mesh.advance(
                MeshTrial {
                    river: &step,
                    previous: &state,
                    time: input,
                    main_step: (!input.warmup).then_some(out.steps + 1),
                },
                solver,
            )
        } else if rated {
            step.advance_with_crossings(
                solver,
                &state,
                input.dt_seconds,
                input.elapsed_hours,
                CrossingStep {
                    crossings: &crossing,
                    starting_discharge_cfs: &profile.discharge_cfs,
                    warmup_weight: schedule.warmup_rating_weight(step_index + 1),
                },
            )
        } else {
            step.advance_with_pool(
                solver,
                &state,
                input.dt_seconds,
                input.elapsed_hours,
                lateral_step,
            )
        }
        .map_err(|e| format!("Q1D step {}: {e}", step_index + 1))?;
        crossing_samples = next.crossing_samples;
        time += start.elapsed();
        let previous_pool_stage = lateral.then(|| state.cell_stage_ft[0] as f32);
        state = next.state;
        wse = as_f32(&next.face_stage_ft);
        flow = as_f32(&next.face_discharge_cfs);
        envelope = node_envelope.advance(&crossing, &next.crossing_pass_values, &wse, &flow);
        total = as_f32(&state.face_velocity_ft_s);
        channel.fill(0.0);
        error = next.stage_change_ft as f32;
        if out.solves == 0 {
            out.start_wse[1] = wse.clone();
            out.start_q[1] = flow.clone();
        }
        out.solves += next.solves;
        if !input.warmup || prescribed_stage {
            let dt_hours = input.dt_seconds / 3600.0;
            let (flux_hours, error_seconds) = if prescribed_stage || lateral {
                // The boundary summary uses the float32 time increment in hours.
                let hours = dt_hours as f32;
                (f64::from(hours), hours * 3600.0)
            } else {
                (dt_hours, input.dt_seconds as f32)
            };
            for (i, &q) in flow.iter().enumerate() {
                if !input.warmup {
                    cum_volume[i] += f64::from(q) * input.dt_seconds;
                }
                let flux = if lateral {
                    (f64::from(q) * f64::from(error_seconds)) / 43_560.0
                } else {
                    ((3600.0 * f64::from(q)) * flux_hours) / 43_560.0
                };
                let error_flux = f64::from(q * error_seconds / 43_560.0);
                match boundaries[i] {
                    Some(Boundary::FlowHydrograph { .. }) => {
                        out.flux_in += flux;
                        out.bc_in_af += error_flux;
                    }
                    Some(Boundary::NormalDepth { .. } | Boundary::StageHydrograph { .. }) => {
                        out.flux_out += flux;
                        out.bc_out_af += error_flux;
                    }
                    None => {}
                }
            }
        }
        if input.warmup {
            out.warmup_steps += 1;
            continue;
        }
        out.steps += 1;
        out.last_iteration[0] += 1;
        if next.stage_change_ft >= step.iteration.tolerance_ft {
            out.max_iteration[0] += 1;
        }
        let index = out.steps;
        let cadence = [
            index.is_multiple_of(stride),
            index.is_multiple_of(spec.hydro_stride),
            index.is_multiple_of(spec.profile_stride),
        ];
        if let Some(output) = &mut crossing_output {
            output.record(&crossing_samples, cadence);
        }
        if let Some((pool, lateral)) = pool_output.as_mut().zip(lateral_step) {
            pool.record(
                lateral.weir,
                PoolSample {
                    headwater_stage_ft: &wse,
                    headwater_flow_cfs: [next.lateral_headwater_flow_cfs.unwrap(); 2],
                    assembly_stage_ft: next.pool_assembly_stage_ft.unwrap(),
                    previous_stage_ft: previous_pool_stage.unwrap(),
                    accepted_stage_ft: state.cell_stage_ft[0] as f32,
                    elapsed_days: (input.elapsed_hours as f32) / 24.0,
                },
                lateral.starting_energy_heads_ft,
                steady_pool_flow,
                cadence,
            );
        }
        record(
            &mut out,
            &spec,
            stride,
            index,
            ReportedStep {
                wse: &wse,
                flow: &flow,
                envelope_wse: &envelope.0,
                envelope_flow: &envelope.1,
                total: &total,
                channel: &channel,
                volume: &cum_volume,
                error,
            },
            &mut distribution_scratch,
        );
        record_cells(
            &mut cell_history,
            &state,
            &ghost_cells,
            &boundaries,
            input.elapsed_hours,
        );
        if let Some(p) = &mut progress {
            p.step(input.elapsed_hours, input.dt_seconds);
        }
    }
    if let Some(p) = progress {
        p.finish();
    }
    if starts {
        return Err("Q1D output requires at least one simulation time step".into());
    }
    out.volume_end = volume(&wse);
    if let Some(mesh) = mesh {
        mesh.record_river_balance(&out);
    }
    if let Some(pool) = &pool_output {
        storage_volume.as_mut().unwrap()[1] =
            pool.summary_volume_acre_ft(state.cell_stage_ft[0] as f32);
    }
    let day_axis: Vec<_> = std::iter::once(0.0)
        .chain(
            schedule
                .steps()
                .filter(|s| !s.warmup)
                .map(|s| (s.elapsed_hours as f32) / 24.0),
        )
        .collect();
    let envelope = |series: &[(f32, f32, usize)]| {
        series
            .iter()
            .map(|&(a, b, i)| (a, b, day_axis[i]))
            .collect()
    };
    let velocities = |series: &[(f32, f32, f32, usize)]| {
        series
            .iter()
            .map(|&(v, z, q, i)| (v, z, q, day_axis[i]))
            .collect()
    };
    let values = Values1d {
        wse: &out.wse,
        flow: &out.flow,
        flow_volume: &out.flow_volume,
        flow_lateral: &[],
        iterations: &out.iterations,
        iteration_error: &out.iteration_error,
        row_hours: &[],
        base_rows: &[],
        row_step_s: &[],
        node_names: &[],
        start_wse: [&out.start_wse[0], &out.start_wse[1]],
        start_q: [&out.start_q[0], &out.start_q[1]],
        max_ws: envelope(&out.max_ws),
        min_ws: envelope(&out.min_ws),
        max_q: envelope(&out.max_q),
        min_q: envelope(&out.min_q),
        vch: &out.vch,
        vtot: &out.vtot,
        max_vel: velocities(&out.max_vel),
        min_vel: velocities(&out.min_vel),
        fd_max: &out.fd_max,
        fd_min: &out.fd_min,
        last_iteration: &out.last_iteration,
        max_iteration: &out.max_iteration,
        max_wsel_error: 0.0,
        volume: volume_accounting_with_storage(&out, storage_volume),
        storage: Vec::new(),
        storage_connections: Vec::new(),
        pump: None,
        lateral_weir: None,
        additional_lateral_weirs: Vec::new(),
        dss: Some(DssBlocks {
            hydro_pointers: &spec.hydro_pointers,
            hydro_sections: &spec.hydro_sections,
            hydro_stride: spec.hydro_stride,
            hydro_wse: &out.hydro_wse,
            hydro_flow: &out.hydro_flow,
            hydro_volume: &out.hydro_volume,
            profile_stride: spec.profile_stride,
            profile_wse: &out.profile_wse,
            profile_flow: &out.profile_flow,
        }),
        crossings: Vec::new(),
        inline: Vec::new(),
        warmup_steps: out.warmup_steps,
        restart_start: false,
        solution: "Unsteady Finished Successfully".into(),
        messages: format!(
            "1D Unsteady Finite Volume Numerical Solution (fast-unsteady, {})",
            solver.name()
        ),
    };
    drop(session_phase);
    let _results_phase = phases::enter(Phase::Results);
    let mut tree = computed_fv1d_through(
        &bundle.summary,
        &bundle.cross_sections().map_err(|e| e.to_string())?,
        &values,
        CellStages {
            cells_per_row,
            stages: &cell_history,
        },
        stop_end,
    )?;
    if let Some((pool, weir)) = pool_output.as_ref().zip(weir.as_ref()) {
        pool.write(weir, &mut tree);
    }
    if let Some(output) = crossing_output {
        output.write(&mut tree)?;
    }
    Ok(PlanResult {
        tree,
        hydraulic_time: time,
        simulation_steps: out.steps,
        warmup_steps: out.warmup_steps,
        solves: out.solves,
    })
}

fn as_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

fn record_cells(
    out: &mut Vec<f32>,
    state: &WetStepState,
    ghosts: &[(usize, usize)],
    boundaries: &[Option<Boundary>],
    elapsed_hours: f64,
) {
    out.extend(state.cell_stage_ft.iter().map(|&z| z as f32));
    out.extend(ghosts.iter().map(|&(cell, face)| {
        boundaries[face]
            .as_ref()
            .and_then(|bc| bc.stage_at_hours(elapsed_hours))
            .unwrap_or(state.cell_stage_ft[cell]) as f32
    }));
}

struct ReportedStep<'a> {
    wse: &'a [f32],
    flow: &'a [f32],
    /// Node values that native's summary envelope update reads.
    envelope_wse: &'a [f32],
    envelope_flow: &'a [f32],
    total: &'a [f32],
    channel: &'a [f32],
    volume: &'a [f64],
    error: f32,
}

fn record(
    out: &mut Output,
    spec: &OutputSpec,
    base_stride: usize,
    step: usize,
    frame: ReportedStep<'_>,
    [fd_now, fd_lo]: &mut [Vec<f32>; 2],
) {
    let ReportedStep {
        wse,
        flow,
        envelope_wse,
        envelope_flow,
        total,
        channel,
        volume,
        error,
    } = frame;
    let location = if step == 0 && out.warmup_steps == 0 {
        -1
    } else {
        0
    };
    out.iterations.push([0, location]);
    out.iteration_error.push([error, 0.0]);
    for (i, (&z, &q)) in envelope_wse.iter().zip(envelope_flow).enumerate() {
        let v = channel[i];
        if step == 0 {
            out.max_ws.push((z, q, step));
            out.min_ws.push((z, q, step));
            out.max_q.push((q, z, step));
            out.min_q.push((q, z, step));
            out.max_vel.push((v, z, q, step));
            out.min_vel.push((v, z, q, step));
            continue;
        }
        if z > out.max_ws[i].0 {
            out.max_ws[i] = (z, q, step);
        }
        if z < out.min_ws[i].0 {
            out.min_ws[i] = (z, q, step);
        }
        if q > out.max_q[i].0 {
            out.max_q[i] = (q, z, step);
        }
        if q < out.min_q[i].0 {
            out.min_q[i] = (q, z, step);
        }
        if v > out.max_vel[i].0 {
            out.max_vel[i] = (v, z, q, step);
        }
        if v < out.min_vel[i].0 {
            out.min_vel[i] = (v, z, q, step);
        }
    }
    if step.is_multiple_of(base_stride) {
        out.wse.extend_from_slice(wse);
        out.flow.extend_from_slice(flow);
        out.flow_volume.extend_from_slice(volume);
        out.vtot.extend_from_slice(total);
        out.vch.resize(out.vch.len() + wse.len(), 0.0);
        for (i, fd) in spec.fdist.iter().enumerate() {
            fd.velocities(wse[i], flow[i], fd_now, fd_lo);
            let offset = i * spec.slices;
            for (j, &v) in fd_now.iter().take(fd.slices).enumerate() {
                out.fd_max[offset + j] = out.fd_max[offset + j].max(v);
                out.fd_min[offset + j] = out.fd_min[offset + j].min(v);
            }
        }
    }
    if step.is_multiple_of(spec.hydro_stride) {
        for &i in &spec.hydro_nodes {
            out.hydro_wse.push(wse[i]);
            out.hydro_flow.push(flow[i]);
        }
        out.hydro_volume
            .extend_from_slice(&volume[..spec.hydro_nodes.len().min(volume.len())]);
    }
    if step.is_multiple_of(spec.profile_stride) {
        out.profile_wse.extend_from_slice(wse);
        out.profile_flow.extend_from_slice(flow);
    }
}

#[cfg(test)]
mod tests {
    use super::encroachment_refusal;
    use fast_unsteady_bundle::capability::{CapabilityReport, Feature, Support};

    fn report(features: Vec<Feature>) -> CapabilityReport {
        CapabilityReport {
            schema: "fast-unsteady-capabilities/v1",
            verdict: "supported",
            ruleset: None,
            unqualified_features_used: Vec::new(),
            sibling_execution_sidecar: None,
            features,
            omitted_outputs: fast_unsteady_bundle::omitted_outputs::OmittedOutputs::empty(),
        }
    }

    fn feature(key: &str, support: Support) -> Feature {
        Feature {
            key: key.into(),
            detail: "detail".into(),
            support,
        }
    }

    #[test]
    fn fv_refuses_encroachment_even_when_the_report_calls_it_supported() {
        let caps = report(vec![
            feature("plan.1d_finite_volume", Support::Supported),
            feature("plan.encroachments", Support::Supported),
        ]);
        let refused = encroachment_refusal(&caps).expect("encroachment must refuse");
        assert!(refused.starts_with("plan.encroachments: "), "{refused}");
        let caps = report(vec![feature(
            "geometry.encroachment_tables",
            Support::Supported,
        )]);
        assert!(encroachment_refusal(&caps).is_some());
    }

    #[test]
    fn fv_ignores_reports_without_encroachment() {
        let caps = report(vec![feature("plan.1d_finite_volume", Support::Supported)]);
        assert!(encroachment_refusal(&caps).is_none());
    }
}
