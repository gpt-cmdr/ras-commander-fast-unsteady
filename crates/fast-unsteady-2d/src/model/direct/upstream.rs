//! Driver for a diffusion-wave area supplying a finite-difference reach head.

use super::super::{AreaRun, Model, Output, VolumeTally, worker_pool};
use super::read_faces;
use crate::dw::Step;
use crate::forcing::{MappedFlow, MappedStage};
use fast_unsteady_bundle::{Bundle, hdf::Value};
use fast_unsteady_fd1d::{
    Refusal,
    engine::{CoupledStep, Engine, Output as RiverOutput, StepReport},
    model::Model as River,
    report::CoupledAreaVolumes,
};
use fast_unsteady_h5::build::{
    attr_f32, attr_str, attr_str_array, f32_dataset, f64_dataset, string_dataset,
};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::time::{Instant, axis_within, stamp};
use fast_unsteady_results::twod::{DssIntervals, add_area_volume_attributes};
use fast_unsteady_results::{ResultsTree, UNSTEADY, Values1d, computed_1d_through};
use std::fmt::Write;

/// Experimental fixed-step DW/FD exchange. The regular solve route remains guarded.
///
/// One reach end attaches to one diffusion-wave area. At an upstream end the area supplies the
/// reach inflow: the reach-end stage drives the mapped perimeter faces and their discharge sets
/// the reach-end flow. At a downstream end the area takes the reach outflow: the faces deliver
/// the reach-end flow, split by conveyance, and the conveyance-weighted stage of their cells
/// closes the reach.
#[derive(Debug)]
pub struct DirectUpstreamModel {
    mesh: Model,
    river: River,
    faces: Vec<usize>,
    iterations: Iterations,
    dss: DssIntervals,
    native_handover: bool,
    /// The FD node at the attached reach end.
    node: usize,
    /// Whether the attached end is the reach's downstream end.
    downstream: bool,
    /// The reach-end flow and water surface a downstream area warmed up with (set by
    /// [`Self::settle_downstream_start`], which closes the initial profile at the result).
    warm_up: Option<[f32; 2]>,
    /// At a downstream end (unless [`DIRECT_XS_SPLIT_ENV`] is `0`), the end section cut at the
    /// face fractions: the reach-end flow is split by the section's conveyance over each face.
    slices: Option<crate::xs_slices::XsSlices>,
}

/// On by default: a downstream reach-end flow is split over the mapped faces by the end
/// section's conveyance between each face's fractions along the section, at the reach water
/// surface. `0` restores the split by face conveyance (the earlier rule). On derived BaldEagle
/// p15e0x against HEC-RAS 7.0.2 the largest 2D water-surface difference falls from 0.921 ft to
/// 0.0017 ft and the largest relative cross-section flow difference from 2.4e-4 to 1.9e-5.
pub const DIRECT_XS_SPLIT_ENV: &str = "FAST_UNSTEADY_DIRECT_XS_SPLIT";

/// Most warm-ups [`DirectUpstreamModel::settle_downstream_start`] makes; on p15 the fourth no longer
/// moves the stage.
const START_REPEATS: usize = 20;

#[derive(Debug)]
pub struct DirectUpstreamOutput {
    pub river: RiverOutput,
    pub mesh: Output,
    pub areas: CoupledAreaVolumes,
    pub retries: Vec<u32>,
    /// Integrals of accepted river inflow and mesh outflow, both oriented toward the river.
    pub exchange_ft3: [f64; 2],
    exchange_steps: Vec<ExchangeStep>,
}

#[derive(Debug)]
struct ExchangeStep {
    time: i64,
    river_flow: f32,
    mesh_flow: f64,
    iteration_limit: bool,
}

impl DirectUpstreamOutput {
    /// Add compute-step exchange measurements for qualification. Native does not store
    /// these series, so the standard result tree omits this group.
    pub fn add_exchange_diagnostics(&self, tree: &mut ResultsTree) {
        let group = format!("{UNSTEADY}/Fast Unsteady Direct Interface Diagnostics");
        let shape = [self.exchange_steps.len() as u64];
        let timestamps: Vec<_> = self
            .exchange_steps
            .iter()
            .map(|step| stamp(step.time))
            .collect();
        tree.datasets.push(string_dataset(
            &format!("{group}/Time Date Stamp"),
            18,
            &timestamps,
            false,
        ));
        for (name, get) in [
            (
                "Accepted FD Inflow",
                (|step: &ExchangeStep| f64::from(step.river_flow)) as fn(&ExchangeStep) -> f64,
            ),
            ("Mapped DW Outflow", |step: &ExchangeStep| step.mesh_flow),
            ("FD Inflow Minus DW Outflow", |step: &ExchangeStep| {
                f64::from(step.river_flow) - step.mesh_flow
            }),
        ] {
            let values: Vec<_> = self.exchange_steps.iter().map(get).collect();
            tree.datasets.push(f64_dataset(
                &format!("{group}/{name}"),
                &shape,
                &values,
                vec![attr_str("Units", "cfs")],
            ));
        }
    }
}

/// DW step duration for the direct exchange. Native forms the DW interval from the
/// binary64 nominal interval. The FD binary32 clock (one ULP above 60 s on a
/// one-minute plan) applies to the FD solve and its own ledger only.
fn dw_step_seconds(base_step_seconds: i64) -> f64 {
    base_step_seconds as f64
}

/// On by default: hand the mesh the binary32 sum `f32(theta * dz) + z_start` at the reach end,
/// not the rounded binary64 accumulator. `0` restores the accumulator (the earlier rule); a 1D
/// theta other than 1 needs the sum. On BE17b against the one-core HEC-RAS 7.0.2 result the sum
/// keeps every mesh water surface within 1e-4 ft through base row 38, where the accumulator
/// departs at row 2. On the integrated build the peak water-surface difference falls from
/// 0.01007 ft to 0.00916 ft, and the peak relative flow difference moves from 2.95e-3 to
/// 3.63e-3 (the Lock Haven 35300 lateral structure; 1.84e-3 on the handover's own branch and
/// again with the reverse-flow union rule of the 1D lateral weir).
pub const DIRECT_NATIVE_HANDOVER_ENV: &str = "FAST_UNSTEADY_DIRECT_NATIVE_HANDOVER";

/// Whether [`DIRECT_NATIVE_HANDOVER_ENV`] leaves the handover form on (unset, empty or `1`).
pub fn direct_native_handover_from_env() -> Result<bool, String> {
    crate::env_switch_default_on(DIRECT_NATIVE_HANDOVER_ENV)
}

/// The stage handed to the mesh at the reach end: with the switch on, the step-start stage plus
/// theta times the step's change, each in binary32; otherwise the accumulated new stage.
fn handover_stage(native: bool, theta: f32, change: f32, start: f32, accumulated: f32) -> f32 {
    if native {
        theta * change + start
    } else {
        accumulated
    }
}

/// The exchange admits a 1D theta other than 1 only with the handover that uses it.
fn check_theta(native_handover: bool, theta: f32) -> Result<(), String> {
    if !native_handover && theta != 1.0 {
        return Err(format!(
            "direct DW/FD exchange with 1D theta other than 1 needs the binary32 stage \
             handover, which {DIRECT_NATIVE_HANDOVER_ENV}=0 turns off"
        ));
    }
    Ok(())
}

/// What a direct upstream model represents, for the route's structure and storage accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectShape {
    /// Lateral weirs on the reach (into storage-area pools or out of the reach).
    pub laterals: u64,
    /// Bridges on the reach.
    pub bridges: u64,
    /// Storage-area pools.
    pub pools: u64,
    /// Perimeter faces of the 2D flow area that the reach end drives.
    pub faces: u64,
}

impl DirectUpstreamModel {
    /// The structures, pools and interface faces this model represents.
    pub fn shape(&self) -> DirectShape {
        let (laterals, bridges, pools) = self.river.direct_shape();
        DirectShape {
            laterals,
            bridges,
            pools,
            faces: self.faces.len() as u64,
        }
    }

    /// Whether the binary32 stage handover switch is on for this model.
    pub fn native_handover(&self) -> bool {
        self.native_handover
    }

    /// Apply the opted-in diffusion-wave rules to the 2D area (see [`Model::set_dw_opt_ins`]).
    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    pub(crate) fn set_dw_opt_ins(&mut self, opt_ins: crate::dw::DwOptIns) {
        self.mesh.set_dw_opt_ins(opt_ins);
    }

    /// Shorten both the 1D reach and the 2D mesh window to `end`.
    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    pub(crate) fn cap_window(&mut self, bundle: &Bundle, end: Instant) -> Result<(), String> {
        self.river.cap_window(bundle, end)?;
        self.mesh.end = end;
        Ok(())
    }

    /// The `(start, end, base_step)` window of the coupled model.
    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    pub(crate) fn window(&self) -> (Instant, Instant, fast_unsteady_results::time::StepInterval) {
        (self.mesh.start, self.mesh.end, self.mesh.base_step)
    }

    /// Read a fixed-step, breach-disabled, single-reach bundle with a DW area attached to one
    /// reach end.
    pub fn read(bundle: &Bundle) -> Result<Self, String> {
        let downstream = super::attached_end(&bundle.h5)? == "downstream";
        let river = if downstream {
            River::from_direct_downstream_mesh_bundle(bundle)
        } else {
            River::from_direct_upstream_mesh_bundle(bundle)
        }
        .map_err(|e| e.to_string())?;
        let node = river
            .direct_mesh_node()
            .ok_or("direct DW/FD exchange has no attached reach end")?;
        let mesh = Model::read_with_reach_options(bundle, true, "Diffusion Wave", true)?;
        if mesh.native_courant.is_some() || mesh.precipitation.is_some() {
            return Err("direct DW/FD exchange requires fixed steps without rain".into());
        }
        let [area] = mesh.geometry.areas.as_slice() else {
            return Err("direct DW/FD exchange requires a single area".into());
        };
        let end = if downstream { "downstream" } else { "upstream" };
        let faces = read_faces(&bundle.h5, 0, end, &river.xs[node][..2], &area.name)?;
        let slices = if downstream && crate::env_switch_default_on(DIRECT_XS_SPLIT_ENV)? {
            Some(super::read_slices(
                &bundle.h5,
                0,
                end,
                &river.xs[node][..2],
                &area.name,
            )?)
        } else {
            None
        };
        let dss = DssIntervals::read(bundle, mesh.base_step_seconds())?;
        let iterations = Iterations::read(bundle, downstream)?;
        let native_handover = direct_native_handover_from_env()?;
        check_theta(native_handover, river.params.theta)?;
        Ok(Self {
            mesh,
            river,
            faces,
            iterations,
            dss,
            native_handover,
            node,
            downstream,
            warm_up: None,
            slices,
        })
    }

    /// Whether the area is attached at the reach's downstream end.
    pub fn is_downstream(&self) -> bool {
        self.downstream
    }

    /// The mapped face discharge as the reach-end flow, positive in the river's direction: out
    /// of the area at an upstream end, into it at a downstream end. Its own inverse.
    fn oriented(&self, flow: f64) -> f64 {
        if self.downstream { -flow } else { flow }
    }

    /// Run the coupled model using the requested sparse solver and DW worker count.
    pub fn run(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
        threads: usize,
    ) -> Result<DirectUpstreamOutput, String> {
        crate::volume_balance::refuse("a plan that couples a 2D area to a 1D reach")?;
        let mesh = &self.mesh;
        let times = axis_within(mesh.start, mesh.end, mesh.output_seconds)?;
        let mut river = Engine::new(&self.river);
        let mut area = if self.downstream {
            mesh.start_area_with_initial_fd_flow(
                0,
                times.len(),
                make_solver(),
                true,
                worker_pool(threads)?,
                mesh.areas[0].warm_step_seconds,
                {
                    let [flow, elevation] = self
                        .warm_up
                        .unwrap_or([river.qold[self.node], river.zold[self.node]]);
                    self.flow(flow, elevation)
                },
            )?
        } else {
            mesh.start_area_with_initial_fd_stage(
                0,
                times.len(),
                make_solver(),
                true,
                worker_pool(threads)?,
                None,
                mesh.areas[0].warm_step_seconds,
                Some(self.stage(river.zold[self.node])),
            )?
        };
        area.record(true, true)?;
        let mut computation_times = Vec::with_capacity(self.river.steps + 1);
        computation_times.push(mesh.start);
        let mut retries = Vec::with_capacity(self.river.steps);
        let mut exchange_ft3 = [0.0; 2];
        let mut exchange_steps = Vec::with_capacity(self.river.steps);
        // An upstream reach starts from the completed area-ramp flux. A downstream reach starts
        // from the interface stage of the area warmed with its initial end flow.
        let mut next_inflow = if self.downstream {
            area.forcing
                .interface_stage(&self.faces, &area.state.stage)
                .map_or(river.zold[self.node], |stage| stage as f32)
        } else {
            self.oriented(self.mapped_flow(&area, &area.state)) as f32
        };
        let river = river
            .run_with_direct_mesh(|river, clock| {
                let step = clock.main_step.ok_or_else(|| {
                    Refusal::invalid("direct mesh exchange has no combined warmup")
                })?;
                let elapsed = step as i64 * mesh.base_step_seconds();
                // The DW step record and direct outlet tally use the nominal
                // interval. The widened FD clock stays inside the FD solve.
                let seconds = dw_step_seconds(mesh.base_step_seconds());
                let trial = if self.downstream {
                    self.sweep_downstream(river, &mut area, clock, elapsed, next_inflow)?
                } else {
                    self.sweep(river, &mut area, clock, elapsed, next_inflow)?
                };
                // Positive volume leaves the area through the mapped faces.
                let volume = self.oriented(trial.mesh_flow) * seconds;
                area.volume.internal_outflow += volume.max(0.0);
                area.volume.internal_inflow += (-volume).max(0.0);
                exchange_ft3[0] += f64::from(trial.river_flow) * seconds;
                exchange_ft3[1] += trial.mesh_flow * seconds;
                exchange_steps.push(ExchangeStep {
                    time: mesh.start + elapsed,
                    river_flow: trial.river_flow,
                    mesh_flow: trial.mesh_flow,
                    iteration_limit: trial.iteration_limit,
                });
                area.volume.accept(
                    &area.forcing,
                    &area.state,
                    &trial.state,
                    &area.sources,
                    elapsed as f64,
                    area.controls,
                );
                area.state = trial.state;
                area.last_step_seconds = seconds;
                area.forcing.accept_flow_stages();
                next_inflow = if self.downstream {
                    trial.next_stage
                } else {
                    trial.mesh_flow as f32
                };
                retries.push(trial.retries);
                computation_times.push(mesh.start + elapsed);
                area.output.iterations.push(area.engine.diagnostics());
                area.record_summary(elapsed);
                area.record(
                    elapsed % mesh.output_seconds == 0,
                    elapsed % self.dss.hydrograph_seconds == 0,
                )?;
                Ok(trial.report)
            })
            .map_err(|e| e.to_string())?;
        let end = area.storage();
        let areas = CoupledAreaVolumes {
            start: area.volume.initial_storage,
            end,
            boundary_in: area.volume.flux_in,
            boundary_out: area.volume.flux_out,
        };
        area.output.volume_accounting = area.volume.finish(end);
        area.output.split_volume = [
            area.volume.flux_in,
            area.volume.flux_out,
            area.volume.internal_inflow,
            area.volume.internal_outflow,
        ]
        .map(|volume| (volume / VolumeTally::FT3_PER_ACRE_FOOT) as f32);
        let mesh = Output {
            step_seconds: vec![mesh.base_step_seconds() as f32; times.len()],
            times,
            computation_times,
            storage_connection: Vec::new(),
            mesh_links: Vec::new(),
            mesh_link_steps: Vec::new(),
            same_mesh_steps: Vec::new(),
            pool_results: None,
            areas: vec![area.output],
            calibration_regions: None,
            warmup: None,
        };
        Ok(DirectUpstreamOutput {
            river,
            mesh,
            areas,
            retries,
            exchange_ft3,
            exchange_steps,
        })
    }

    /// Combine regular river and DW result groups with direct-link volume accounting.
    pub fn result_tree(
        &self,
        bundle: &Bundle,
        out: &DirectUpstreamOutput,
        wall_seconds: f64,
    ) -> Result<ResultsTree, String> {
        self.result_tree_through(bundle, out, wall_seconds, None)
    }

    /// [`Self::result_tree`] capped at `truncated_end` when `--stop-after-hours` shortened the
    /// window.
    pub fn result_tree_through(
        &self,
        bundle: &Bundle,
        out: &DirectUpstreamOutput,
        wall_seconds: f64,
        truncated_end: Option<Instant>,
    ) -> Result<ResultsTree, String> {
        let _phase = crate::phases::enter(crate::phases::Phase::Results);
        let mut river = fast_unsteady_fd1d::report::values(&self.river, &out.river, wall_seconds);
        let mut capped = out
            .exchange_steps
            .iter()
            .filter(|step| step.iteration_limit)
            .peekable();
        if capped.peek().is_some() {
            let [river_name, reach, station, _] = &self.river.xs[self.node];
            river.messages.push_str("\r\nMaximum 1D/2D iterations\r\n");
            for step in capped {
                let residual = (step.river_flow - step.mesh_flow as f32).abs();
                let _ = writeln!(
                    river.messages,
                    "{}    1D/2D Flow error\t{residual:9.0}.  \t  {river_name}   {reach}   {station}\r",
                    stamp(step.time),
                );
            }
        }
        let mut tree = computed_1d_through(&bundle.summary, &self.river.xs, &river, truncated_end)?;
        write_pool_laterals(bundle, &river, &mut tree)?;
        let mut mesh = self.mesh.fixed_step_result_tree(bundle, &out.mesh)?;
        merge_mesh_groups(&mut tree, &mut mesh);
        let area = &self.mesh.geometry.areas[0].name;
        let area_result = &out.mesh.areas[0];
        add_area_volume_attributes(
            &mut tree,
            area,
            &area_result.volume_accounting,
            area_result.split_volume,
        );
        merge_mesh_datasets(&mut tree, mesh, area);
        let nodes = schematic_nodes(bundle)?;
        let node_path = format!("{UNSTEADY}/Geometry Info/Node Info");
        tree.datasets.retain(|dataset| dataset.name != node_path);
        tree.datasets
            .push(string_dataset(&node_path, 132, &nodes, false));

        let (error, percent) =
            fast_unsteady_fd1d::report::coupled_volume_error(&out.river, out.areas);
        let area_volume = out.mesh.areas[0].volume_accounting;
        let inflow =
            river.volume.flux_in + (out.areas.boundary_in / VolumeTally::FT3_PER_ACRE_FOOT) as f32;
        let outflow = river.volume.flux_out
            + (out.areas.boundary_out / VolumeTally::FT3_PER_ACRE_FOOT) as f32;
        let summary = format!("{UNSTEADY}/Summary/Volume Accounting");
        tree.groups.retain(|(name, _)| name != &summary);
        tree.groups.push((
            summary,
            vec![
                attr_f32("Error", error),
                attr_f32("Error Percent", percent),
                attr_f32("Total Boundary Flux of Water In", inflow),
                attr_f32("Total Boundary Flux of Water Out", outflow),
                attr_f32(
                    "Volume Starting",
                    river.volume.volume_start + area_volume.volume_start,
                ),
                attr_f32(
                    "Volume Ending",
                    river.volume.volume_end + area_volume.volume_end,
                ),
                attr_str("Vol Accounting in", "Acre Feet"),
            ],
        ));
        fast_unsteady_results::twod::add_compute_messages(&mut tree);
        Ok(tree)
    }

    fn stage(&self, elevation_ft: f32) -> MappedStage<'_> {
        MappedStage {
            faces: &self.faces,
            elevation_ft,
        }
    }

    fn mapped_flow(&self, area: &AreaRun<'_>, step: &Step) -> f64 {
        let mesh = &area.geometry.mesh;
        self.faces
            .iter()
            .map(|&face| {
                let (_, sign) = mesh.boundary_cell(face).expect("validated perimeter face");
                step.discharge[face] * f64::from(sign)
            })
            .sum()
    }

    fn sweep<'a>(
        &'a self,
        river: &mut Engine<'_>,
        area: &mut AreaRun<'a>,
        clock: CoupledStep,
        elapsed: i64,
        starting_flow: f32,
    ) -> Result<Trial, Refusal> {
        // The first FD step consumes the completed area-ramp flux.
        let maximum = if clock.main_step == Some(1) {
            0
        } else {
            self.iterations.maximum
        };
        let saved = (maximum > 0)
            .then(|| river.checkpoint_coupled_step())
            .transpose()?;
        let mut river_flow = starting_flow;
        let mut lower = f32::NEG_INFINITY;
        let mut upper = f32::INFINITY;
        for retries in 0..=maximum {
            // A retry restores the checkpoint, so this is the step-start stage in every sweep.
            let node = self.node;
            let start = river.zold[node];
            let report = river.step_with_direct_mesh_inflow(clock, river_flow)?;
            let handover = handover_stage(
                self.native_handover,
                clock.theta,
                river.dzc[node],
                start,
                river.zold[node],
            );
            area.forcing
                .set_mapped_stage(Some(self.stage(handover)))
                .map_err(Refusal::invalid)?;
            let state = area
                .advance(
                    elapsed as f64,
                    dw_step_seconds(self.mesh.base_step_seconds()),
                    None,
                    &[],
                )
                .map_err(Refusal::invalid)?;
            let mesh_flow = self.oriented(self.mapped_flow(area, &state));
            // The mesh totals its face discharges in double precision. The FD interface
            // and iteration bounds use only the rounded total.
            let returned_flow = mesh_flow as f32;
            let converged = self.iterations.accepts(river_flow, returned_flow);
            if retries == maximum || converged {
                return Ok(Trial {
                    river_flow,
                    mesh_flow,
                    next_stage: f32::NAN,
                    retries,
                    iteration_limit: maximum > 0 && !converged,
                    report,
                    state,
                });
            }
            river.retry_coupled_step(saved.as_ref().expect("retry checkpoint"), report)?;
            area.count_discarded_solve();
            // Native keeps the larger of the lower discharges and the smaller of the
            // upper discharges from all sweeps at this boundary.
            lower = lower.max(river_flow.min(returned_flow));
            upper = upper.min(river_flow.max(returned_flow));
            river_flow = 0.5 * lower + 0.5 * upper;
        }
        unreachable!("bounded coupling iterations")
    }

    /// One coupled step of a reach drained into the area: the reach closes at the area's
    /// interface stage, then the area takes the reach's new end flow through the mapped faces.
    /// A sweep repeats from the step start, with the area's new interface stage, until that stage
    /// is within the 1D-2D water surface tolerance of the one the reach closed at and, after a
    /// repeat, the reach-end flows of the last two sweeps agree within the 1D-2D flow tolerance.
    /// A first sweep that moves the stage less than the tolerance is therefore the only one.
    fn sweep_downstream<'a>(
        &'a self,
        river: &mut Engine<'_>,
        area: &mut AreaRun<'a>,
        clock: CoupledStep,
        elapsed: i64,
        starting_stage: f32,
    ) -> Result<Trial, Refusal> {
        let maximum = if clock.main_step == Some(1) {
            0
        } else {
            self.iterations.maximum
        };
        let saved = (maximum > 0)
            .then(|| river.checkpoint_coupled_step())
            .transpose()?;
        let mut stage = starting_stage;
        let mut previous_flow = None;
        for retries in 0..=maximum {
            let node = self.node;
            let report = river.step_with_direct_mesh_stage(clock, stage)?;
            let river_flow = river.qold[node];
            area.forcing
                .set_mapped_flow(Some(self.flow(river_flow, river.zold[node])))
                .map_err(Refusal::invalid)?;
            let state = area
                .advance(
                    elapsed as f64,
                    dw_step_seconds(self.mesh.base_step_seconds()),
                    None,
                    &[],
                )
                .map_err(Refusal::invalid)?;
            let mesh_flow = self.oriented(self.mapped_flow(area, &state));
            let next_stage = area
                .forcing
                .interface_stage(&self.faces, &state.stage)
                .map_or(stage, |z| z as f32);
            let converged = (next_stage - stage).abs() <= self.iterations.stage
                && previous_flow.is_none_or(|before| self.iterations.accepts(before, river_flow));
            if retries == maximum || converged {
                return Ok(Trial {
                    river_flow,
                    mesh_flow,
                    next_stage,
                    retries,
                    iteration_limit: maximum > 0 && !converged,
                    report,
                    state,
                });
            }
            river.retry_coupled_step(saved.as_ref().expect("retry checkpoint"), report)?;
            area.count_discarded_solve();
            previous_flow = Some(river_flow);
            stage = next_stage;
        }
        unreachable!("bounded coupling iterations")
    }

    /// The reach-end flow delivered through the interface faces at the reach-end water surface.
    fn flow(&self, flow_cfs: f32, elevation_ft: f32) -> MappedFlow<'_> {
        MappedFlow {
            faces: &self.faces,
            flow_cfs: f64::from(flow_cfs),
            elevation_ft: f64::from(elevation_ft),
            slices: self.slices.as_ref(),
        }
    }

    /// Settle a downstream attachment's starting state: warm the area up with the reach's
    /// initial end flow, then close the reach's initial profile at the warmed area's interface
    /// stage (HEC-RAS 7.0.2 BaldEagle p15 starts the reach end there, not at critical depth).
    /// The flow enters the area split at the reach-end stage, so the two are repeated until that
    /// stage stands still: on p15 584.6891 (critical depth), 586.25616, then 586.2609 ft, where
    /// HEC-RAS starts. [`Self::run`] repeats the last, deterministic warm-up. An upstream
    /// attachment is unchanged.
    pub fn settle_downstream_start(
        &mut self,
        bundle: &Bundle,
        make_solver: fn() -> Box<dyn LinearSolver>,
        threads: usize,
    ) -> Result<(), String> {
        if !self.downstream {
            return Ok(());
        }
        for _ in 0..START_REPEATS {
            let [flow, split_at] = {
                let river = Engine::new(&self.river);
                [river.qold[self.node], river.zold[self.node]]
            };
            let area = self.mesh.start_area_with_initial_fd_flow(
                0,
                1,
                make_solver(),
                false,
                worker_pool(threads)?,
                self.mesh.areas[0].warm_step_seconds,
                self.flow(flow, split_at),
            )?;
            let stage = area
                .forcing
                .interface_stage(&self.faces, &area.state.stage)
                .ok_or("direct downstream interface is dry after the area warm-up")?
                as f32;
            drop(area);
            self.warm_up = Some([flow, split_at]);
            self.river = River::from_direct_downstream_mesh_bundle_at(bundle, stage)
                .map_err(|e| e.to_string())?;
            if stage == split_at {
                break;
            }
        }
        Ok(())
    }
}

struct Trial {
    river_flow: f32,
    mesh_flow: f64,
    /// The area's interface stage after this trial (a downstream attachment only).
    next_stage: f32,
    retries: u32,
    iteration_limit: bool,
    report: StepReport,
    state: Step,
}

#[derive(Debug)]
struct Iterations {
    maximum: u32,
    relative: f32,
    minimum: f32,
    /// The 1D-2D water surface tolerance, ft (a downstream attachment only).
    stage: f32,
}

impl Iterations {
    fn read(bundle: &Bundle, downstream: bool) -> Result<Self, String> {
        let parameters = &bundle.summary.plan_parameters;
        let maximum = parameters
            .get("1D-2D Maximum Iterations")
            .and_then(Value::as_i64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or("invalid 1D-2D Maximum Iterations")?;
        let get = |name| {
            parameters
                .get(name)
                .and_then(Value::as_f64)
                .map(|v| v as f32)
        };
        let relative = if maximum == 0 {
            0.0
        } else {
            get("1D-2D Flow Tolerance")
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or("invalid 1D-2D Flow Tolerance")?
                / 100.0
        };
        let minimum = match get("1D-2D Minimum Flow Tolerance") {
            None => 0.0,
            Some(v) if v.is_nan() || v > 1e38 => 0.0,
            Some(v) if v.is_finite() && v >= 0.0 => v,
            _ => return Err("invalid 1D-2D Minimum Flow Tolerance".into()),
        };
        let stage = if maximum == 0 || !downstream {
            0.0
        } else {
            get("1D-2D Water Surface Tolerance")
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or("invalid 1D-2D Water Surface Tolerance")?
        };
        Ok(Self {
            maximum,
            relative,
            minimum,
            stage,
        })
    }

    fn accepts(&self, before: f32, after: f32) -> bool {
        let residual = (after - before).abs();
        residual <= self.minimum || residual / before.abs().max(after.abs()) <= self.relative
    }
}

/// The `Node Info` labels from the compiled node attributes.
pub(crate) fn schematic_nodes(bundle: &Bundle) -> Result<Vec<String>, String> {
    bundle
        .h5
        .compound_strings(
            "Geometry/GeomPreprocess/Node Info/Node Attributes",
            &["River", "Reach", "Station", "Name", "Type"],
        )?
        .iter()
        .map(|row| {
            let [river, reach, station, name, kind] = row.as_slice() else {
                return Err("malformed compiled node attributes".into());
            };
            let label = match kind.as_str() {
                "Storage Area" => format!("{name} SA"),
                "2D Area" => format!("{name} 2D"),
                "Cross Section" => format!("{river} {reach} {station} XS"),
                "Bridge" => format!("{river} {reach} {station}{name} BR"),
                "Lateral Struct" => format!("{river} {reach} {station} LS"),
                _ => return Err(format!("unsupported direct DW/FD schematic node {kind}")),
            };
            Ok(label)
        })
        .collect()
}

/// Rewrite each pool's `Connections to Storage Area` series when two or more 1D laterals reach
/// it.
pub(crate) fn write_pool_laterals(
    bundle: &Bundle,
    river: &Values1d<'_>,
    tree: &mut ResultsTree,
) -> Result<(), String> {
    if river.lateral_weir.is_none() && river.additional_lateral_weirs.is_empty() {
        return Ok(());
    }
    let geometry = bundle.h5.compound_strings(
        "Geometry/Structures/Attributes",
        &["River", "Reach", "RS", "Type", "DS Type", "DS SA/2D"],
    )?;
    let values = river
        .lateral_weir
        .iter()
        .chain(&river.additional_lateral_weirs);
    let mut by_pool = std::collections::BTreeMap::<&str, Vec<_>>::new();
    for weir in values {
        let target = geometry
            .iter()
            .find(|row| row[3] == "Lateral" && row[4] == "SA" && row[..3].join(" ") == weir.name)
            .ok_or_else(|| format!("missing storage receiver for {}", weir.name))?;
        by_pool.entry(&target[5]).or_default().push(weir);
    }
    for (pool, mut weirs) in by_pool {
        if weirs.len() < 2 {
            continue;
        }
        weirs.sort_by_key(|weir| weir.schematic_node);
        let names: Vec<_> = std::iter::once("Precip".to_owned())
            .chain(weirs.iter().map(|weir| format!(" LS {}", weir.name)))
            .collect();
        let labels: Vec<_> = names.iter().map(String::as_str).collect();
        for (index, block) in ["Base Output", "DSS Hydrograph Output", "DSS Profile Output"]
            .into_iter()
            .enumerate()
        {
            let path = format!(
                "{UNSTEADY}/Output/Output Blocks/{block}/Unsteady Time Series/Storage Areas/{pool}/Connections to Storage Area"
            );
            let existing = tree
                .datasets
                .iter_mut()
                .find(|dataset| dataset.name == path)
                .ok_or_else(|| format!("missing storage output at {path}"))?;
            let rows = weirs[0].cadences[index].structure.len();
            if weirs
                .iter()
                .any(|w| w.cadences[index].structure.len() != rows)
            {
                return Err(format!("inconsistent lateral sample count at {path}"));
            }
            let columns = labels.len();
            let mut result = vec![0.0; rows * columns];
            for (column, weir) in (1..).zip(&weirs) {
                for (row, sample) in result
                    .chunks_exact_mut(columns)
                    .zip(&weir.cadences[index].structure)
                {
                    row[column] = sample[0];
                }
            }
            *existing = f32_dataset(
                &path,
                &[rows as u64, columns as u64],
                &result,
                vec![attr_str_array(
                    "Connections",
                    64,
                    &[columns as u64],
                    &labels,
                )],
            );
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "mkl-link"))]
mod replay {
    use super::*;
    use fast_unsteady_bundle::hdf::H5;
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires the retained BE17b bundle and one-minute stages"]
    fn bald_eagle_p17_dw_replay_native_head_stages() {
        let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_BE17B").expect("BE17b directory"));
        let bundle = Bundle::open(&root.join("BaldEagleDamBrk.p17.tmp.hdf"), None).unwrap();
        let native = H5::open(&root.join("BaldEagleDamBrk.p17.hdf")).unwrap();
        let model = DirectUpstreamModel::read(&bundle).unwrap();
        let dss = "Results/Unsteady/Output/Output Blocks/DSS Hydrograph Output/Unsteady Time Series/Cross Sections";
        let (shape, head_stage) = native.f32_array(&format!("{dss}/Water Surface")).unwrap();
        let (_, head_flow) = native.f32_array(&format!("{dss}/Flow")).unwrap();
        let n = usize::try_from(shape[1]).unwrap();
        let mut area = model
            .mesh
            .start_area_with_initial_fd_stage(
                0,
                1,
                crate::dw::mkl_solver(),
                false,
                None,
                None,
                model.mesh.areas[0].warm_step_seconds,
                Some(model.stage(head_stage[0])),
            )
            .unwrap();
        let geometry = area.geometry;
        let flux = |state: &Step| -> f64 {
            model
                .faces
                .iter()
                .map(|&face| {
                    let (_, sign) = geometry.mesh.boundary_cell(face).unwrap();
                    state.discharge[face] * f64::from(sign)
                })
                .sum()
        };
        let mut previous = flux(&area.state);
        for step in 1..=12 {
            let stage = head_stage[step * n];
            area.forcing
                .set_mapped_stage(Some(model.stage(stage)))
                .unwrap();
            let dt = dw_step_seconds(model.mesh.base_step_seconds());
            let elapsed = step as f64 * dt;
            let state = area.advance(elapsed, dt, None, &[]).unwrap();
            let current = flux(&state);
            let returned = head_flow[step * n];
            eprintln!(
                "minute {step} FD {returned} cfs at {stage} ft, DW previous {previous:.6} cfs current {current:.6} cfs"
            );
            assert!(current.is_finite());
            area.state = state;
            area.forcing.accept_flow_stages();
            previous = current;
        }
    }
}

/// Whether a path of the fixed-step mesh tree belongs to the 2D side of the merged results.
fn mesh_path(name: &str) -> bool {
    [
        "/2D Flow Areas",
        "/2D Global",
        "/Geometry Info/2D Area(s)",
        "/Volume Accounting 2D",
    ]
    .into_iter()
    .any(|part| name.contains(part))
}

/// Move the 2D groups of the mesh tree into `tree`, and the mesh series streamed to the HDF
/// stage with them: their datasets follow in [`merge_mesh_datasets`].
fn merge_mesh_groups(tree: &mut ResultsTree, mesh: &mut ResultsTree) {
    tree.groups.extend(
        std::mem::take(&mut mesh.groups)
            .into_iter()
            .filter(|(name, _)| mesh_path(name)),
    );
    tree.streamed.extend(
        std::mem::take(&mut mesh.streamed)
            .into_iter()
            .filter(|streamed| mesh_path(&streamed.path)),
    );
}

/// Move the 2D datasets of the mesh tree into `tree`, linking each boundary-condition series of
/// `area` under its group.
fn merge_mesh_datasets(tree: &mut ResultsTree, mesh: ResultsTree, area: &str) {
    let boundary_path = format!("/2D Flow Areas/{area}/Boundary Conditions/");
    for dataset in mesh
        .datasets
        .into_iter()
        .filter(|dataset| mesh_path(&dataset.name))
    {
        if let Some((root, name)) = dataset.name.split_once(&boundary_path) {
            let group = format!("{root}/Boundary Conditions");
            if tree.groups.iter().all(|(path, _)| path != &group) {
                tree.groups.push((group.clone(), Vec::new()));
            }
            tree.hard_links
                .push((format!("{group}/{name}"), dataset.name.clone()));
        }
        tree.datasets.push(dataset);
    }
}

#[cfg(test)]
mod tests {
    use super::{check_theta, dw_step_seconds, handover_stage};

    /// A streamed 2D series keeps its `Streamed` entry through the 1D/2D merge, beside its
    /// valueless dataset; the mesh tree's 1D series, streamed or not, are dropped.
    #[test]
    fn streamed_mesh_series_survive_the_merge_beside_their_datasets() {
        use super::{merge_mesh_datasets, merge_mesh_groups};
        use fast_unsteady_h5::build::{f32_dataset, f32_streamed_dataset};
        use fast_unsteady_h5::stage::Streamed;
        use fast_unsteady_results::{BASE_TS, ResultsTree};
        let area = format!("{BASE_TS}/2D Flow Areas/A");
        let (ws, velocity) = (
            format!("{area}/Water Surface"),
            format!("{area}/Face Velocity"),
        );
        let boundary = format!("{area}/Boundary Conditions/Upstream");
        let river = format!("{BASE_TS}/Cross Sections/Water Surface");
        let streamed = |path: &str, generation| Streamed {
            path: path.into(),
            generation,
            rows: 3,
            width: 50_000,
        };
        let mut tree = ResultsTree::default();
        tree.datasets
            .push(f32_dataset(&river, &[1], &[1.0], Vec::new()));
        let mut mesh = ResultsTree {
            groups: vec![
                (area.clone(), Vec::new()),
                (format!("{BASE_TS}/Cross Sections"), Vec::new()),
            ],
            datasets: vec![
                f32_streamed_dataset(&ws, &[3, 50_000], Vec::new()),
                f32_streamed_dataset(&velocity, &[3, 50_000], Vec::new()),
                f32_dataset(&boundary, &[3], &[1.0, 2.0, 3.0], Vec::new()),
                f32_dataset(&river, &[1], &[9.0], Vec::new()),
            ],
            hard_links: Vec::new(),
            streamed: vec![
                streamed(&ws, 4),
                streamed(&river, 5),
                streamed(&velocity, 6),
            ],
        };
        merge_mesh_groups(&mut tree, &mut mesh);
        merge_mesh_datasets(&mut tree, mesh, "A");
        assert_eq!(tree.streamed, [streamed(&ws, 4), streamed(&velocity, 6)]);
        for entry in &tree.streamed {
            let dataset = tree.datasets.iter().find(|d| d.name == entry.path).unwrap();
            assert_eq!(dataset.shape.as_deref(), Some(&[3, 50_000][..]));
            assert!(dataset.data.is_empty(), "{}", entry.path);
        }
        assert_eq!(tree.datasets.iter().filter(|d| d.name == river).count(), 1);
        assert_eq!(tree.groups.len(), 2, "{:?}", tree.groups);
        assert_eq!(
            tree.hard_links,
            [(
                format!("{BASE_TS}/Boundary Conditions/Upstream"),
                boundary.clone()
            )]
        );
    }

    #[test]
    fn the_handover_form_adds_the_weighted_change_to_the_step_start_stage() {
        let (theta, change, start) = (0.6_f32, 0.1_f32, 566.0_f32);
        // Off: the accumulated stage, whatever the change was.
        assert_eq!(handover_stage(false, theta, change, start, 570.0), 570.0);
        // On: binary32 product, then binary32 sum.
        let product: f32 = theta * change;
        assert_eq!(
            handover_stage(true, theta, change, start, 570.0),
            product + start
        );
    }

    #[test]
    fn a_theta_other_than_one_needs_the_handover_switch() {
        assert!(check_theta(false, 1.0).is_ok());
        assert!(check_theta(true, 1.0).is_ok());
        assert!(check_theta(true, 0.6).is_ok());
        let error = check_theta(false, 0.6).expect_err("theta below 1 needs the switch");
        assert!(
            error.contains("FAST_UNSTEADY_DIRECT_NATIVE_HANDOVER=0"),
            "{error}"
        );
    }

    #[test]
    fn dw_step_uses_the_nominal_interval_not_the_fd_clock() {
        // The FD clock narrows the interval in hours to binary32 before scaling,
        // which lands one ULP above 60 s on a one-minute plan. The DW step must
        // not inherit that value.
        let fd_clock = f64::from(((60.0_f64 / 3600.0) as f32) * 3600.0);
        assert_ne!(fd_clock, 60.0);
        assert_eq!(dw_step_seconds(60), 60.0);
        assert_eq!(dw_step_seconds(20), 20.0);
    }
}
