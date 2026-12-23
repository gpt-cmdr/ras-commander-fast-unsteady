//! Fixed-step SWE-ELM hydraulics and result export.

use super::boundary::Prescription;
use super::step::{StepControls, SweElm};
use crate::additional_outputs::AdditionalOutputs;
use crate::boundary::{BoundaryKind, BoundaryLine};
use crate::cell_beds::CellBeds;
use crate::coupling::{PoolConnection, warmup_outflow_fraction};
use crate::forcing::starting_perimeter_section;
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use crate::infiltration::{InfiltrationLoss, LossState};
use crate::mesh::Mesh;
use crate::model::{AreaOutput, Model, Output, PriorState, RegionRun};
use crate::precipitation::{GriddedRain, RainState};
use crate::reference_output::Samples;
use crate::route::{
    Switches,
    admission::{Gate, GateSet},
};
use crate::route::{has_gridded_rain, swe_rain_refusal};
use crate::same_mesh_breach::BreachState;
use crate::same_mesh_link::SameMeshLink;
use fast_unsteady_bundle::{Bundle, hdf::Value};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::time::axis;
use fast_unsteady_results::twod::{
    AreaComputation, AreaIteration, AreaSummary, DssIntervals, Extremum, MeshLinkSample,
    PoolResult, PoolVolume,
};
use fast_unsteady_results::{ResultsTree, VolumeAccounting};

const ACRE_FOOT: f64 = 43_560.0;

/// Run a fixed-step, unit-theta SWE-ELM area and write its native-layout result tree.
pub fn fixed_step_results(
    bundle: &Bundle,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
) -> Result<ResultsTree, String> {
    fixed_step_results_with_threads(bundle, make_solver, 1)
}

/// `fixed_step_results` with `threads` workers for the face, node and cell loops.
/// The result is the one-thread result bit for bit; the solvers keep their own
/// parity configuration.
pub fn fixed_step_results_with_threads(
    bundle: &Bundle,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    threads: usize,
) -> Result<ResultsTree, String> {
    fixed_step_results_with_rain_option(
        bundle,
        make_solver,
        threads,
        Switches::default(),
        None,
        &mut None,
    )
}

pub(crate) fn fixed_step_results_with_rain_option(
    bundle: &Bundle,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    threads: usize,
    switches: Switches,
    stop_after: Option<f64>,
    truncated_hours: &mut Option<f64>,
) -> Result<ResultsTree, String> {
    results_with_options(
        bundle,
        make_solver,
        threads,
        switches,
        stop_after,
        truncated_hours,
        false,
    )
    .map(|run| run.tree)
}

/// Step a standalone engine on the VRAM-resident CUDA engine (`--solver gpu-amg-vram` under
/// the `solver.gpu_swe` opt-in) from its current state.
pub(super) fn enable_device(engine: &mut SweElm<'_>, model: &Model) -> Result<(), String> {
    // The device carries a storage-area connection's weir and gate flows: the host evaluates
    // the structure and prescribes its flows on the connection faces each step. The tail-water
    // stages of a submerged crest follow from the cell stages the device reads back
    // (`SweElm::advance_device`). A breach is not carried: no run has graded one on the device.
    if model
        .pool_connection
        .as_ref()
        .is_some_and(|pool| pool.has_breach())
    {
        return Err(
            "[gpu-amg-vram] SWE: a breaching structure connection is not carried by the \
             VRAM-resident engine"
                .into(),
        );
    }
    if !model.same_mesh_links.is_empty()
        || model.mesh_link_count() != 0
        || model.bridge_count() != 0
    {
        return Err(
            "[gpu-amg-vram] SWE: same-mesh and mesh-to-mesh connections and 2D bridges are not \
             carried by the VRAM-resident engine"
                .into(),
        );
    }
    #[cfg(feature = "gpu-amg")]
    {
        engine.enable_device()
    }
    #[cfg(not(feature = "gpu-amg"))]
    {
        let _ = engine;
        Err("[gpu-amg-vram] SWE: this build has no gpu-amg feature".into())
    }
}

/// A finished standalone SWE-ELM run.
pub(crate) struct SweRun {
    pub(crate) tree: ResultsTree,
    /// Courant steps of 0.288 s or less (nonzero only under the short-step opt-in).
    pub(crate) short_steps: u64,
    pub(crate) same_mesh_cap_rows: Option<crate::same_mesh_link::CapRowReads>,
}

/// The SWE-ELM run of a standalone plan: fixed steps, or Courant stepping when the plan selects
/// it. `device` steps the area on the VRAM-resident CUDA engine ([`enable_device`]).
pub(crate) fn results_with_options(
    bundle: &Bundle,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    threads: usize,
    switches: Switches,
    stop_after: Option<f64>,
    truncated_hours: &mut Option<f64>,
    device: bool,
) -> Result<SweRun, String> {
    let local_inertia = super::local_inertia(&bundle.summary.plan_parameters);
    let refused = if local_inertia {
        crate::route::lia::refusal_of(bundle)?
            .filter(|refusal| !refusal.gate.is_some_and(|g| switches.swe_gates.contains(g)))
    } else {
        let rain_admitted =
            switches.allow_swe_rain || crate::route::rain_courant_admitted(bundle)?.0;
        swe_rain_refusal(has_gridded_rain(bundle)?, rain_admitted)
    };
    if let Some(refusal) = refused {
        return Err(format!("{}: {}", refusal.key, refusal.detail));
    }
    let workers = match threads {
        0 => return Err("SWE-ELM worker count must be positive".into()),
        1 => None,
        n => Some(std::sync::Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|e| format!("SWE-ELM worker pool: {e}"))?,
        )),
    };
    // Opted-in mode-32 bridges: a single-mesh SWE-ELM plan whose structures are all bridges.
    let bridges = !local_inertia
        && switches.swe_gates.contains(Gate::Bridges2d)
        && !crate::bridge::refusal_details(bundle)?.is_empty();
    let mut model = if bridges {
        Model::read_bridges(bundle, super::SWE_ELM, true)?
    } else {
        Model::read_admitting(
            bundle,
            if local_inertia {
                super::SWE_LIA
            } else {
                super::SWE_ELM
            },
            switches.allow_swe_breach && !local_inertia,
            fast_unsteady_bundle::capability::Admissions {
                precipitation_hydrograph: switches.allow_swe_area_rain,
                same_mesh_above_last_knot: switches.allow_swe_crest_extension,
                ..Default::default()
            },
            false,
        )?
    };
    if crate::reference_output::requested()? {
        model.enable_reference_output(bundle)?;
        model.read_reference_elevations(bundle)?;
    }
    if switches.swe_gates.contains(Gate::RainStraddlingStep)
        && let Some(rain) = model.precipitation.as_mut()
    {
        rain.split_straddling_steps();
    }
    if let Some(hours) = stop_after
        && let Some(end) =
            crate::bench_window::capped_end(model.start, model.end, model.output_seconds, hours)?
    {
        model.end = end;
        *truncated_hours = Some(hours);
    }
    let intervals = preconditions(bundle, &model, switches.swe_gates)?;
    if model.native_courant.is_some() {
        let output = super::courant::run(
            bundle,
            &model,
            &intervals,
            make_solver,
            workers,
            switches.allow_short_step,
            device,
        )?;
        return Ok(SweRun {
            tree: model.courant_result_tree(bundle, &output)?,
            short_steps: output.short_steps,
            same_mesh_cap_rows: None,
        });
    }
    let output = run_fixed_step(bundle, &model, &intervals, make_solver, workers, device)?;
    Ok(SweRun {
        tree: model.fixed_step_result_tree(bundle, &output)?,
        short_steps: 0,
        same_mesh_cap_rows: model.same_mesh_cap_rows(),
    })
}

/// Update the 2D bridge drag controllers from the step-start state and give the next step their
/// Manning's n multipliers (`sqrt` of each drag factor), as the diffusion-wave route does.
fn bridge_drag(
    bridges: &mut Option<crate::bridge::DwBridges<'_>>,
    engine: &mut SweElm<'_>,
    area: &crate::geometry::FlowArea,
    seconds: f64,
) {
    if let Some(bridges) = bridges {
        let drag = bridges.advance(
            area,
            &engine.state().stage,
            engine.output_discharge(),
            seconds,
        );
        engine.set_roughness_factors(drag);
    }
}

/// The mesh-overflow connections of a run. Their crest sections sit in the face tables, so the
/// ordinary face equations carry the flow; this keeps the stage each step starts from, which the
/// connection rows report, and samples the rows.
///
/// A breach of such a connection (no gate, culvert or weir equation) runs as on the
/// diffusion-wave route (`same_mesh_breach`): the pipe is reported but moves no water, the step
/// in which it collapses carries none, and from the next step on the faces under the opening are
/// read through the crest tables the opening cuts ([`SweElm::set_cut_faces`]). The run stops at
/// a cut below the bed of a cell beside it, so the beds stay the mesh's own.
struct OverflowRows<'a> {
    links: &'a [SameMeshLink],
    beds: CellBeds,
    breaches: Vec<BreachState>,
    step_start: Vec<f64>,
    rows: Vec<Vec<MeshLinkSample>>,
}

impl<'a> OverflowRows<'a> {
    fn new(links: &'a [SameMeshLink], mesh: &Mesh) -> Self {
        Self {
            links,
            beds: CellBeds::of(mesh),
            breaches: links.iter().map(|_| BreachState::default()).collect(),
            step_start: Vec::new(),
            rows: Vec::new(),
        }
    }

    /// Take each breach into the step over `span` seconds, check the crest tables the step
    /// ending at `hour` reads and keep its starting stage. Gives the engine the faces the open
    /// breaches cut.
    fn begin_step(
        &mut self,
        area: &FlowArea,
        engine: &mut SweElm<'_>,
        hour: f32,
        span: [f64; 2],
    ) -> Result<(), String> {
        if self.links.is_empty() {
            return Ok(());
        }
        let stage = &engine.state().stage;
        let water = (area, &self.beds);
        for (link, breach) in self.links.iter().zip(&mut self.breaches) {
            link.begin_breach_step(breach, water, stage, span)?;
            refuse_cut_below_beds(area, &self.beds, breach, &link.layout.name)?;
            link.check_crest_reads(water, stage, hour, breach)?;
        }
        self.step_start.clear();
        self.step_start.extend_from_slice(stage);
        if self
            .links
            .iter()
            .any(|link| link.breach_identity().is_some())
        {
            let cut = self.breaches.iter().flat_map(BreachState::cut_faces);
            engine.set_cut_faces(cut.cloned().collect());
        }
        Ok(())
    }

    /// Stop the run when a piping breach ended the step at `stage` in reverse.
    fn end_step(&self, stage: &[f64]) -> Result<(), String> {
        for (link, breach) in self.links.iter().zip(&self.breaches) {
            link.check_breach(breach, &self.beds, stage)?;
        }
        Ok(())
    }

    /// The rows of the accepted state at `hour`.
    fn record(&mut self, area: &FlowArea, engine: &SweElm<'_>, hour: f32) -> Result<(), String> {
        if self.links.is_empty() {
            return Ok(());
        }
        let stage = &engine.state().stage;
        let report = if self.step_start.is_empty() {
            stage
        } else {
            &self.step_start
        };
        let flow = engine.output_discharge();
        // The sections are tracked whenever the run has a same-mesh connection.
        let sections = engine.output_sections();
        let row = self
            .links
            .iter()
            .zip(&self.breaches)
            .map(|(link, breach)| {
                link.result_sample(
                    (area, &self.beds),
                    stage,
                    stage,
                    report,
                    flow,
                    hour,
                    &[],
                    breach,
                    &|face| sections[face],
                )
            })
            .collect::<Result<_, _>>()?;
        self.rows.push(row);
        Ok(())
    }
}

/// Refuse an opening cut below the bed of a cell beside a cut face: the diffusion-wave route
/// lowers such a bed and slides the cell's volume table (`cell_beds`); SWE-ELM does not.
fn refuse_cut_below_beds(
    area: &FlowArea,
    beds: &CellBeds,
    breach: &BreachState,
    name: &str,
) -> Result<(), String> {
    for (face, bed) in breach.new_cut() {
        if area.mesh.faces[face]
            .cells
            .into_iter()
            .any(|cell| cell < beds.levels().len() && beds.above(cell, bed))
        {
            return Err(format!(
                "{name}: the SWE-ELM breach cuts face {face} to {bed} ft, below the bed of a \
                 cell beside it; lowering a cell bed is diffusion-wave only"
            ));
        }
    }
    Ok(())
}

/// Validate the fixed-step driver before the route is advertised or the solve starts.
pub(crate) fn preconditions(
    bundle: &Bundle,
    model: &Model,
    gates: GateSet,
) -> Result<DssIntervals, String> {
    // The SWE-ELM tally books perimeter face discharges only. A storage-area crest face carries
    // its connection flow as a prescribed face discharge and a same-mesh overflow (or its breach)
    // as an ordinary face flow, so both are booked; a two-mesh link's transfer is not. HEC-RAS
    // 7.0.2 bakes a region's Manning's n into the preprocessed face and cell tables, so the
    // hydraulics read the regions without a run-time override.
    if model.calibration.is_some()
        && (!gates.contains(Gate::SweRegions) || model.mesh_link_count() != 0)
    {
        return Err(
            "SWE-ELM calibration regions require the region output opt-in and no two-mesh link"
                .into(),
        );
    }
    for loss in model.infiltration.iter().flatten() {
        let hecras70 = model.ruleset == fast_unsteady_bundle::ruleset::RuleSet::Hecras70;
        if hecras70
            && ((loss.is_deficit_constant()
                && crate::route::swe_deficit_constant_admitted(loss.has_impervious()))
                || (loss.is_green_ampt()
                    && !loss.has_impervious()
                    && crate::route::swe_green_ampt_admitted()))
        {
            continue;
        }
        let (gate, what) = if loss.is_deficit_constant() {
            (Gate::DeficitConstant, "deficit-and-constant")
        } else if loss.is_green_ampt() {
            (Gate::GreenAmpt, "Green-Ampt")
        } else {
            (Gate::SweCurveNumber, "curve-number")
        };
        if !gates.contains(gate)
            && !(gate == Gate::SweCurveNumber
                && crate::route::swe_courant_curve_number_admitted(bundle)?)
        {
            return Err(format!(
                "SWE-ELM infiltration requires the {what} opt-in ({})",
                gate.name()
            ));
        }
    }
    let parameters = &bundle.summary.plan_parameters;
    // The SWE-LIA form covers normal depth with its own opt-in (`route::lia`).
    if model.pool_connection.is_none()
        && !gates.contains(Gate::SweNormalDepth)
        && !super::local_inertia(parameters)
        && model
            .boundaries
            .iter()
            .flatten()
            .any(|line| matches!(line.kind, BoundaryKind::NormalDepth { .. }))
    {
        return Err(
            "standalone SWE-ELM normal-depth boundaries require their experimental opt-in".into(),
        );
    }
    // Every structure's flag counts: a pool may stand beside same-mesh connections.
    if model.pool_connection.is_some()
        && bundle
            .h5
            .compound_number("Geometry/Structures/Attributes", "Use Velocity into 2D")?
            .iter()
            .any(|&flag| flag != 0.0)
    {
        return Err("SWE-ELM connection momentum transfer is unsupported".into());
    }
    if model.geometry.areas.len() != 1
        || model.areas[0].step.theta != 1.0
        || !matches!(parameters.get("2D Advanced Convergence"), Some(Value::Ints(a)) if a == &[0])
        || !matches!(parameters.get("2D Boundary Condition Volume Check"), Some(Value::Texts(a)) if a == &["False"])
    {
        return Err("SWE-ELM output requires one unit-theta area with fixed steps, prescribed boundaries and standard convergence".into());
    }
    let courant = model.native_courant.is_some();
    if courant {
        super::courant::preconditions(model)?;
    }
    if let Some(rain) = &model.precipitation {
        if rain.warmup_rate().is_some_and(|rate| rate != 0.0) && model.areas[0].warm_seconds > 0 {
            return Err("SWE-ELM area precipitation during warmup is unsupported".into());
        }
        let structures = bundle.h5.shape("Geometry/Structures/Attributes")?;
        let storage = bundle.h5.shape("Geometry/Storage Areas/Attributes")?;
        if structures.and_then(|s| s.first().copied()).unwrap_or(0) != 0
            || storage.and_then(|s| s.first().copied()).unwrap_or(0) != 0
            || model.ruleset != fast_unsteady_bundle::ruleset::RuleSet::Hecras70
        {
            return Err("SWE-ELM gridded rainfall requires the 7.0 ruleset and a plan without structures or storage areas".into());
        }
    }
    // Courant steps need not divide the DSS intervals; the tick clock checks the rest.
    let intervals = DssIntervals::read(bundle, if courant { 1 } else { model.base_step_seconds })?;
    let span = model.end - model.start;
    if span % model.output_seconds != 0 || span % intervals.hydrograph_seconds != 0 {
        return Err("SWE-ELM output intervals must divide the simulation span".into());
    }
    if !courant && model.precipitation.is_some() && span % model.base_step_seconds != 0 {
        return Err(
            "SWE-ELM gridded rainfall requires whole fixed steps through the simulation end".into(),
        );
    }
    Ok(intervals)
}

pub(crate) fn fixed_step_controls(bundle: &Bundle, model: &Model) -> Result<StepControls, String> {
    let parameters = &bundle.summary.plan_parameters;
    if model.geometry.areas.len() != 1
        || model.precipitation.is_some()
        || model.native_courant.is_some()
        || model.areas[0].step.theta != 1.0
        || !matches!(parameters.get("2D Advanced Convergence"), Some(Value::Ints(a)) if a == &[0])
        || !matches!(parameters.get("2D Boundary Condition Volume Check"), Some(Value::Texts(a)) if a == &["False"])
    {
        return Err("SWE-ELM output requires one unit-theta area with fixed steps, prescribed boundaries and standard convergence".into());
    }
    let setup = &model.areas[0];
    Ok(StepControls {
        seconds: model.base_step_seconds as f64,
        stage_tolerance: setup.step.stage_tolerance,
        volume_tolerance: setup.step.volume_tolerance,
        maximum_sweeps: setup.step.max_iterations + 1,
    })
}

fn run_fixed_step(
    bundle: &Bundle,
    model: &Model,
    intervals: &DssIntervals,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    workers: Option<std::sync::Arc<rayon::ThreadPool>>,
    device: bool,
) -> Result<Output, String> {
    let area = &model.geometry.areas[0];
    let boundaries = &model.boundaries[0];
    let setup = &model.areas[0];
    let dt = model.base_step_seconds;
    let times = axis(model.start, model.end, model.output_seconds)?;
    let end = model.end - model.start;
    let start = model
        .prior
        .as_ref()
        .map(|prior| (prior.stage(&area.mesh), prior.velocity()));
    let mut engine = SweElm::new_from(
        &bundle.h5,
        area,
        boundaries,
        make_solver(false),
        make_solver(true),
        start,
        // The flow-face ghost floor came from, and is graded on, the 2D bridges derivative.
        !model.bridges.is_empty(),
    )?;
    engine.set_workers(workers);
    if model.additional.any() {
        engine.track_face_outputs();
    }
    let mut output = AreaOutput::new(&area.mesh, boundaries, times.len(), true);
    let locations = model.reference_locations.first().filter(|l| !l.is_empty());
    output.reference = locations.map(|l| Samples::new(l, &area.mesh, l.initial_elevation));
    let mut regions = model.calibration.as_ref().map(RegionRun::start);
    let mut overflow = OverflowRows::new(&model.same_mesh_links, &area.mesh);
    let mut bridges =
        (!model.bridges.is_empty()).then(|| crate::bridge::DwBridges::new(&model.bridges));
    if let Some(bridges) = &bridges {
        output.bridges = bridges.output_series(area);
    }
    if regions.is_some() || locations.is_some() || !overflow.links.is_empty() {
        engine.track_sections(
            locations
                .into_iter()
                .flat_map(|l| &l.lines)
                .flat_map(|line| line.face_indices()),
        );
    }
    // A breach reads its tailwater at the interior face points from the last accepted sweep, and
    // so does a crest under tail water at its tail-water face points.
    if let Some(pool) = model.pool_connection.as_ref() {
        if pool.has_breach() {
            engine.track_sections(pool.breach_stage_face_ids());
        }
        let crest_faces = pool.crest_point_faces();
        if !crest_faces.is_empty() {
            engine.track_reference_stages(crest_faces.into_iter());
        }
    }
    engine.set_crest_wetted_area(super::crest_wetted_area_from_env()?);
    if device {
        enable_device(&mut engine, model)?;
    }
    let controls = StepControls {
        seconds: dt as f64,
        stage_tolerance: setup.step.stage_tolerance,
        volume_tolerance: setup.step.volume_tolerance,
        maximum_sweeps: setup.step.max_iterations + 1,
    };
    let warm = StepControls {
        seconds: setup.warm_step_seconds,
        ..controls
    };
    let step_hours = (warm.seconds / 3600.0) as f32;
    let perimeter_faces = model
        .pool_connection
        .as_ref()
        .map_or(&[][..], |pool| pool.segment_faces.as_slice());
    let mut pool = model.pool_connection.as_ref().map(PoolConnection::start);
    // A prior water surface starts the run as it is, without the area warm-up.
    let area_warmup = if model.prior.is_some() {
        0
    } else if pool.is_some() {
        (setup.warm_seconds as f64 / 3600.0 / f64::from(step_hours)) as usize
    } else {
        crate::model::area_warmup_steps(setup.warm_seconds, warm.seconds)
    };
    let steps = area_warmup + model.connection_warmup_steps;
    let ramp_hours = (setup.warm_seconds as f64 * setup.ramp_fraction / 3600.0) as f32;
    let mut diagnostic = AreaIteration::default();
    if steps == 0
        && let Some(pool) = &mut pool
    {
        pool.accepted = pool.initial_conditions(&engine.state().stage)?;
    }
    let mut connection_starting_profiles = None;
    for step in 1..=steps {
        // Coupled plans record the first connection warmup step in Starting Differences.
        let first_connection_warmup = step == area_warmup + 1 && model.connection_warmup_steps > 0;
        let prior_profile = first_connection_warmup
            .then(|| starting_profile(&engine.state().stage, &engine.state().normal_velocity));
        let weight = if ramp_hours > 0.0 {
            (step as f32 * step_hours / ramp_hours).min(1.0)
        } else {
            1.0
        };
        diagnostic = if let Some(pool) = &mut pool {
            let next = if step <= area_warmup {
                pool.initial_conditions(&engine.state().stage)?
            } else {
                pool.trial(
                    0.0,
                    warm.seconds,
                    &engine.state().stage,
                    warmup_outflow_fraction(steps - step, model.connection_warmup_steps),
                )?
            };
            let result =
                engine.step_coupled(0.0, Some(weight), warm, &next.face_flows, perimeter_faces)?;
            engine.record_connection_velocities(&next);
            pool.accepted = next;
            result.diagnostic
        } else {
            // A warm-up step ends at time zero, where no breach starts.
            overflow.begin_step(area, &mut engine, 0.0, [0.0; 2])?;
            if bridges.is_some() {
                bridge_drag(&mut bridges, &mut engine, area, warm.seconds);
                // A bridge plan may open on a partial grid (the coupled entry, no transfers).
                engine
                    .step_coupled(0.0, Some(weight), warm, &[], &[])?
                    .diagnostic
            } else {
                engine.step(0.0, Some(weight), warm)?.diagnostic
            }
        };
        if let Some(prior) = prior_profile {
            let first = starting_profile(&engine.state().stage, engine.output_velocity());
            connection_starting_profiles = Some([prior, first]);
        }
        // A block's first row reports the last warm-up sweep's perimeter rates, as on the
        // diffusion-wave route (`RegionRun::new`); the totals start at model start.
        if step == steps
            && let Some(regions) = &mut regions
        {
            regions.step_swe(engine.output_discharge(), 0.0);
        }
    }

    let mut rain = model
        .precipitation
        .as_ref()
        .map(|forcing| RainRun::new(area, forcing, model.infiltration[0].as_deref()));
    let mut volume = VolumeTally {
        start: total_storage(area, &engine.state().stage),
        rain_area: rain.as_ref().map(|rain| rain.cell_areas.iter().sum()),
        ..VolumeTally::default()
    };
    let mut velocity_started = vec![false; area.mesh.faces.len()];
    let mut storage_connection = Vec::new();
    let mut pool_results =
        model
            .pool_connection
            .as_ref()
            .zip(pool.as_ref())
            .map(|(geometry, pool)| {
                let initial = pool.result_sample();
                let extremes = [[initial.accepted_stage, 0.0]; 2];
                PoolResult {
                    geometry: geometry.output_geometry.clone(),
                    samples: vec![initial],
                    volume: PoolVolume {
                        storage_start: pool.storage_cubic_feet(),
                        ..Default::default()
                    },
                    extremes,
                }
            });
    for k in 0..=end / dt {
        let time = k * dt;
        let hour = (time as f64 / 3600.0) as f32;
        if k > 0 {
            overflow
                .begin_step(area, &mut engine, hour, [(time - dt) as f64, time as f64])
                .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?;
            if bridges.is_some() {
                bridge_drag(&mut bridges, &mut engine, area, dt as f64);
            }
            let result = if let Some((pool, output)) = pool.as_mut().zip(pool_results.as_mut()) {
                let stage = &engine.state().stage;
                let next = pool
                    .trial_with_sweep_stages(time as f64, dt as f64, stage, |face| {
                        engine.reference_stage(face)
                    })
                    .map_err(|e| format!("SWE-ELM connection at t={time} s: {e}"))?;
                let result = engine
                    .step_coupled(
                        time as f64,
                        None,
                        controls,
                        &next.face_flows,
                        perimeter_faces,
                    )
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?;
                // Native books the float32 gate and weir totals; with a breach, the
                // total of its segment transfers.
                volume.internal_inflow += f64::from(next.outflow_cfs()) * dt as f64;
                output.volume.external_inflow += f64::from(next.sample.inflow_cfs) * dt as f64;
                engine.record_connection_velocities(&next);
                pool.accepted = next;
                let sample = pool.result_sample();
                let days = (time as f64 / 3600.0) as f32 / 24.0;
                if sample.accepted_stage > output.extremes[0][0] {
                    output.extremes[0] = [sample.accepted_stage, days];
                }
                if sample.accepted_stage < output.extremes[1][0] {
                    output.extremes[1] = [sample.accepted_stage, days];
                }
                output.samples.push(sample);
                result
            } else if let Some(rain) = &mut rain {
                rain.sample(controls.seconds)
                    .map_err(|e| format!("SWE-ELM rainfall at t={time} s: {e}"))?;
                let result = engine
                    .step_with_rain(time as f64, controls, &rain.volumes)
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?;
                volume.rain += rain.accept();
                result
            } else if bridges.is_some() {
                engine
                    .step_coupled(time as f64, None, controls, &[], &[])
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?
            } else {
                engine
                    .step(time as f64, None, controls)
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?
            };
            diagnostic = result.diagnostic;
            if let Some(regions) = &mut regions {
                regions.step_swe(engine.output_discharge(), dt as f64);
            }
            volume.accept(area, boundaries, &engine, time as f64, dt as f64);
            overflow
                .end_step(&engine.state().stage)
                .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?;
        }
        overflow.record(area, &engine, hour)?;
        output.iterations.push(diagnostic);
        record_summary(
            output.summary.as_mut().expect("requested area summary"),
            area,
            &engine,
            time,
            diagnostic,
            &mut velocity_started,
        );
        let base = time % model.output_seconds == 0;
        let dss = time % intervals.hydrograph_seconds == 0;
        if base {
            if let Some(pool) = &pool {
                storage_connection.push(pool.accepted.sample);
            }
            if let Some(rain) = &rain {
                rain.record(&mut output);
            }
        }
        if base || dss {
            if let Some(bridges) = &bridges {
                let state = &engine.state().stage;
                let samples = bridges.samples(area, state, engine.output_discharge());
                for (series, sample) in output.bridges.iter_mut().zip(samples) {
                    if dss {
                        series.hydrograph.push(sample.clone());
                    }
                    if base {
                        series.base.push(sample);
                    }
                }
            }
            if let Some((locations, samples)) = locations.zip(output.reference.as_mut()) {
                samples.record_swe(locations, area, &engine, k == 0, base, dss);
            }
            if let Some(regions) = &mut regions {
                for (slot, due) in [base, dss].into_iter().enumerate() {
                    if due {
                        regions.write_swe(slot, time as f64 / 3600.0, area, &engine.state().stage);
                    }
                }
            }
            let seconds = if k == 0 && steps > 0 {
                warm.seconds
            } else {
                dt as f64
            };
            record_with_start(
                &mut output,
                area,
                &engine,
                model.additional,
                seconds as f32,
                base,
                dss,
                k == 0,
                model.prior.as_ref(),
                LineRules {
                    flows_at_start: bridges.is_some() && model.connection_warmup_steps > 0,
                    unstepped: steps == 0 && model.plan_warmup_count == 0,
                    precipitation: model.precipitation_group,
                },
            );
            crate::hydro::publish(&area.name, &output, locations)?;
        }
    }
    if let Some(
        [
            (first_stage, first_velocity),
            (second_stage, second_velocity),
        ],
    ) = connection_starting_profiles
    {
        let summary = output.summary.as_mut().expect("requested area summary");
        summary.starting_stage = [first_stage, second_stage];
        summary.starting_velocity = [first_velocity, second_velocity];
    }
    let end_storage = total_storage(area, &engine.state().stage);
    if let Some((result, pool)) = pool_results.as_mut().zip(pool.as_ref()) {
        result.volume.storage_end = pool.storage_cubic_feet();
        result.volume.boundary_inflow = volume.inflow;
        result.volume.boundary_outflow = volume.outflow;
        result.volume.mesh_start = volume.start;
        result.volume.mesh_end = end_storage;
    }
    output.volume_accounting = volume.finish(end_storage);
    Ok(Output {
        step_seconds: vec![dt as f32; times.len()],
        computation_times: (0..=end / dt).map(|k| model.start + k * dt).collect(),
        times,
        storage_connection,
        // SWE-ELM does not route two-mesh links.
        mesh_links: Vec::new(),
        mesh_link_steps: Vec::new(),
        same_mesh_steps: overflow.rows,
        pool_results,
        areas: vec![output],
        calibration_regions: regions.map(RegionRun::finish),
    })
}

/// The additional series of one base-output row, all from the last accepted sweep (on the
/// starting row, the last warmup sweep): `Face Flow` (the face discharge), `Face Water Surface`
/// (the stage of the face section, floored at the invert on a perimeter face), `Face Shear
/// Stress` and `Cell Velocity`. On the starting row a perimeter face reports its stage and shear
/// through [`starting_perimeter_section`]. Before any sweep the stage, flow and shear are zero.
fn record_face_outputs(
    output: &mut AreaOutput,
    area: &FlowArea,
    engine: &SweElm<'_>,
    additional: AdditionalOutputs,
    initial: bool,
) {
    let mesh = &area.mesh;
    let velocity = engine.output_velocity();
    let faces = velocity.len();
    let starting: Vec<_> = (0..faces)
        .map(|face| {
            initial
                .then(|| starting_perimeter_section(area, face, &engine.state().stage))
                .flatten()
        })
        .collect();
    let flow = engine.output_discharge();
    if additional.face_flow {
        // On the starting row HEC-RAS 7.0.2 writes a stage-boundary face's `Face Flow` as its
        // written `Face Velocity` times the face area at its starting `Face Water Surface` (the
        // own-cell section), not its boundary flow: within 0.023 cfs of the native value on the
        // Chippewa_2D SWE-ELM Courant reference, where the boundary flow differs by 24 cfs.
        let mut starting_flow: Vec<Option<f32>> = vec![None; if initial { faces } else { 0 }];
        if initial {
            for (_, line) in engine.boundary_samples() {
                for face in line {
                    if matches!(face.prescription, Prescription::Stage)
                        && let Some((_, section, _)) = &starting[face.index]
                    {
                        let written = f64::from(velocity[face.index] as f32);
                        starting_flow[face.index] = Some((written * section.area) as f32);
                    }
                }
            }
        }
        output
            .face_flow
            .extend(flow.iter().enumerate().map(|(face, &q)| {
                starting_flow
                    .get(face)
                    .copied()
                    .flatten()
                    .unwrap_or(q as f32)
            }));
    }
    if additional.face_water_surface {
        match engine.output_face_stage() {
            Some(stages) => output
                .face_water_surface
                .extend(stages.iter().enumerate().map(|(face, &stage)| {
                    let invert = f64::from(mesh.faces[face].minimum_elevation);
                    let stage = match (&starting[face], mesh.boundary_cell(face)) {
                        (Some((stage, _, _)), _) => *stage,
                        (None, Some(_)) => stage.max(invert),
                        (None, None) => stage,
                    };
                    stage as f32
                })),
            None => output
                .face_water_surface
                .extend(std::iter::repeat_n(0.0, faces)),
        }
    }
    if additional.summary_face_shear {
        let sections = |face: usize| {
            starting[face]
                .as_ref()
                .map(|start| (start.2, start.1.manning_n))
        };
        match engine.output_shear_stress(sections) {
            Some(shear) => output.face_shear_stress.extend(shear),
            None => output
                .face_shear_stress
                .extend(std::iter::repeat_n(0.0, faces)),
        }
    }
    if additional.cell_velocity {
        // The fit weighs each face by the area its reported flow and velocity imply.
        let weights: Vec<f64> = (0..faces)
            .map(|face| {
                let v = velocity[face];
                if v == 0.0 {
                    0.0
                } else {
                    (flow[face] / v).abs()
                }
            })
            .collect();
        crate::cell_velocity::append_cell_velocities(
            mesh,
            velocity,
            &weights,
            &mut output.cell_velocity_x,
            &mut output.cell_velocity_y,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    output: &mut AreaOutput,
    area: &FlowArea,
    engine: &SweElm<'_>,
    additional: AdditionalOutputs,
    step_seconds: f32,
    base: bool,
    dss: bool,
    initial: bool,
    prior: Option<&PriorState>,
) {
    record_with_start(
        output,
        area,
        engine,
        additional,
        step_seconds,
        base,
        dss,
        initial,
        prior,
        LineRules::default(),
    );
}

/// How [`record_with_start`] writes the boundary lines of a run.
#[derive(Clone, Copy, Debug, Default)]
struct LineRules {
    /// The first row reports the imposed flows of the last combined warm-up step.
    flows_at_start: bool,
    /// The area takes no step before the first row: no warm-up steps (plan count zero), no ramp
    /// and no prior water surface. The first row then reports as the diffusion-wave writer's
    /// ([`crate::start_row`]): each imposed-flow face at its cell stage with the unramped start
    /// value split over the line, the line at its lowest face stage, and each normal-depth face
    /// at its invert while it carries no flow (HEC-RAS 7.0.2, m012k benchmark SWE-ELM run).
    unstepped: bool,
    /// Native's per-area precipitation flag (`Model::precipitation_group`): it selects the
    /// normal-depth line stage rule ([`crate::forcing::normal_depth_line_stage`]).
    precipitation: bool,
}

/// [`record`] with the boundary-line `rules` of the run.
#[allow(clippy::too_many_arguments)]
fn record_with_start(
    output: &mut AreaOutput,
    area: &FlowArea,
    engine: &SweElm<'_>,
    additional: AdditionalOutputs,
    step_seconds: f32,
    base: bool,
    dss: bool,
    initial: bool,
    prior: Option<&PriorState>,
    rules: LineRules,
) {
    let LineRules {
        flows_at_start,
        unstepped,
        precipitation,
    } = rules;
    let stage = &engine.state().stage;
    let velocities = engine.output_velocity();
    let discharge = engine.output_discharge();
    let mesh = &area.mesh;
    // The first row of a prior-water-surface start reports each imposed-flow face with the
    // start value split over the line, at the face invert raised to the area's initial
    // elevation, and the line at its lowest face stage (as the diffusion-wave writer does).
    let prior_start = prior.filter(|_| initial);
    let unstepped = unstepped && initial && prior_start.is_none() && !flows_at_start;
    for (line, (flow_stage, faces)) in output.boundaries.iter_mut().zip(engine.boundary_samples()) {
        let sample = |face: &super::boundary::PrescribedFace| {
            if let Some(prior) = prior_start
                && let Prescription::Flow(prescribed) = face.prescription
            {
                let outward = f64::from(face.outward_sign) * prescribed;
                let flow = if outward == 0.0 { 0.0 } else { -outward };
                return [prior.first_row_flow_face(mesh, face.index), flow as f32];
            }
            let invert = mesh.faces[face.index].minimum_elevation;
            if unstepped {
                match face.prescription {
                    Prescription::Flow(prescribed) => {
                        // The unramped start value the boundaries hold before the first step,
                        // +0.0 on a dry face; the face at its cell stage, not floored.
                        let outward = f64::from(face.outward_sign) * prescribed;
                        let flow = if outward == 0.0 { 0.0 } else { -outward };
                        return [stage[face.cell] as f32, flow as f32];
                    }
                    Prescription::NormalDepth(_) => {
                        let outward = f64::from(face.outward_sign) * discharge[face.index];
                        let elevation = if outward == 0.0 {
                            invert
                        } else {
                            (stage[face.cell] as f32).max(invert)
                        };
                        return [elevation, outward as f32];
                    }
                    _ => {}
                }
            }
            let outward = f64::from(face.outward_sign) * discharge[face.index];
            let flow = match face.prescription {
                // After a combined (connection) warm-up the first row reports the flows the
                // last warm-up step imposed (BaldEagle p05 bridges: 499.99997 cfs, 7.0.2).
                Prescription::Flow(_) if initial && !flows_at_start => 0.0,
                Prescription::Flow(_) if outward == 0.0 => -0.0,
                Prescription::Flow(_) => -outward,
                Prescription::Stage if outward == 0.0 => 0.0,
                Prescription::Stage | Prescription::NormalDepth(_) => outward,
                Prescription::Connection(_) => {
                    unreachable!("connection faces are outside external lines")
                }
            };
            [face.output_elevation, flow as f32]
        };
        let samples: Vec<_> = faces.iter().map(sample).collect();
        let stage = match faces[0].prescription {
            Prescription::NormalDepth(_) => {
                crate::forcing::normal_depth_line_stage(&samples, precipitation)
            }
            Prescription::Flow(_) if prior_start.is_some() || unstepped => samples
                .iter()
                .map(|row| row[0])
                .fold(f32::INFINITY, f32::min),
            Prescription::Flow(_) => crate::forcing::flow_line_stage(&samples),
            _ => flow_stage.unwrap_or(samples[0][0]),
        };
        let flow = crate::forcing::line_total(samples.iter().map(|row| row[1]));
        for block in [
            base.then_some(&mut line.base),
            dss.then_some(&mut line.hydrograph),
        ]
        .into_iter()
        .flatten()
        {
            block.total.push([stage, flow]);
            block.stages.extend(samples.iter().map(|row| row[0]));
            block.flows.extend(samples.iter().map(|row| row[1]));
        }
    }

    let mut maximum_velocity = (0.0, -1);
    for (face, &velocity) in velocities.iter().enumerate() {
        let velocity = velocity as f32;
        if base {
            output.face_velocity.push(velocity);
        }
        if maximum_velocity.1 < 0 || velocity.abs() > maximum_velocity.0 {
            maximum_velocity = (velocity.abs(), face as i32);
        }
    }
    if base {
        let start = output.water_surface.len();
        output.water_surface.extend(stage.iter().map(|&z| z as f32));
        // HEC-RAS 7.0.2 writes an imposed-flow face's ghost cell at max(cell stage, face invert)
        // on every row, whatever stage the sweep gave the ghost (the m012k-m623k benchmark SWE-ELM
        // runs: dry inflow faces at their inverts, up to 10 ft above the cell stage). The output
        // only: the engine's own ghost stays as it solved.
        for (_, faces) in engine.boundary_samples() {
            for face in faces {
                if let Prescription::Flow(_) = face.prescription {
                    let ghost = mesh.faces[face.index].cells[usize::from(face.outward_sign > 0)];
                    let floor = mesh.faces[face.index].minimum_elevation;
                    let value = &mut output.water_surface[start + ghost];
                    *value = (stage[face.cell] as f32).max(floor);
                }
            }
        }
        // The first row of a prior-water-surface start reports the ghost cells at their prior
        // values, raised to the face inverts.
        if let Some(prior) = prior_start {
            for (face, f) in mesh.faces.iter().enumerate() {
                if let Some((cell, _)) = mesh.boundary_cell(face) {
                    let ghost = if f.cells[0] == cell {
                        f.cells[1]
                    } else {
                        f.cells[0]
                    };
                    output.water_surface[start + ghost] = prior.first_row_ghost(mesh, ghost, face);
                }
            }
        }
        record_face_outputs(output, area, engine, additional, initial);
    }
    let mut volume = 0.0;
    let mut maximum = (f64::NEG_INFINITY, -1);
    let mut minimum = (f64::INFINITY, -1);
    for (cell, &z) in stage[..mesh.physical_cell_count].iter().enumerate() {
        if z > f64::from(mesh.cells[cell].minimum_elevation) {
            if z > maximum.0 {
                maximum = (z, cell as i32);
            }
            if z < minimum.0 {
                minimum = (z, cell as i32);
            }
            volume += cell_volume(area, cell, z);
        }
    }
    if maximum.1 < 0 {
        let lowest = stage[..mesh.physical_cell_count]
            .iter()
            .copied()
            .reduce(f64::min)
            .unwrap_or(0.0);
        maximum.0 = lowest;
        minimum.0 = lowest;
    }
    let computation = AreaComputation {
        step_seconds,
        volume_acre_feet: mesh.reported_acre_feet(volume),
        maximum_velocity,
        maximum_stage: (maximum.0 as f32, maximum.1),
        minimum_stage: (minimum.0 as f32, minimum.1),
        courant: None,
    };
    if base {
        output.computations.push(computation);
    }
    if dss {
        output.hydrograph_computations.push(computation);
    }
}

fn starting_profile(stage: &[f64], velocity: &[f64]) -> (Vec<f32>, Vec<f32>) {
    let stage = stage.iter().map(|&z| z as f32).collect();
    let velocity = velocity.iter().map(|&v| v as f32).collect();
    (stage, velocity)
}

pub(crate) fn record_summary(
    summary: &mut AreaSummary,
    area: &FlowArea,
    engine: &SweElm<'_>,
    elapsed: i64,
    diagnostic: AreaIteration,
    velocity_started: &mut [bool],
) {
    record_summary_at(
        summary,
        area,
        engine,
        elapsed as f64,
        diagnostic,
        velocity_started,
    );
}

/// [`record_summary`] at an elapsed time in seconds that need not be whole (Courant steps).
pub(crate) fn record_summary_at(
    summary: &mut AreaSummary,
    area: &FlowArea,
    engine: &SweElm<'_>,
    elapsed: f64,
    diagnostic: AreaIteration,
    velocity_started: &mut [bool],
) {
    let initial = elapsed == 0.0;
    let starting = if initial {
        Some(0)
    } else {
        summary.starting_stage[1].is_empty().then_some(1)
    };
    let days = ((elapsed / 3600.0) as f32) / 24.0;
    let stages = &engine.state().stage;
    let velocities = engine.output_velocity();
    if let Some(index) = starting {
        let (stage, velocity) = starting_profile(stages, velocities);
        summary.starting_stage[index] = stage;
        summary.starting_velocity[index] = velocity;
    }
    for (cell, (&z, geometry)) in stages
        .iter()
        .zip(&area.mesh.cells)
        .take(area.mesh.physical_cell_count)
        .enumerate()
    {
        let value = f64::from(z as f32);
        if initial || value > summary.maximum_stage[cell].value {
            summary.maximum_stage[cell] = Extremum { value, days };
        }
        if !initial && (starting.is_some() || value < summary.minimum_stage[cell].value) {
            summary.minimum_stage[cell] = Extremum { value, days };
        }
        if !initial {
            let previous =
                engine.outer_reference_stage()[cell].max(f64::from(geometry.minimum_elevation));
            let value = (z - previous).abs();
            if value > summary.maximum_error[cell].value {
                summary.maximum_error[cell] = Extremum { value, days };
            }
        }
    }
    for (face, (&v, started)) in velocities.iter().zip(velocity_started).enumerate() {
        let value = f64::from(v as f32);
        if !initial && value != 0.0 {
            if *started && value.abs() > summary.maximum_velocity[face].value.abs() {
                summary.maximum_velocity[face] = Extremum { value, days };
            }
            *started = true;
        }
        if !initial
            && (starting.is_some() || value.abs() < summary.minimum_velocity[face].value.abs())
        {
            summary.minimum_velocity[face] = Extremum { value, days };
        }
    }
    if !initial && let Ok(cell) = usize::try_from(diagnostic.correction.1) {
        summary.last_iteration[cell] += 1;
        if diagnostic.status < 0 {
            summary.cumulative_iteration[cell] += 1;
        }
    }
}

fn cell_volume(area: &FlowArea, cell: usize, stage: f64) -> f64 {
    cell_storage(
        area.tables.cell_volume.curve(cell),
        f64::from(area.mesh.cells[cell].surface_area),
        stage,
    )
    .0
}

pub(crate) fn total_storage(area: &FlowArea, stages: &[f64]) -> f64 {
    stages[..area.mesh.physical_cell_count]
        .iter()
        .enumerate()
        .map(|(cell, &stage)| cell_volume(area, cell, stage))
        .sum()
}

/// Step depths and volumes share one source so the solve and accounting book the same water.
pub(super) struct RainRun<'a> {
    forcing: &'a GriddedRain,
    state: RainState,
    loss: Option<LossState<'a>>,
    hours: f64,
    pub(super) cell_areas: Vec<f64>,
    depths: Vec<f64>,
    totals: Vec<f64>,
    pub(super) volumes: Vec<f64>,
}

impl<'a> RainRun<'a> {
    pub(super) fn new(
        area: &FlowArea,
        forcing: &'a GriddedRain,
        loss: Option<&'a InfiltrationLoss>,
    ) -> Self {
        let count = area.mesh.physical_cell_count;
        Self {
            forcing,
            state: forcing.state(0),
            loss: loss.map(InfiltrationLoss::state),
            hours: 0.0,
            cell_areas: area.mesh.cells[..count]
                .iter()
                .map(|cell| f64::from(cell.surface_area))
                .collect(),
            depths: vec![0.0; count],
            totals: vec![0.0; count],
            volumes: vec![0.0; count],
        }
    }

    fn sample(&mut self, seconds: f64) -> Result<(), String> {
        self.sample_to(self.hours + seconds / 3600.0, seconds)
    }

    /// Sample the step from the last sampled hour to `end` hours, `seconds` long. A Courant step
    /// ends on the clock's own hour, which a running sum of step lengths need not reproduce.
    pub(super) fn sample_to(&mut self, end: f64, seconds: f64) -> Result<(), String> {
        self.forcing.step_rates(
            0,
            &mut self.state,
            self.hours,
            end,
            seconds,
            &mut self.depths,
        )?;
        let span = (end - self.hours) * 3600.0;
        self.hours = end;
        // Preserve gross depths for precipitation output. Only excess enters continuity.
        self.volumes.copy_from_slice(&self.depths);
        if let Some(loss) = &mut self.loss {
            loss.route_trial(seconds, &mut self.volumes)?;
        }
        for ((depth, volume), &area) in self
            .depths
            .iter_mut()
            .zip(&mut self.volumes)
            .zip(&self.cell_areas)
        {
            *depth *= span;
            *volume = (*volume * span) * area;
        }
        Ok(())
    }

    pub(super) fn accept(&mut self) -> f64 {
        if let Some(loss) = &mut self.loss {
            loss.accept_trial();
        }
        for (total, depth) in self.totals.iter_mut().zip(&self.depths) {
            *total += depth;
        }
        self.volumes.iter().sum()
    }

    pub(super) fn record(&self, output: &mut AreaOutput) {
        let values = &mut output.cumulative_precipitation_inches;
        let end = values.len() + output.cell_count;
        values.extend(self.totals.iter().map(|&depth| depth as f32 * 12.0));
        values.resize(end, 0.0);
        if let Some(loss) = &self.loss {
            output
                .cumulative_infiltration_inches
                .extend(loss.cumulative_infiltration_inches());
            output.cumulative_infiltration_inches.resize(end, 0.0);
            output
                .cumulative_excess_inches
                .extend(loss.cumulative_excess_ft().map(|d| (12.0 * d) as f32));
            output.cumulative_excess_inches.resize(end, 0.0);
            // A deficit-and-constant layer also writes its cumulative percolation, as the
            // diffusion-wave route does.
            if let Some(percolation) = loss.cumulative_percolation_inches() {
                output.cumulative_percolation_inches.extend(percolation);
                output.cumulative_percolation_inches.resize(end, 0.0);
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct VolumeTally {
    pub(crate) start: f64,
    pub(crate) inflow: f64,
    pub(crate) internal_inflow: f64,
    pub(crate) outflow: f64,
    pub(super) rain: f64,
    pub(super) rain_area: Option<f64>,
}

impl VolumeTally {
    pub(crate) fn accept(
        &mut self,
        area: &FlowArea,
        boundaries: &[BoundaryLine],
        engine: &SweElm<'_>,
        time: f64,
        seconds: f64,
    ) {
        for line in boundaries {
            if let BoundaryKind::Flow { series, .. } = &line.kind {
                self.add(-series.at(time) * seconds);
            } else {
                for face in &line.faces {
                    let (_, sign) = area.mesh.boundary_cell(face.index).unwrap();
                    self.add(f64::from(sign) * engine.output_discharge()[face.index] * seconds);
                }
            }
        }
    }

    fn add(&mut self, outward: f64) {
        if outward > 0.0 {
            self.outflow += outward;
        } else {
            self.inflow -= outward;
        }
    }

    pub(crate) fn finish(self, end: f64) -> VolumeAccounting {
        let mut inflow = self.inflow + self.internal_inflow;
        let precipitation_excess = self.rain_area.map(|area| {
            inflow += self.rain;
            [
                (self.rain / ACRE_FOOT) as f32,
                if area > 0.0 {
                    (12.0 * self.rain / area) as f32
                } else {
                    0.0
                },
            ]
        });
        let error = (end - self.start) - (inflow - self.outflow);
        let available = self.start + inflow;
        VolumeAccounting {
            error: (error / ACRE_FOOT) as f32,
            error_percent: if available > 0.0 {
                ((error / available).abs() * 100.0) as f32
            } else {
                0.0
            },
            precipitation_excess,
            flux_in: (inflow / ACRE_FOOT) as f32,
            flux_out: (self.outflow / ACRE_FOOT) as f32,
            volume_start: (self.start / ACRE_FOOT) as f32,
            volume_end: (end / ACRE_FOOT) as f32,
            ..VolumeAccounting::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_number_routes_only_excess_and_pads_ghost_cells() {
        let geometry = crate::geometry::Geometry {
            areas: vec![crate::forcing::tests::two_cell_area()],
        };
        let area = &geometry.areas[0];
        let date = "01Jan2000 00:00:00";
        let rain = GriddedRain::read_area_hydrograph(
            fast_unsteady_bundle::precipitation_hydrograph::AreaPrecipitation {
                area: area.name.clone(),
                start_date: date.into(),
                ordinates: vec![[0., 0.], [0.125, 2.]],
            },
            &geometry,
            fast_unsteady_results::time::parse_datetime(date).unwrap(),
        )
        .unwrap();
        let loss = InfiltrationLoss::fully_pervious_curve_numbers(&[50., 100.]);
        let mut run = RainRun::new(area, &rain, Some(&loss));
        let mut output = AreaOutput::new(&area.mesh, &[], 2, true);
        run.sample(10800.).unwrap();
        run.record(&mut output);
        assert_eq!(output.cumulative_infiltration_inches, [0.; 4]);
        assert!(run.volumes[0].abs() < 1e-10);
        assert!((run.accept() - 100. / 6.).abs() < 1e-5);
        run.record(&mut output);
        for &gross in &output.cumulative_precipitation_inches[4..6] {
            assert!((gross - 2.).abs() <= f32::EPSILON);
        }
        assert_eq!(&output.cumulative_precipitation_inches[6..], &[0., 0.]);
        assert!((output.cumulative_infiltration_inches[4] - 2.).abs() <= f32::EPSILON);
        assert_eq!(&output.cumulative_infiltration_inches[5..], &[0., 0., 0.]);
        assert!((output.cumulative_excess_inches[5] - 2.).abs() < 1e-5);
    }

    /// A deficit-and-constant layer under SWE-ELM: while the deficit takes the rain, nothing
    /// reaches the surface; the cumulative infiltration, excess and percolation are written for
    /// the physical cells and padded over the ghost cells.
    #[test]
    fn deficit_constant_routes_only_excess_and_writes_percolation() {
        let geometry = crate::geometry::Geometry {
            areas: vec![crate::forcing::tests::two_cell_area()],
        };
        let area = &geometry.areas[0];
        let date = "01Jan2000 00:00:00";
        let rain = GriddedRain::read_area_hydrograph(
            fast_unsteady_bundle::precipitation_hydrograph::AreaPrecipitation {
                area: area.name.clone(),
                start_date: date.into(),
                ordinates: vec![[0., 0.], [0.125, 2.]],
            },
            &geometry,
            fast_unsteady_results::time::parse_datetime(date).unwrap(),
        )
        .unwrap();
        // Cell 0 has room for all of the rain; cell 1 has no deficit and no percolation.
        let loss = InfiltrationLoss::fully_pervious_deficit_constant(&[
            [10.0, 10.0, 0.0],
            [0.0, 0.0, 0.0],
        ]);
        assert!(loss.is_deficit_constant());
        let mut run = RainRun::new(area, &rain, Some(&loss));
        let mut output = AreaOutput::new(&area.mesh, &[], 2, true);
        run.record(&mut output);
        assert_eq!(output.cumulative_percolation_inches, [0.; 4]);
        run.sample(10800.).unwrap();
        assert!(run.volumes[0].abs() < 1e-10, "{}", run.volumes[0]);
        assert!(run.volumes[1] > 0.0);
        run.accept();
        run.record(&mut output);
        assert!((output.cumulative_infiltration_inches[4] - 2.).abs() < 1e-5);
        assert!(output.cumulative_infiltration_inches[5].abs() < 1e-5);
        assert!(output.cumulative_excess_inches[4].abs() < 1e-5);
        assert!((output.cumulative_excess_inches[5] - 2.).abs() < 1e-5);
        assert_eq!(output.cumulative_percolation_inches.len(), 8);
        assert_eq!(&output.cumulative_percolation_inches[6..], &[0., 0.]);
    }

    #[test]
    fn rainfall_requires_the_explicit_opt_in() {
        assert!(swe_rain_refusal(false, false).is_none());
        let refused = swe_rain_refusal(true, false).expect("gridded rain must refuse by default");
        assert_eq!(refused.key, crate::route::UNQUALIFIED_RAIN);
        assert!(swe_rain_refusal(true, true).is_none());
    }

    #[cfg(feature = "faer")]
    #[test]
    fn rainfall_wets_a_closed_cell_by_the_exact_source_volume() {
        use crate::htab::{FaceMemo, HydraulicTables, Tables};
        use crate::mesh::{Cell, Face, Mesh, OrientedFace};
        use fast_unsteady_h5::build::{attr_f32, i32_dataset};
        use fast_unsteady_h5::{File, write_new};

        let mut cells = vec![Cell {
            center: [5.0, 5.0],
            minimum_elevation: 10.0,
            surface_area: 100.0,
            faces: 0..4,
        }];
        cells.extend((0..4).map(|_| Cell {
            center: [0.0, 0.0],
            minimum_elevation: 10.0,
            surface_area: 0.0,
            faces: 4..4,
        }));
        let faces = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
            .into_iter()
            .enumerate()
            .map(|(face, unit_normal)| Face {
                cells: [0, face + 1],
                points: [face, (face + 1) % 4],
                unit_normal,
                length: 10.0,
                minimum_elevation: 10.0,
            })
            .collect();
        let area = FlowArea::new(
            "Closed cell".into(),
            Mesh::with_edge_vectors(
                cells,
                faces,
                vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
                1,
                (0..4)
                    .map(|face| OrientedFace {
                        face,
                        orientation: 1,
                    })
                    .collect(),
            ),
            HydraulicTables {
                cell_volume: std::sync::Arc::new(Tables {
                    ranges: std::iter::once(0..2).collect(),
                    values: vec![[10.0, 0.0], [11.0, 100.0]],
                }),
                face_area: std::sync::Arc::new(Tables {
                    ranges: vec![0..0; 4],
                    values: Vec::new(),
                }),
                face_memo: FaceMemo::default(),
            },
        );
        let dataset = |name: &str, shape: &[u64], values: &[i32]| {
            i32_dataset(
                &format!("Geometry/2D Flow Areas/{}/FacePoints {name}", area.name),
                shape,
                values,
                vec![],
            )
        };
        let image = File {
            group_attrs: vec![(
                "Plan Data/Plan Parameters".into(),
                vec![attr_f32("Gravity", 32.174)],
            )],
            datasets: vec![
                dataset(
                    "Face and Orientation Values",
                    &[8, 2],
                    &[3, -1, 0, 1, 0, -1, 1, 1, 1, -1, 2, 1, 2, -1, 3, 1],
                ),
                dataset(
                    "Face and Orientation Info",
                    &[4, 2],
                    &[0, 2, 2, 2, 4, 2, 6, 2],
                ),
                dataset(
                    "Cell Index Values",
                    &[12],
                    &[4, 0, 1, 1, 0, 2, 2, 0, 3, 3, 0, 4],
                ),
                dataset("Cell Info", &[4, 2], &[0, 3, 3, 3, 6, 3, 9, 3]),
                dataset("Is Perimeter", &[4], &[1, 1, 1, 1]),
            ],
            ..File::default()
        };
        let path =
            std::env::temp_dir().join(format!("swe-rain-closed-cell-{}.hdf", std::process::id()));
        write_new(&image, &path).expect("write closed-cell HDF");
        let h5 = fast_unsteady_bundle::hdf::H5::open(&path).unwrap();
        let mut solver = SweElm::new(
            &h5,
            &area,
            &[],
            crate::dw::faer_solver(),
            crate::dw::faer_solver(),
        )
        .unwrap();
        let controls = StepControls {
            seconds: 20.0,
            stage_tolerance: 1e-8,
            volume_tolerance: 1e-8,
            maximum_sweeps: 5,
        };
        let mut tally = VolumeTally {
            rain_area: Some(100.0),
            ..VolumeTally::default()
        };
        assert_eq!(total_storage(&area, &solver.state().stage), 0.0);
        assert!(solver.step_with_rain(20.0, controls, &[-1.0]).is_err());
        for k in 1..=2 {
            solver
                .step_with_rain(f64::from(k) * 20.0, controls, &[50.0])
                .unwrap();
            tally.rain += 50.0;
            assert_eq!(total_storage(&area, &solver.state().stage), tally.rain);
        }
        let accounting = tally.finish(total_storage(&area, &solver.state().stage));
        assert_eq!(accounting.error, 0.0);
        assert_eq!(accounting.precipitation_excess.unwrap()[1], 12.0);
        drop(h5);
        std::fs::remove_file(path).unwrap();
    }

    /// A standalone step on a nearly dry mesh opens on the previous-stage selection, as
    /// native does, instead of refusing the opening partial sweep: ten closed cells, one wetted
    /// by rain, then dry steps that select that cell and its ghosts only.
    #[cfg(feature = "faer")]
    #[test]
    fn dry_start_step_opens_on_the_wet_selection() {
        use crate::htab::{FaceMemo, HydraulicTables, Tables};
        use crate::mesh::{Cell, Face, Mesh, OrientedFace};
        use fast_unsteady_h5::build::{attr_f32, i32_dataset};
        use fast_unsteady_h5::{File, write_new};

        const SQUARES: usize = 10;
        let ghost = |square: usize, face: usize| SQUARES + 4 * square + face;
        let mut cells: Vec<_> = (0..SQUARES)
            .map(|square| Cell {
                center: [20.0 * square as f64 + 5.0, 5.0],
                minimum_elevation: 10.0,
                surface_area: 100.0,
                faces: 4 * square..4 * square + 4,
            })
            .collect();
        cells.extend((0..4 * SQUARES).map(|_| Cell {
            center: [0.0, 0.0],
            minimum_elevation: 10.0,
            surface_area: 0.0,
            faces: 4 * SQUARES..4 * SQUARES,
        }));
        let normals = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
        let faces = (0..SQUARES)
            .flat_map(|square| {
                normals
                    .into_iter()
                    .enumerate()
                    .map(move |(face, unit_normal)| Face {
                        cells: [square, ghost(square, face)],
                        points: [4 * square + face, 4 * square + (face + 1) % 4],
                        unit_normal,
                        length: 10.0,
                        minimum_elevation: 10.0,
                    })
            })
            .collect();
        let points = (0..SQUARES)
            .flat_map(|square| {
                let x = 20.0 * square as f64;
                [[x, 0.0], [x + 10.0, 0.0], [x + 10.0, 10.0], [x, 10.0]]
            })
            .collect();
        let area = FlowArea::new(
            "Closed cells".into(),
            Mesh::with_edge_vectors(
                cells,
                faces,
                points,
                SQUARES,
                (0..4 * SQUARES)
                    .map(|face| OrientedFace {
                        face,
                        orientation: 1,
                    })
                    .collect(),
            ),
            HydraulicTables {
                cell_volume: std::sync::Arc::new(Tables {
                    ranges: (0..SQUARES)
                        .map(|square| 2 * square..2 * square + 2)
                        .collect(),
                    values: [[10.0, 0.0], [11.0, 100.0]].repeat(SQUARES),
                }),
                face_area: std::sync::Arc::new(Tables {
                    ranges: vec![0..0; 4 * SQUARES],
                    values: Vec::new(),
                }),
                face_memo: FaceMemo::default(),
            },
        );
        // Each square's facepoints as in the single closed cell, offset by square.
        let (mut orientation, mut orientation_info) = (Vec::new(), Vec::new());
        let (mut cell_index, mut cell_info) = (Vec::new(), Vec::new());
        for square in 0..SQUARES {
            for point in 0..4 {
                let (before, after) = (4 * square + (point + 3) % 4, 4 * square + point);
                orientation_info.extend([orientation.len() as i32 / 2, 2]);
                orientation.extend([before as i32, -1, after as i32, 1]);
                cell_info.extend([cell_index.len() as i32, 3]);
                cell_index.extend([
                    ghost(square, (point + 3) % 4) as i32,
                    square as i32,
                    ghost(square, point) as i32,
                ]);
            }
        }
        let points = 4 * SQUARES as u64;
        let dataset = |name: &str, shape: &[u64], values: &[i32]| {
            i32_dataset(
                &format!("Geometry/2D Flow Areas/{}/FacePoints {name}", area.name),
                shape,
                values,
                vec![],
            )
        };
        let image = File {
            group_attrs: vec![(
                "Plan Data/Plan Parameters".into(),
                vec![attr_f32("Gravity", 32.174)],
            )],
            datasets: vec![
                dataset(
                    "Face and Orientation Values",
                    &[2 * points, 2],
                    &orientation,
                ),
                dataset("Face and Orientation Info", &[points, 2], &orientation_info),
                dataset("Cell Index Values", &[3 * points], &cell_index),
                dataset("Cell Info", &[points, 2], &cell_info),
                dataset("Is Perimeter", &[points], &vec![1; points as usize]),
            ],
            ..File::default()
        };
        let path = std::env::temp_dir().join(format!("swe-dry-start-{}.hdf", std::process::id()));
        write_new(&image, &path).expect("write closed-cells HDF");
        let h5 = fast_unsteady_bundle::hdf::H5::open(&path).unwrap();
        let mut solver = SweElm::new(
            &h5,
            &area,
            &[],
            crate::dw::faer_solver(),
            crate::dw::faer_solver(),
        )
        .unwrap();
        let controls = StepControls {
            seconds: 20.0,
            stage_tolerance: 1e-8,
            volume_tolerance: 1e-8,
            maximum_sweeps: 5,
        };
        let mut rain = vec![0.0; SQUARES];
        rain[3] = 50.0;
        // A raining step opens on the full grid.
        solver.step_with_rain(20.0, controls, &rain).unwrap();
        let wet_stage = solver.state().stage[3];
        assert!(wet_stage > 10.0);
        assert_eq!(total_storage(&area, &solver.state().stage), 50.0);
        for k in 2..=4 {
            // One wet cell and its four ghosts are 5 of 50 cells: under the 30 % cap, so the
            // step opens on that selection (it used to stop for want of a momentum state).
            let outcome = solver
                .step_with_rain(f64::from(k) * 20.0, controls, &[0.0; SQUARES])
                .unwrap();
            assert_eq!(outcome.diagnostic.percent_active, 10.0, "step {k}");
            let stage = &solver.state().stage;
            assert_eq!(stage[3], wet_stage);
            assert!(
                (0..SQUARES).all(|cell| cell == 3 || stage[cell] == 10.0),
                "{stage:?}"
            );
            assert_eq!(total_storage(&area, stage), 50.0);
        }
        drop(h5);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn precipitation_excess_is_booked_once_in_the_water_balance() {
        let volume = VolumeTally {
            start: ACRE_FOOT,
            inflow: ACRE_FOOT / 2.0,
            outflow: ACRE_FOOT / 4.0,
            rain: ACRE_FOOT / 8.0,
            rain_area: Some(ACRE_FOOT),
            ..VolumeTally::default()
        };
        let accounting = volume.finish(ACRE_FOOT * 1.375);
        assert_eq!(accounting.flux_in, 0.625);
        assert_eq!(accounting.error, 0.0);
        assert_eq!(accounting.error_percent, 0.0);
        assert_eq!(accounting.precipitation_excess, Some([0.125, 1.5]));
    }
}
