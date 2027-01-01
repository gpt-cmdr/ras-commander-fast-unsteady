//! Fixed-step SWE-ELM hydraulics and result export.

use super::boundary::Prescription;
use super::internal_lines::{LineSources, StartFlow};
use super::step::{StepControls, SweElm};
use super::warmup_fork::{self, Manifest, Transition, Warmup};
use crate::additional_outputs::AdditionalOutputs;
use crate::boundary::{BoundaryKind, BoundaryLine, InternalLine};
use crate::cell_beds::CellBeds;
use crate::coupling::{PoolConnection, warmup_outflow_fraction};
use crate::forcing::{starting_perimeter_section, starting_stage_face, table_section};
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use crate::infiltration::{InfiltrationLoss, LossState};
use crate::mesh::Mesh;
use crate::model::warmup_rows::{Recorder, WarmupRows};
use crate::model::{AreaOutput, BaseSeries, Model, Output, PriorState, RegionRun, last_base_row};
use crate::pieces::Pieces;
use crate::precipitation::{GriddedRain, RainState};
use crate::reference_output::Samples;
use crate::route::{
    Switches,
    admission::{Gate, GateSet},
};
use crate::route::{has_gridded_rain, swe_rain_refusal};
use crate::same_mesh_breach::BreachState;
use crate::same_mesh_link::SameMeshLink;
use crate::volume_balance::VolumeBalance;
use fast_unsteady_bundle::{Bundle, hdf::Value};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::time::axis;
use fast_unsteady_results::twod::{
    AreaComputation, AreaIteration, AreaSummary, DssIntervals, Extremum, MeshLinkSample,
    PoolResult, PoolSample, PoolVolume,
};
use fast_unsteady_results::{ResultsTree, VolumeAccounting};
use rayon::ThreadPool;

const ACRE_FOOT: f64 = 43_560.0;

#[cfg(any(feature = "gpu-amg", test))]
fn line_watch_enabled() -> bool {
    fast_unsteady_linalg::settings::switch("FAST_UNSTEADY_GPU_SWE_LINE_WATCH", true)
}

/// Run a fixed-step SWE-ELM area and write its native-layout result tree.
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
        false,
    )
    .map(|run| run.tree)
}

/// Step a standalone engine on the VRAM-resident CUDA engine (`--solver gpu-amg-vram` under
/// the `solver.gpu_swe` opt-in) from its current state.
pub(super) fn enable_device(engine: &mut SweElm<'_>, model: &Model) -> Result<(), String> {
    // Pool breach discharges are prescribed on perimeter faces by the host.
    // A same-mesh breach changes the crest tables of its cut faces inside the
    // device: `advance_device` uploads them (`fu_gpu_swe_set_cut_faces`) before
    // the step that reads them, and a link's interior outlets ride those same
    // ordered cut faces. Two-mesh links still need the host solver.
    if model.mesh_link_count() != 0 {
        return Err("[gpu-amg-vram] SWE: a two-mesh link requires --solver gpu-amg".into());
    }
    #[cfg(feature = "gpu-amg")]
    {
        if !model.additional.summary_face_shear {
            engine.omit_device_friction_output();
        }
        engine.enable_device()?;
        let setup = &model.areas[0];
        if (setup.step.theta != 1.0 || setup.warm_theta != 1.0) && !engine.device_has_set_theta() {
            return Err(
                "[gpu-amg-vram] SWE: non-unit theta requires a CUDA plugin exporting fu_gpu_swe_set_theta"
                    .into(),
            );
        }
        if model.redo_halvings > 0 {
            engine.keep_device_start()?;
        }
        Ok(())
    }
    #[cfg(not(feature = "gpu-amg"))]
    {
        let _ = engine;
        Err("[gpu-amg-vram] SWE: this build has no gpu-amg feature".into())
    }
}

/// A finished standalone SWE-ELM run.
#[cfg_attr(
    not(any(feature = "faer", feature = "mkl-link")),
    expect(dead_code, reason = "only consumed by a compiled-in solve backend")
)]
pub(crate) struct SweRun {
    pub(crate) tree: ResultsTree,
    /// Courant steps of 0.288 s or less (nonzero only under the short-step opt-in).
    pub(crate) short_steps: u64,
    pub(crate) same_mesh_cap_rows: Option<crate::same_mesh_link::CapRowReads>,
    /// The in-memory extrema of an envelope-only run.
    pub(crate) envelopes: Vec<crate::route::AreaEnvelope>,
    /// How the run came by its warmed-up state; `None` without the warm-up fork switch.
    pub(crate) warmup: Option<Warmup>,
    pub(crate) redone: Option<crate::RedoneSteps>,
}

/// The SWE-ELM run of a standalone plan: fixed steps, or Courant stepping when the plan selects
/// it. `device` steps the area on the VRAM-resident CUDA engine ([`enable_device`]).
/// `plan_gravity` solves an SI plan with the plan's gravity, the correction of native defect
/// ND-3 ([`crate::corrections::Corrections::si_swe_gravity`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn results_with_options(
    bundle: &Bundle,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    threads: usize,
    switches: Switches,
    stop_after: Option<f64>,
    truncated_hours: &mut Option<f64>,
    device: bool,
    plan_gravity: bool,
) -> Result<SweRun, String> {
    let workers = crate::model::worker_pool(threads)?;
    results_with_pool(
        bundle,
        make_solver,
        workers,
        switches,
        stop_after,
        truncated_hours,
        device,
        plan_gravity,
    )
}

/// [`results_with_options`] reusing a caller-owned `threads - 1` Rayon worker pool.
#[allow(clippy::too_many_arguments)]
pub(crate) fn results_with_pool(
    bundle: &Bundle,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    workers: Option<std::sync::Arc<rayon::ThreadPool>>,
    switches: Switches,
    stop_after: Option<f64>,
    truncated_hours: &mut Option<f64>,
    device: bool,
    plan_gravity: bool,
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
    let inputs = fast_unsteady_bundle::capability::Admissions {
        precipitation_hydrograph: switches.allow_swe_area_rain,
        same_mesh_above_last_knot: switches.allow_swe_crest_extension,
        internal_lines: switches.swe_gates.contains(Gate::InternalLine2d) && !local_inertia,
        ..Default::default()
    };
    // Read the same inputs as the route so preconditions can reject unsupported combinations.
    let bridges = !local_inertia
        && switches.swe_gates.contains(Gate::Bridges2d)
        && !crate::bridge::refusal_details(bundle)?.is_empty();
    let mut model = if bridges {
        Model::read_bridges_admitting(bundle, super::SWE_ELM, true, inputs)?
    } else {
        Model::read_admitting(
            bundle,
            if local_inertia {
                super::SWE_LIA
            } else {
                super::SWE_ELM
            },
            switches.allow_swe_breach && !local_inertia,
            inputs,
            false,
        )?
    };
    model.corrections.si_swe_gravity = plan_gravity;
    model.redo_halvings = crate::pieces::halvings(switches.follows_ras_exactly());
    if let Some(seconds) = crate::step_stats::forcing_start() {
        model.advance_forcing(seconds);
    }
    if crate::reference_output::requested()? {
        model.enable_reference_output_if_supported(
            bundle,
            crate::reference_output::explicitly_requested()?,
        )?;
        model.read_reference_elevations(bundle)?;
    }
    if switches.swe_gates.contains(Gate::RainStraddlingStep)
        && let Some(rain) = model.precipitation.as_mut()
    {
        rain.split_straddling_steps();
    }
    if let Some(hours) = stop_after {
        let end = if model.native_courant.is_some() {
            crate::bench_window::capped_end_courant(model.start, model.end, hours)?
        } else {
            crate::bench_window::capped_end_step_aligned(
                model.start,
                model.end,
                model.base_step,
                hours,
            )?
        };
        model.end = end;
        *truncated_hours = Some(hours);
    }
    let nepin = switches.swe_gates.contains(Gate::NepinFace);
    let off_centred = |a: &crate::model::AreaControls| a.step.theta != 1.0 || a.warm_theta != 1.0;
    if nepin
        && (local_inertia
            || device
            || model.native_courant.is_some()
            || model.pool_connection.is_some()
            || !model.same_mesh_links.is_empty()
            || !model.bridges.is_empty()
            || model.areas.first().is_none_or(off_centred))
    {
        return Err("solver.nepin_face requires standalone fixed-step unit-theta CPU SWE-ELM without structures".into());
    }
    let intervals = preconditions(bundle, &model, switches.swe_gates)?;
    if model.native_courant.is_some() {
        let output = super::courant::run(
            bundle,
            &model,
            &intervals,
            make_solver,
            workers,
            switches,
            device,
        )?;
        let (tree, envelopes) =
            crate::route::result_with_peaks(&model, &output.areas, switches, || {
                model.courant_result_tree(bundle, &output)
            })?;
        return Ok(SweRun {
            tree,
            short_steps: output.short_steps,
            same_mesh_cap_rows: None,
            envelopes,
            warmup: switches
                .warmup_fork
                .then_some(Warmup::Own("Courant stepping is not forked")),
            redone: crate::route::redone_steps(&model, &output.areas),
        });
    }
    let (output, warmup) = std::thread::scope(|scope| {
        run_fixed_step(
            scope,
            bundle,
            &model,
            &intervals,
            make_solver,
            workers,
            switches,
            device,
            nepin,
        )
    })?;
    let (tree, envelopes) =
        crate::route::result_with_peaks(&model, &output.areas, switches, || {
            model.fixed_step_result_tree(bundle, &output)
        })?;
    Ok(SweRun {
        tree,
        short_steps: 0,
        same_mesh_cap_rows: model.same_mesh_cap_rows(),
        envelopes,
        warmup,
        redone: crate::route::redone_steps(&model, &output.areas),
    })
}

/// Whether an area without connections opens with combined warm-up steps. HEC-RAS 7.0.2 takes them
/// there too, with an area rain record falling at its first period's rate (138,005-cell plan, 100
/// steps of 2 s: 0.0639 in of rain and 577 acre-ft in the mesh at time zero).
pub(super) fn unconnected_warmup(model: &Model) -> bool {
    model.connection_warmup_steps > 0
        && model.pool_connection.is_none()
        && model.same_mesh_links.is_empty()
        && model.bridges.is_empty()
}

/// Before the first sweep the whole area is active, with no cell selected for
/// either maximum (Chippewa_2D p02, unramped area rain on both clocks, 7.0.2).
pub(super) fn initial_iteration(model: &Model) -> AreaIteration {
    if model.unramped_area_flow {
        AreaIteration {
            residual: (0.0, -1),
            correction: (0.0, -1),
            percent_active: 100.0,
            ..AreaIteration::default()
        }
    } else {
        AreaIteration::default()
    }
}

type StartingState = (Vec<f64>, Vec<f64>);

/// An unramped pool starts at the authored water surface with still faces on both clocks.
pub(super) fn starting_state(model: &Model) -> Result<Option<StartingState>, String> {
    let area = &model.geometry.areas[0];
    if let Some(stage) = model.unramped_swe_stage()? {
        return Ok(Some((stage, vec![0.0; area.mesh.faces.len()])));
    }
    Ok(model
        .prior
        .as_ref()
        .map(|prior| (prior.stage(&area.mesh), prior.velocity()))
        .or_else(|| {
            super::step::off_centred_start(first_step_theta(model), area, &model.boundaries[0])
        }))
}

/// The weighting factor of the first step a run takes: its warm-up's, or its own without one.
pub(super) fn first_step_theta(model: &Model) -> f64 {
    let setup = &model.areas[0];
    let warm = setup.warm_seconds > 0 || model.connection_warmup_steps > 0;
    if warm && model.prior.is_none() {
        setup.warm_theta
    } else {
        setup.step.theta
    }
}

/// What a step changes before it is accepted and a second try must find as it was.
struct BeforeStep {
    engine: super::step::StepStart,
    breaches: Vec<BreachState>,
    bridges: Option<Vec<crate::bridge::Controller>>,
    rain: Option<(RainState, f64)>,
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

    /// The rows of the accepted state at `hour`.
    fn record(&mut self, area: &FlowArea, engine: &SweElm<'_>, hour: f32) -> Result<(), String> {
        if self.links.is_empty() {
            return Ok(());
        }
        let stage = &engine.state().stage;
        let step_start = if self.step_start.is_empty() {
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
            .enumerate()
            .map(|(k, (link, breach))| {
                // A weir-equation connection reports the stage its flow was last evaluated at.
                let weir = engine.weir_step(k);
                let (taken, used) = match &weir {
                    Some((taken, used)) => (taken.as_slice(), *used),
                    None => (&[][..], stage.as_slice()),
                };
                let report = if link.reports_last_evaluation() {
                    used
                } else {
                    step_start
                };
                link.result_sample(
                    (area, &self.beds),
                    [used, step_start],
                    stage,
                    report,
                    flow,
                    hour,
                    taken,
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
        || !(0.5..=1.0).contains(&model.areas[0].step.theta)
        || !matches!(parameters.get("2D Advanced Convergence"), Some(Value::Ints(a)) if a == &[0])
        || !matches!(parameters.get("2D Boundary Condition Volume Check"), Some(Value::Texts(a)) if a == &["False"])
    {
        return Err("SWE-ELM output requires one area with theta in [0.5, 1], fixed steps, prescribed boundaries and standard convergence".into());
    }
    if (model.areas[0].step.theta != 1.0 || model.areas[0].warm_theta != 1.0)
        && (super::local_inertia(parameters)
            || model.pool_connection.is_some()
            || !model.same_mesh_links.is_empty()
            || !model.bridges.is_empty())
    {
        return Err("non-unit theta requires SWE-ELM without structures".into());
    }
    let courant = model.native_courant.is_some();
    if courant {
        super::courant::preconditions(model)?;
    }
    // Graded on a fixed-step area without structures or rain (`docs/known-gaps.md`).
    if model.internal_lines.iter().any(|lines| !lines.is_empty())
        && (courant
            || model.precipitation.is_some()
            || model.pool_connection.is_some()
            || !model.same_mesh_links.is_empty()
            || model.bridge_count() != 0
            || model.write_warmup)
    {
        return Err(format!(
            "{}: internal boundary-condition lines under SWE-ELM need fixed steps and a plan \
             without rain, structures and warm-up rows",
            crate::boundary::INTERNAL_LINE_KEY
        ));
    }
    // The standalone area's initial-condition ramp precedes the rain clock.
    // A nonzero first period contributes only after the ramp on both clocks.
    if model.precipitation.is_some() {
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
    let intervals = DssIntervals::read(bundle, if courant { 1.into() } else { model.base_step })?;
    let span = model.end - model.start;
    if !courant && model.precipitation.is_some() && !model.base_step.divides(span) {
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
        || !(0.5..=1.0).contains(&model.areas[0].step.theta)
        || !matches!(parameters.get("2D Advanced Convergence"), Some(Value::Ints(a)) if a == &[0])
        || !matches!(parameters.get("2D Boundary Condition Volume Check"), Some(Value::Texts(a)) if a == &["False"])
    {
        return Err("SWE-ELM output requires one area with theta in [0.5, 1], fixed steps, prescribed boundaries and standard convergence".into());
    }
    let setup = &model.areas[0];
    Ok(StepControls {
        seconds: model.base_step.seconds(),
        stage_tolerance: setup.step.stage_tolerance,
        volume_tolerance: setup.step.volume_tolerance,
        maximum_sweeps: setup.step.max_iterations + 1,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_fixed_step<'scope, 'env: 'scope>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    bundle: &Bundle,
    model: &'env Model,
    intervals: &DssIntervals,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    workers: Option<std::sync::Arc<ThreadPool>>,
    switches: Switches,
    device: bool,
    nepin: bool,
) -> Result<(Output, Option<Warmup>), String> {
    let envelope_only = switches.envelope_only;
    #[cfg(not(feature = "gpu-amg"))]
    let _ = scope;
    let area = &model.geometry.areas[0];
    let boundaries = &model.boundaries[0];
    let setup = &model.areas[0];
    // The loop counts in ticks of the computation interval's clock, seconds for a whole one.
    let clock = model.base_step;
    let dt = clock.ticks();
    let end = clock.ticks_in(model.end - model.start);
    let step_seconds = clock.seconds();
    let last_row = last_base_row(model.start, model.end, model.output_seconds);
    let times = axis(model.start, last_row, model.output_seconds)?;
    let start = starting_state(model)?;
    let mut engine = SweElm::new_from(
        &bundle.h5,
        area,
        boundaries,
        make_solver(false),
        make_solver(true),
        start,
        // The flow-face ghost floor came from the 2D bridges derivative. It also decides which
        // faces a dry flow line adds to the partial sweeps: the 138k-cell plan (area rain, one
        // warm-up step) leaves 48 faces out without it, and with theta below one their old
        // velocity moves water in the next step. Other plans keep their graded form.
        !model.bridges.is_empty() || setup.step.theta != 1.0 || unconnected_warmup(model),
    )?;
    if model.corrections.si_swe_gravity {
        engine.solve_with_plan_gravity();
    }
    engine.set_workers(workers.clone());
    engine.nepin_face = nepin;
    engine.theta = first_step_theta(model);
    if model.additional.needs_swe_face_tracking() {
        engine.track_face_outputs();
    }
    let mut output =
        AreaOutput::for_run(&area.mesh, boundaries, times.len(), switches.envelope_only);
    let mut warm_rows = model.warmup_recorder(0, &mut output);
    let locations = model.reference_locations.first().filter(|l| !l.is_empty());
    output.reference =
        locations.map(|l| Samples::new(l, &area.mesh, model.reference_start(l.initial_elevation)));
    let mut regions = model.calibration.as_ref().map(RegionRun::start);
    let mut overflow = OverflowRows::new(&model.same_mesh_links, &area.mesh);
    engine.set_weirs(&model.same_mesh_links, model.gate_flow_tolerance)?;
    let mut bridges = (!model.bridges.is_empty())
        .then(|| crate::bridge::DwBridges::new(&model.bridges, model.ruleset));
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
    let internal = model.internal_lines.first().map_or(&[][..], Vec::as_slice);
    let mut line_sources = LineSources::start(internal, area.mesh.physical_cell_count, &mut output);
    if device && line_sources.is_some() {
        return Err("[gpu-amg-vram] SWE: internal boundary-condition lines are not carried".into());
    }
    if device {
        enable_device(&mut engine, model)?;
    }
    let controls = StepControls {
        seconds: step_seconds,
        stage_tolerance: setup.step.stage_tolerance,
        volume_tolerance: setup.step.volume_tolerance,
        maximum_sweeps: setup.step.max_iterations + 1,
    };
    // The reader cuts the stored warm-up step to the computation step.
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
    let ramp_hours = crate::model::ramp_hours(setup.warm_seconds, setup.ramp_fraction);
    let mut diagnostic = initial_iteration(model);
    if steps == 0
        && let Some(pool) = &mut pool
    {
        pool.accepted = pool.initial_conditions(&engine.state().stage)?;
    }
    // Nothing between output rows needs the whole state on the host: leave it on the device.
    #[cfg(feature = "gpu-amg")]
    let resident_steps = device
        && crate::volume_balance::request() == crate::volume_balance::Request::Off
        && fast_unsteady_gpu_dw_cuda::async_io_enabled()
        && pool.is_none()
        && bridges.is_none()
        && regions.is_none()
        && (locations.is_none() || line_watch_enabled())
        && overflow.links.is_empty()
        && model.connection_warmup_steps == 0
        && !model.additional.any()
        && !crate::hydro::linked()
        && engine.start_resident_steps(locations)?;
    let mut connection_starting_profiles = None;
    // The area record falls through the combined warm-up steps at its first period's rate. That
    // depth joins the cumulative output and the starting volume, not the volume accounting.
    let warm_rain = model
        .precipitation
        .as_ref()
        .filter(|_| model.connection_warmup_steps > 0)
        .and_then(GriddedRain::warmup_rate)
        .filter(|&rate| rate != 0.0);
    let mut rain = model.precipitation.as_ref().map(|forcing| {
        let mut r = RainRun::new(area, forcing, model.infiltration[0].as_deref());
        r.set_workers(workers.clone());
        r
    });
    let ramp_weight = |step: usize| crate::model::ramp_weight(step, warm.seconds, ramp_hours);
    let mut first_step =
        crate::step_stats::first_warmup_step(area_warmup, engine.state().stage.len());
    let warmup_guard = (first_step <= steps).then(crate::bench_window::enter_warmup);
    let mut warmup = None;
    if switches.warmup_fork
        && warm_rain.is_none()
        && !model.write_warmup
        && line_sources.is_none()
        && locations.is_none()
        && !crate::hydro::linked()
    {
        let transition = Transition {
            steps,
            step_seconds: warm.seconds,
            ramp_hours,
            stage_tolerance: warm.stage_tolerance,
            volume_tolerance: warm.volume_tolerance,
            maximum_sweeps: warm.maximum_sweeps,
        };
        warmup = Some(
            match Manifest::of(bundle, model, &engine, transition, device)? {
                Err(reason) => Warmup::Own(reason),
                Ok(manifest) => {
                    let taken;
                    (diagnostic, taken) =
                        warmup_fork::warm_up(bundle, manifest, &mut engine, |engine, step| {
                            Ok(engine.step(0.0, Some(ramp_weight(step)), warm)?.diagnostic)
                        })?;
                    first_step = steps + 1;
                    taken
                }
            },
        );
    }
    #[cfg(feature = "gpu-amg")]
    if let Some(fork) = super::step::GpuWarmup::current()
        && device
        && first_step == 1
        && steps >= 2
        && steps == area_warmup
        && pool.is_none()
        && bridges.is_none()
        && regions.is_none()
        && locations.is_none()
        && overflow.links.is_empty()
        && model.prior.is_none()
        && line_sources.is_none()
        && !model.write_warmup
        && warm_rain.is_none()
    {
        let transition = Transition {
            steps,
            step_seconds: warm.seconds,
            ramp_hours,
            stage_tolerance: warm.stage_tolerance,
            volume_tolerance: warm.volume_tolerance,
            maximum_sweeps: warm.maximum_sweeps,
        };
        // The device scope is tied to the same immutable shared bundle as the CPU fork.
        // Its final step is replayed to rebuild output samples in every session.
        if let Ok(manifest) = Manifest::of(bundle, model, &engine, transition, false)?
            && fork.share(&mut engine, steps, warm, ramp_hours, manifest)?
        {
            first_step = steps;
        }
    }
    for step in first_step..=steps {
        // Coupled plans record the first connection warmup step in Starting Differences.
        let first_connection_warmup = step == area_warmup + 1 && model.connection_warmup_steps > 0;
        let prior_profile = first_connection_warmup
            .then(|| starting_profile(&engine.state().stage, &engine.state().normal_velocity));
        if step == area_warmup + 1
            && let Some(rows) = &mut warm_rows
        {
            let start = pool
                .as_ref()
                .map(|pool| pool.start_sample(&engine.state().stage))
                .transpose()?;
            rows.output.iterations.push(diagnostic);
            record_warmup_row(rows, model, &engine, &mut overflow, start, warm.seconds)?;
        }
        let weight = ramp_weight(step);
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
            // The combined warm-up brings a weir-equation crest in with the ramp of a storage
            // connection, as on the diffusion-wave route.
            engine.set_weir_fraction(if step > area_warmup {
                warmup_outflow_fraction(steps - step, model.connection_warmup_steps)
            } else {
                1.0
            });
            // A warm-up step ends at time zero, where no breach starts.
            overflow.begin_step(area, &mut engine, 0.0, [0.0; 2])?;
            if bridges.is_some() {
                bridge_drag(&mut bridges, &mut engine, area, warm.seconds);
                // A bridge plan may open on a partial grid (the coupled entry, no transfers).
                engine
                    .step_coupled(0.0, Some(weight), warm, &[], &[])?
                    .diagnostic
            } else if step > area_warmup
                && let Some((rain, rate)) = rain.as_mut().zip(warm_rain)
            {
                rain.warm_step(rate, warm.seconds)?;
                engine
                    .warm_step_with_rain(weight, warm, &rain.volumes)?
                    .diagnostic
            } else if let Some(sources) = &mut line_sources {
                sources.sample(0.0, Some(weight), warm.seconds);
                engine
                    .step_with_sources(0.0, Some(weight), warm, &sources.volumes)?
                    .diagnostic
            } else {
                engine.step(0.0, Some(weight), warm)?.diagnostic
            }
        };
        if let Some(prior) = prior_profile {
            let first = starting_profile(&engine.state().stage, engine.output_velocity());
            connection_starting_profiles = Some([prior, first]);
        }
        if step > area_warmup
            && let Some(locations) = locations
        {
            let warm_rows = warm_rows.as_mut().map(|rows| &mut rows.output);
            for samples in std::iter::once(&mut output)
                .chain(warm_rows)
                .filter_map(|output| output.reference.as_mut())
            {
                samples.advance(locations, engine.output_discharge(), warm.seconds);
            }
        }
        if step > area_warmup
            && step < steps
            && let Some(rows) = &mut warm_rows
        {
            let sample = pool.as_ref().map(|pool| pool.result_sample());
            rows.output.iterations.push(diagnostic);
            record_warmup_row(rows, model, &engine, &mut overflow, sample, warm.seconds)?;
        }
        // A block's first row reports the last warm-up sweep's perimeter rates, as on the
        // diffusion-wave route (`RegionRun::new`); the totals start at model start.
        if step == steps
            && let Some(regions) = &mut regions
        {
            regions.step_swe(engine.output_discharge(), line_flows(&line_sources), 0.0);
        }
    }

    drop(warmup_guard);
    #[cfg(feature = "gpu-amg")]
    engine.sync_state()?;
    engine.set_weir_fraction(1.0);
    // The run's own theta, on the host and on an active CUDA session (`fu_gpu_swe_set_theta`).
    engine.set_theta(setup.step.theta)?;
    let mut volume = VolumeTally {
        start: total_storage(area, &engine.state().stage),
        rain_area: rain.as_ref().map(|rain| rain.cell_areas.iter().sum()),
        ..VolumeTally::default()
    };
    let mut balance = VolumeBalance::start(&area.name, || volume.start)?;
    #[cfg(feature = "gpu-amg")]
    let mut resident: Option<super::resident::ResidentRun<'scope>> = None;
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
    let mut progress = crate::bench_window::Progress::start(model.end - model.start)?;
    for k in 0..=end / dt {
        let ticks = k * dt;
        let time = clock.at(ticks);
        let hour = (time / 3600.0) as f32;
        let mut pieces = Pieces::new(model.redo_halvings);
        // The length of the last piece taken, which its rows report.
        let mut last_seconds = step_seconds;
        let mut open = k > 0;
        while open {
            let span = pieces.span(clock.at(ticks - dt), time, step_seconds);
            last_seconds = span.seconds;
            let (time, step_seconds) = (span.end, span.seconds);
            let hour = (time / 3600.0) as f32;
            let controls = StepControls {
                seconds: step_seconds,
                ..controls
            };
            let start = pieces.may_split().then(|| BeforeStep {
                engine: engine.step_start(),
                breaches: overflow.breaches.clone(),
                bridges: bridges.as_ref().map(|b| b.controllers()),
                rain: rain.as_ref().map(RainRun::before_step),
            });
            overflow
                .begin_step(area, &mut engine, hour, [span.start, time])
                .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?;
            if bridges.is_some() {
                bridge_drag(&mut bridges, &mut engine, area, step_seconds);
            }
            let mut transfer = None;
            let mut line_volume = 0.0;
            let result = if let Some(pool) = &pool {
                let stage = &engine.state().stage;
                let next = pool
                    .trial_with_sweep_stages(time, step_seconds, stage, |face| {
                        engine.reference_stage(face)
                    })
                    .map_err(|e| format!("SWE-ELM connection at t={time} s: {e}"))?;
                let result = engine
                    .step_coupled(time, None, controls, &next.face_flows, perimeter_faces)
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?;
                transfer = Some(next);
                result
            } else if let Some(rain) = &mut rain {
                rain.sample(engine.workers(), controls.seconds)
                    .map_err(|e| format!("SWE-ELM rainfall at t={time} s: {e}"))?;
                engine
                    .step_with_rain(time, controls, &rain.volumes)
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?
            } else if bridges.is_some() {
                engine
                    .step_coupled(time, None, controls, &[], &[])
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?
            } else if let Some(sources) = &mut line_sources {
                line_volume = sources.sample(time, None, controls.seconds);
                engine
                    .step_with_sources(time, None, controls, &sources.volumes)
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?
            } else {
                engine
                    .step(time, None, controls)
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?
            };
            let settled = pieces.settles(result.converged);
            if let Some(start) = start.filter(|_| !settled) {
                pieces.split();
                engine.undo_step(start.engine)?;
                overflow.breaches = start.breaches;
                if let Some((bridges, controllers)) = bridges.as_mut().zip(start.bridges) {
                    bridges.set_controllers(controllers);
                }
                if let Some((rain, state)) = rain.as_mut().zip(start.rain) {
                    rain.redo_step(state);
                }
                continue;
            }
            volume.inflow += line_volume;
            if transfer.is_none()
                && let Some(rain) = &mut rain
            {
                volume.rain += rain.accept(engine.workers());
            }
            if let Some(((pool, output), next)) =
                pool.as_mut().zip(pool_results.as_mut()).zip(transfer)
            {
                // Native books the float32 gate and weir totals; with a breach, the
                // total of its segment transfers.
                volume.internal_inflow += f64::from(next.outflow_cfs()) * step_seconds;
                output.volume.external_inflow += f64::from(next.sample.inflow_cfs) * step_seconds;
                engine.record_connection_velocities(&next);
                pool.accepted = next;
                let sample = pool.result_sample();
                let days = (time / 3600.0) as f32 / 24.0;
                if sample.accepted_stage > output.extremes[0][0] {
                    output.extremes[0] = [sample.accepted_stage, days];
                }
                if sample.accepted_stage < output.extremes[1][0] {
                    output.extremes[1] = [sample.accepted_stage, days];
                }
                output.samples.push(sample);
                if !pieces.first() {
                    let row = output.samples.len() - 2;
                    output.samples.swap_remove(row);
                }
            }
            diagnostic = result.diagnostic;
            if let Some(regions) = &mut regions {
                regions.step_swe(
                    engine.output_discharge(),
                    line_flows(&line_sources),
                    step_seconds,
                );
            }
            volume.accept(area, boundaries, &engine, time, step_seconds);
            if let Some(balance) = &mut balance {
                let storage = total_storage(area, &engine.state().stage);
                balance.step(time, storage, volume.net_in())?;
            }
            progress.step(time / 3600.0, step_seconds)?;
            if let Some((locations, samples)) = locations.zip(output.reference.as_mut()) {
                samples.advance(locations, engine.output_discharge(), step_seconds);
            }
            pieces.record(&mut output, diagnostic);
            if pieces.accept(settled) {
                open = false;
                continue;
            }
            // The extremes take every piece; the rows below are those of the interval's end.
            #[cfg(feature = "gpu-amg")]
            if let Some(run) = &mut resident {
                let summary = output.summary.as_mut().expect("requested area summary");
                count_iteration(summary, diagnostic);
                run.accept(&mut engine, time, step_seconds as f32, false, false)
                    .map_err(|e| format!("SWE-ELM output at t={time} s: {e}"))?;
                continue;
            }
            #[cfg(feature = "gpu-amg")]
            engine.sync_state()?;
            record_summary_at(
                output.summary.as_mut().expect("requested area summary"),
                area,
                &engine,
                time,
                diagnostic,
                &mut velocity_started,
            );
        }
        if k == 0 {
            output.iterations.push(diagnostic);
        } else {
            pieces.finish(&mut output, step_seconds, time / 3600.0);
        }
        // A compact result holds no rows.
        let base = ticks % clock.ticks_in(model.output_seconds) == 0 && !envelope_only;
        let dss = ticks % clock.ticks_in(intervals.hydrograph_seconds) == 0 && !envelope_only;
        #[cfg(feature = "gpu-amg")]
        if let Some(run) = &mut resident {
            let summary = output.summary.as_mut().expect("requested area summary");
            count_iteration(summary, diagnostic);
            run.accept(&mut engine, time, last_seconds as f32, base, dss)
                .map_err(|e| format!("SWE-ELM output at t={time} s: {e}"))?;
            if base && let Some(rain) = &rain {
                rain.record(&mut output);
                if let Some(rows) = output.streamed[BaseSeries::CumulativePrecipitation as usize] {
                    output.stream_row_at(&area.name, rows.rows)?;
                }
            }
            if (base || dss)
                && let Some((locations, samples)) = locations.zip(output.reference.as_mut())
            {
                samples.record_swe(locations, area, &engine, false, base, dss);
            }
            continue;
        }
        #[cfg(feature = "gpu-amg")]
        engine.sync_state()?;
        overflow.record(area, &engine, hour)?;
        record_summary_at(
            output.summary.as_mut().expect("requested area summary"),
            area,
            &engine,
            time,
            diagnostic,
            &mut velocity_started,
        );
        if base {
            if let Some(pool) = &pool {
                storage_connection.push(pool.accepted.sample);
            }
            if let Some(rain) = rain.as_ref().filter(|_| !switches.envelope_only) {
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
                        regions.write_swe(slot, time / 3600.0, area, &engine.state().stage);
                    }
                }
            }
            let seconds = if k == 0 && steps > 0 {
                warm.seconds
            } else {
                last_seconds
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
                    flows_at_start: (bridges.is_some() || model.write_warmup)
                        && model.connection_warmup_steps > 0
                        || unconnected_warmup(model),
                    warm_section: unconnected_warmup(model),
                    unstepped: steps == 0 && model.plan_warmup_count == 0,
                    unramped_pool: k == 0 && model.unramped_area_pool(),
                    precipitation: model.precipitation_group,
                },
            );
            if base {
                output.stream_slim(&area.name)?;
            }
            if let Some(sources) = &line_sources {
                // As for a flow line ([`record_with_start`]).
                let start = (k == 0).then_some(if steps == 0 && model.plan_warmup_count == 0 {
                    StartFlow::Unramped
                } else {
                    StartFlow::Zero
                });
                sources.record(&mut output, &engine.state().stage, start, base, dss);
            }
            crate::hydro::publish(&area.name, &output, locations)?;
        }
        // The rows and the summary have rules of their own for time zero and the first step. The
        // extremes of a compact run have none past time zero (`ResidentRun::start`).
        #[cfg(feature = "gpu-amg")]
        if resident_steps && k == i64::from(!envelope_only) && k < end / dt {
            resident = super::resident::ResidentRun::start(
                scope,
                &mut engine,
                model,
                &mut output,
                &velocity_started,
                !envelope_only,
            )?;
            if resident.is_none() {
                engine.stop_resident_steps()?;
            }
        }
    }
    #[cfg(feature = "gpu-amg")]
    if let Some(run) = resident {
        run.finish(&mut engine, &mut output)?;
    }
    // A compact result holds no volume accounting, which is what the final state is read for.
    #[cfg(feature = "gpu-amg")]
    if !envelope_only {
        engine.sync_state()?;
    }
    progress.finish()?;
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
    if let Some(balance) = &balance {
        balance.report(0.0);
    }
    output.volume_accounting = volume.finish(end_storage);
    let output = Output {
        step_seconds: vec![step_seconds as f32; times.len()],
        computation_times: (0..=end / dt)
            .map(|k| clock.instant(model.start, k * dt))
            .collect(),
        times,
        storage_connection,
        // SWE-ELM does not route two-mesh links.
        mesh_links: Vec::new(),
        mesh_link_steps: Vec::new(),
        same_mesh_steps: overflow.rows,
        pool_results,
        areas: vec![output],
        calibration_regions: regions.map(RegionRun::finish),
        warmup: WarmupRows::collect(std::iter::once(warm_rows), Vec::new()),
    };
    Ok((output, warmup))
}

/// The internal lines and their cells' flows in the last step, for the region tally.
fn line_flows<'a>(sources: &'a Option<LineSources<'_>>) -> (&'a [InternalLine], &'a [f32]) {
    sources
        .as_ref()
        .map_or((&[], &[]), |sources| (sources.lines, &sources.flows))
}

/// Record the present state as the next Base Output row of the combined warm-up
/// (`model::warmup_rows`). The first row reports no imposed flow, as a plan without combined
/// steps does on its first row.
fn record_warmup_row(
    rows: &mut Recorder,
    model: &Model,
    engine: &SweElm<'_>,
    overflow: &mut OverflowRows<'_>,
    pool: Option<PoolSample>,
    seconds: f64,
) -> Result<(), String> {
    let area = &model.geometry.areas[0];
    let first = rows.rows() == 0;
    if let Some((locations, samples)) = model
        .reference_locations
        .first()
        .zip(rows.output.reference.as_mut())
    {
        samples.record_swe(locations, area, engine, first, true, true);
    }
    record_with_start(
        &mut rows.output,
        area,
        engine,
        model.additional,
        seconds as f32,
        true,
        true,
        first,
        None,
        LineRules::default(),
    );
    rows.output.stream_slim(&area.name)?;
    overflow.record(area, engine, 0.0)?;
    rows.same_mesh.extend(overflow.rows.pop());
    rows.pool.extend(pool);
    Ok(())
}

/// The additional series of one base-output row, all from the last accepted sweep (on the
/// starting row, the last warmup sweep): `Face Flow` (the face discharge), `Face Water Surface`
/// (the stage of the face section, floored at the invert on a perimeter face), `Face Shear
/// Stress` and `Cell Velocity`. On the starting row a perimeter face reports its stage and shear
/// through [`starting_perimeter_section`], a stage-boundary face through [`starting_stage_face`].
/// Before any sweep the stage, flow and shear are zero.
fn record_face_outputs(
    output: &mut AreaOutput,
    area: &FlowArea,
    engine: &SweElm<'_>,
    additional: AdditionalOutputs,
    step_seconds: f32,
    initial: bool,
) {
    let mesh = &area.mesh;
    let velocity = engine.output_velocity();
    let faces = velocity.len();
    let mut starting: Vec<_> = if additional.needs_swe_face_tracking() {
        (0..faces)
            .map(|face| {
                initial
                    .then(|| starting_perimeter_section(area, face, &engine.state().stage))
                    .flatten()
            })
            .collect()
    } else {
        Vec::new()
    };
    // On the starting row HEC-RAS 7.0.2 writes a stage-boundary face's `Face Flow` as its written
    // `Face Velocity` times the face area at its starting `Face Water Surface`, not its boundary
    // flow: within 0.023 cfs of the native value on the Chippewa_2D SWE-ELM Courant reference,
    // where the boundary flow differs by 24 cfs.
    let mut flow = std::borrow::Cow::Borrowed(engine.output_discharge());
    if initial && !starting.is_empty() {
        let stages = &engine.state().stage;
        for (_, line) in engine.boundary_samples() {
            for face in line {
                if !matches!(face.prescription, Prescription::Stage) {
                    continue;
                }
                let ghost = mesh.faces[face.index].cells[usize::from(face.outward_sign > 0)];
                let stage = starting_stage_face(area, face.index, stages[face.cell], stages[ghost]);
                let (section, radius) = table_section(area, face.index, stage);
                let written = f64::from(velocity[face.index] as f32);
                flow.to_mut()[face.index] = written * section.area;
                starting[face.index] = Some((stage, section, radius));
            }
        }
    }
    if additional.face_flow {
        output.face_flow.extend(flow.iter().map(|&q| q as f32));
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
        output.append_velocities(mesh, velocity, &weights);
    }
    if additional.cell_water_surface_error {
        let start = output.cell_water_surface_error.len();
        let refs = engine.outer_reference_stage();
        if !initial && refs.len() >= mesh.physical_cell_count {
            output.cell_water_surface_error.extend(
                engine.state().stage[..mesh.physical_cell_count]
                    .iter()
                    .zip(refs)
                    .enumerate()
                    .map(|(c, (&z, &r))| {
                        let bed = f64::from(mesh.cells[c].minimum_elevation);
                        (z - r.max(bed)) as f32
                    }),
            );
        }
        output
            .cell_water_surface_error
            .resize(start + mesh.cells.len(), 0.0);
    }
    if additional.face_courant {
        if initial {
            output.face_courant.extend(std::iter::repeat_n(0.0, faces));
        } else {
            let dt = f64::from(step_seconds);
            output.face_courant.extend(
                velocity
                    .iter()
                    .zip(engine.courant_inverse_distance())
                    .map(|(&v, &inv)| (v.abs() * dt * inv) as f32),
            );
        }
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
    rules: LineRules,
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
        rules,
    );
}

/// How [`record_with_start`] writes the boundary lines of a run.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LineRules {
    /// The first row reports the imposed flows of the last combined warm-up step.
    flows_at_start: bool,
    /// The first row follows combined warm-up steps of an area without connections, so a line that carries zero
    /// flow already reports the boundary section stage of the last sweep, as every later row does
    /// (HEC-RAS 7.0.2, 138k-cell plan).
    warm_section: bool,
    /// The area takes no step before the first row: no warm-up steps (plan count zero), no ramp
    /// and no prior water surface. The first row then reports as the diffusion-wave writer's
    /// ([`crate::start_row`]): each imposed-flow face at its cell stage with the unramped start
    /// value split over the line, the line at its lowest face stage, and each normal-depth face
    /// at its invert while it carries no flow (HEC-RAS 7.0.2, m012k benchmark SWE-ELM run).
    unstepped: bool,
    /// A wet pool with unramped imposed flow sets the still outlet's first-row stage.
    /// Flooding from an initial stage line alone leaves that report at the invert.
    unramped_pool: bool,
    /// Native's per-area precipitation flag (`Model::precipitation_group`): it selects the
    /// normal-depth line stage rule ([`crate::forcing::normal_depth_line_stage`]).
    precipitation: bool,
}

impl LineRules {
    /// Both the base and adaptive blocks use the same boundary rules.
    pub(super) fn courant(model: &Model, initial: bool) -> Self {
        let warmed = initial && unconnected_warmup(model);
        Self {
            flows_at_start: warmed,
            warm_section: warmed,
            unstepped: initial && model.unramped_area_flow,
            unramped_pool: initial && model.unramped_area_pool(),
            precipitation: model.unramped_area_flow,
        }
    }

    /// The rules of every row after the first; the other two are the first row's.
    #[cfg(feature = "gpu-amg")]
    pub(super) fn later_rows(model: &Model) -> Self {
        Self {
            precipitation: model.precipitation_group,
            ..Self::default()
        }
    }
}

/// The accepted state an output row reports.
pub(super) struct RowOf<'r, V, Q> {
    /// Stage of every cell, ghosts included.
    pub(super) stage: &'r [f64],
    /// Velocity of every face, as written.
    pub(super) velocity: V,
    /// The boundary lines as the step sampled them.
    pub(super) lines: &'r [(Option<f32>, &'r [super::boundary::PrescribedFace])],
    /// Discharge of a boundary-line face.
    pub(super) discharge: Q,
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
    let additional = if base && !output.envelope_only {
        output.select_outputs(additional)
    } else {
        additional
    };
    let lines: Vec<_> = engine.boundary_samples().collect();
    let discharge = engine.output_discharge();
    let row = RowOf {
        stage: &engine.state().stage,
        velocity: engine.output_velocity().iter().map(|&v| v as f32),
        lines: &lines,
        discharge: |face| discharge[face],
    };
    record_row(
        output,
        area,
        row,
        step_seconds,
        base,
        dss,
        initial,
        prior,
        rules,
    );
    if base && !output.envelope_only {
        record_face_outputs(output, area, engine, additional, step_seconds, initial);
    }
}

/// The part of [`record_with_start`] that needs no engine.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_row(
    output: &mut AreaOutput,
    area: &FlowArea,
    row: RowOf<'_, impl Iterator<Item = f32>, impl Fn(usize) -> f64>,
    step_seconds: f32,
    base: bool,
    dss: bool,
    initial: bool,
    prior: Option<&PriorState>,
    rules: LineRules,
) {
    let RowOf {
        stage,
        velocity: velocities,
        lines,
        discharge,
    } = row;
    let LineRules {
        flows_at_start,
        warm_section,
        unstepped,
        unramped_pool,
        precipitation,
    } = rules;
    let mesh = &area.mesh;
    // The first row of a prior-water-surface start reports each imposed-flow face with the
    // start value split over the line, at the face invert raised to the area's initial
    // elevation, and the line at its lowest face stage (as the diffusion-wave writer does).
    let prior_start = prior.filter(|_| initial);
    let unstepped = unstepped && initial && prior_start.is_none() && !flows_at_start;
    for (line, &(flow_stage, faces)) in output.boundaries.iter_mut().zip(lines) {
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
                        let outward = f64::from(face.outward_sign) * discharge(face.index);
                        let elevation = if outward == 0.0 && !unramped_pool {
                            invert
                        } else {
                            (stage[face.cell] as f32).max(invert)
                        };
                        return [elevation, outward as f32];
                    }
                    _ => {}
                }
            }
            let outward = f64::from(face.outward_sign) * discharge(face.index);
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
            // A line that carries zero flow reports the boundary section stage of the last sweep
            // (HEC-RAS 7.0.2, Cummins2D SWE-ELM: rows of one-sweep and of later-sweep steps).
            let elevation = face
                .zero_flow_stage
                .filter(|_| !initial || warm_section)
                .unwrap_or(face.output_elevation);
            [elevation, flow as f32]
        };
        let samples: Vec<_> = faces.iter().map(sample).collect();
        let stage = match faces[0].prescription {
            Prescription::NormalDepth(_) => {
                crate::forcing::normal_depth_line_stage(&samples, precipitation)
            }
            // A line without an energy slope has no Manning stage to weigh its faces by.
            Prescription::Flow(_) if prior_start.is_some() || unstepped || faces[0].zero_slope => {
                samples
                    .iter()
                    .map(|row| row[0])
                    .fold(f32::INFINITY, f32::min)
            }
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

    // The rows by cells and faces, which an envelope-only run does not keep.
    let wide = base && !output.envelope_only;
    let mut maximum_velocity = (0.0, -1);
    for (face, velocity) in velocities.enumerate() {
        if wide && !output.dropped[BaseSeries::FaceVelocity as usize] {
            output.face_velocity.push(velocity);
        }
        if maximum_velocity.1 < 0 || velocity.abs() > maximum_velocity.0 {
            maximum_velocity = (velocity.abs(), face as i32);
        }
    }
    if wide {
        let start = output.water_surface.len();
        output.water_surface.extend(stage.iter().map(|&z| z as f32));
        // HEC-RAS 7.0.2 writes an imposed-flow face's ghost cell at max(cell stage, face invert)
        // on every row, whatever stage the sweep gave the ghost (the m012k-m623k benchmark SWE-ELM
        // runs: dry inflow faces at their inverts, up to 10 ft above the cell stage). The output
        // only: the engine's own ghost stays as it solved.
        for (_, faces) in lines {
            for face in *faces {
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

/// Record the summary envelopes at an elapsed time in seconds, which need not be whole.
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
    let workers = engine.workers();
    if let Some(index) = starting {
        let (stage, velocity) = starting_profile(stages, velocities);
        summary.starting_stage[index] = stage;
        summary.starting_velocity[index] = velocity;
    }
    let physical = area.mesh.physical_cell_count;
    let cells_geom = &area.mesh.cells;
    let outer_ref = engine.outer_reference_stage();
    let has_starting = starting.is_some();
    {
        let max_s = crate::par::DisjointSlice::new(&mut summary.maximum_stage);
        let min_s = crate::par::DisjointSlice::new(&mut summary.minimum_stage);
        let max_e = crate::par::DisjointSlice::new(&mut summary.maximum_error);
        crate::par::for_chunks(workers, crate::par::Cost::Memory, physical, |range| {
            // SAFETY: `for_chunks` yields disjoint ranges inside `0..physical`.
            let (max_s, min_s, max_e) = unsafe {
                (
                    max_s.range_mut(range.clone()),
                    min_s.range_mut(range.clone()),
                    max_e.range_mut(range.clone()),
                )
            };
            for (offset, cell) in range.enumerate() {
                let z = stages[cell];
                let value = f64::from(z as f32);
                if initial || value > max_s[offset].value {
                    max_s[offset] = Extremum { value, days };
                }
                if !initial && (has_starting || value < min_s[offset].value) {
                    min_s[offset] = Extremum { value, days };
                }
                if !initial {
                    let previous =
                        outer_ref[cell].max(f64::from(cells_geom[cell].minimum_elevation));
                    let err = (z - previous).abs();
                    if err > max_e[offset].value {
                        max_e[offset] = Extremum { value: err, days };
                    }
                }
            }
        });
    }
    if !initial {
        let max_v = crate::par::DisjointSlice::new(&mut summary.maximum_velocity);
        let min_v = crate::par::DisjointSlice::new(&mut summary.minimum_velocity);
        let started_s = crate::par::DisjointSlice::new(velocity_started);
        crate::par::for_chunks(
            workers,
            crate::par::Cost::Memory,
            velocities.len(),
            |range| {
                // SAFETY: `for_chunks` yields disjoint ranges inside `0..velocities.len()`.
                let (max_v, min_v, started_s) = unsafe {
                    (
                        max_v.range_mut(range.clone()),
                        min_v.range_mut(range.clone()),
                        started_s.range_mut(range.clone()),
                    )
                };
                for (offset, face) in range.enumerate() {
                    let value = f64::from(velocities[face] as f32);
                    if value != 0.0 {
                        if started_s[offset] && value.abs() > max_v[offset].value.abs() {
                            max_v[offset] = Extremum { value, days };
                        }
                        started_s[offset] = true;
                    }
                    if has_starting || value.abs() < min_v[offset].value.abs() {
                        min_v[offset] = Extremum { value, days };
                    }
                }
            },
        );
    }
    if !initial {
        count_iteration(summary, diagnostic);
    }
}

/// Count an accepted step at the cell of its largest correction.
fn count_iteration(summary: &mut AreaSummary, diagnostic: AreaIteration) {
    if let Ok(cell) = usize::try_from(diagnostic.correction.1) {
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
    workers: Option<std::sync::Arc<rayon::ThreadPool>>,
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
            workers: None,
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

    pub(super) fn set_workers(&mut self, workers: Option<std::sync::Arc<rayon::ThreadPool>>) {
        self.workers = workers;
    }

    /// Rain at `rate` (ft/s) for one combined warm-up step of `seconds`: the loss layer takes its
    /// part, and the gross depth joins the cumulative total. The rain clock stands still.
    pub(super) fn warm_step(&mut self, rate: f64, seconds: f64) -> Result<(), String> {
        self.volumes.fill(rate);
        if let Some(loss) = &mut self.loss {
            loss.route_trial_in(self.workers.as_deref(), seconds, &mut self.volumes)?;
            loss.accept_trial();
        }
        for (volume, area) in self.volumes.iter_mut().zip(&self.cell_areas) {
            *volume = *volume * seconds * area;
        }
        for total in &mut self.totals {
            *total += rate * seconds;
        }
        Ok(())
    }

    fn sample(&mut self, workers: Option<&ThreadPool>, seconds: f64) -> Result<(), String> {
        self.sample_to(workers, self.hours + seconds / 3600.0, seconds)
    }

    /// What sampling a step changes, to be given to [`Self::redo_step`].
    pub(super) fn before_step(&self) -> (RainState, f64) {
        (self.state.clone(), self.hours)
    }

    /// Forget a step that was sampled and not accepted.
    pub(super) fn redo_step(&mut self, (state, hours): (RainState, f64)) {
        self.state = state;
        self.hours = hours;
    }

    /// Sample the step from the last sampled hour to `end` hours, `seconds` long. A Courant step
    /// ends on the clock's own hour, which a running sum of step lengths need not reproduce.
    /// Every cell is computed alone, so `workers` do not change the result.
    pub(super) fn sample_to(
        &mut self,
        workers: Option<&ThreadPool>,
        end: f64,
        seconds: f64,
    ) -> Result<(), String> {
        self.forcing.step_rates_in(
            workers,
            0,
            &mut self.state,
            self.hours,
            end,
            seconds,
            &mut self.depths,
        )?;
        let span = (end - self.hours) * 3600.0;
        self.hours = end;
        let workers = self.workers.as_deref();
        // Preserve gross depths for precipitation output. Only excess enters continuity.
        if workers.is_some() {
            let src = &self.depths;
            let dst = crate::par::DisjointSlice::new(&mut self.volumes);
            crate::par::for_chunks(workers, crate::par::Cost::Memory, src.len(), |range| {
                // SAFETY: disjoint chunk ranges.
                unsafe { dst.range_mut(range.clone()) }.copy_from_slice(&src[range]);
            });
        } else {
            self.volumes.copy_from_slice(&self.depths);
        }
        if let Some(loss) = &mut self.loss {
            loss.route_trial_in(workers, seconds, &mut self.volumes)?;
        }
        let areas = &self.cell_areas;
        let depths_out = crate::par::DisjointSlice::new(&mut self.depths);
        let vols_out = crate::par::DisjointSlice::new(&mut self.volumes);
        crate::par::for_chunks(workers, crate::par::Cost::Memory, areas.len(), |range| {
            // SAFETY: disjoint chunk ranges.
            let (depths, volumes) = unsafe {
                (
                    depths_out.range_mut(range.clone()),
                    vols_out.range_mut(range.clone()),
                )
            };
            for ((depth, volume), &area) in
                depths.iter_mut().zip(volumes.iter_mut()).zip(&areas[range])
            {
                *depth *= span;
                *volume = (*volume * span) * area;
            }
        });
        Ok(())
    }

    pub(super) fn accept(&mut self, _workers: Option<&ThreadPool>) -> f64 {
        if let Some(loss) = &mut self.loss {
            loss.accept_trial();
        }
        let workers = self.workers.as_deref();
        let depths = &self.depths;
        let totals_out = crate::par::DisjointSlice::new(&mut self.totals);
        crate::par::for_chunks(workers, crate::par::Cost::Memory, depths.len(), |range| {
            // SAFETY: disjoint chunk ranges.
            let totals = unsafe { totals_out.range_mut(range.clone()) };
            for (total, &depth) in totals.iter_mut().zip(&depths[range]) {
                *total += depth;
            }
        });
        // Preserve exact serial left-to-right sum order for `volume.rain`.
        self.volumes.iter().sum()
    }

    pub(super) fn record(&self, output: &mut AreaOutput) {
        let values = &mut output.cumulative_precipitation_inches;
        let end = values.len() + output.cell_count;
        values.extend(self.totals.iter().map(|&depth| depth as f32 * 12.0));
        values.resize(end, 0.0);
        if let Some(loss) = &self.loss {
            if output.collect_series(BaseSeries::CumulativeInfiltration, false) {
                output
                    .cumulative_infiltration_inches
                    .extend(loss.cumulative_infiltration_inches());
                output.cumulative_infiltration_inches.resize(end, 0.0);
            }
            output
                .cumulative_excess_inches
                .extend(loss.cumulative_excess_ft().map(|d| (12.0 * d) as f32));
            output.cumulative_excess_inches.resize(end, 0.0);
            // A deficit-and-constant layer also writes its cumulative percolation, as the
            // diffusion-wave route does.
            if let Some(percolation) = loss.cumulative_percolation_inches()
                && output.collect_series(BaseSeries::CumulativePercolation, false)
            {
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
    /// Water that has entered the area less water that has left it, ft³.
    pub(super) fn net_in(&self) -> f64 {
        (self.inflow + self.internal_inflow + self.rain) - self.outflow
    }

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

    // Exercise the actual process setting without mutating the parallel test runner's environment.
    #[test]
    fn line_watch_uses_solver_switch_grammar_and_defaults_on() {
        const EXPECT: &str = "FU_TEST_LINE_WATCH_EXPECT";
        const VAR: &str = "FAST_UNSTEADY_GPU_SWE_LINE_WATCH";
        if let Ok(expected) = std::env::var(EXPECT) {
            assert_eq!(line_watch_enabled(), expected == "true");
            return;
        }
        for (value, expected) in [
            (None, true),
            (Some("true"), true),
            (Some("false"), false),
            (Some("on"), true),
            (Some("off"), false),
            (Some("0"), false),
            (Some("1"), true),
        ] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.arg("line_watch_uses_solver_switch_grammar_and_defaults_on")
                .env(EXPECT, expected.to_string())
                .env_remove(VAR);
            if let Some(value) = value {
                cmd.env(VAR, value);
            }
            let child = cmd.output().unwrap();
            assert!(
                child.status.success()
                    && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
                "{value:?}: {child:?}"
            );
        }
    }

    /// Kalamazoo p35: 7 h of 5 min rows end on a row; p41's 37 min window with 15 min rows ends on
    /// the 30 min row, while the steps go on to its end.
    #[test]
    fn a_window_of_broken_output_intervals_has_no_row_at_its_end() {
        assert_eq!(last_base_row(100, 100 + 7 * 3600, 300), 100 + 7 * 3600);
        assert_eq!(last_base_row(100, 100 + 37 * 60, 900), 100 + 30 * 60);
        let rows = axis(100, last_base_row(100, 100 + 37 * 60, 900), 900).unwrap();
        assert_eq!(rows, [100, 1000, 1900]);
        // A window shorter than one interval keeps its first row.
        assert_eq!(last_base_row(100, 160, 900), 100);
    }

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
        run.sample(None, 10800.).unwrap();
        run.record(&mut output);
        assert_eq!(output.cumulative_infiltration_inches, [0.; 4]);
        assert!(run.volumes[0].abs() < 1e-10);
        assert!((run.accept(None) - 100. / 6.).abs() < 1e-5);
        run.record(&mut output);
        for &gross in &output.cumulative_precipitation_inches[4..6] {
            assert!((gross - 2.).abs() <= f32::EPSILON);
        }
        assert_eq!(&output.cumulative_precipitation_inches[6..], &[0., 0.]);
        assert!((output.cumulative_infiltration_inches[4] - 2.).abs() <= f32::EPSILON);
        assert_eq!(&output.cumulative_infiltration_inches[5..], &[0., 0., 0.]);
        assert!((output.cumulative_excess_inches[5] - 2.).abs() < 1e-5);
        // A wet final period must leave neither rain nor excess on the next step.
        run.sample(None, 120.).unwrap();
        assert_eq!(run.volumes, [0., 0.]);
        assert_eq!(run.accept(None), 0.);
        run.record(&mut output);
        for series in [
            &output.cumulative_precipitation_inches,
            &output.cumulative_infiltration_inches,
            &output.cumulative_excess_inches,
        ] {
            assert_eq!(&series[4..8], &series[8..12]);
        }
    }

    /// A combined warm-up step rains through the loss layer and leaves the rain clock alone.
    #[test]
    fn a_warm_step_rains_through_the_loss_layer() {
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
        run.warm_step(0.001, 30.0).unwrap();
        assert_eq!(run.volumes[0], 0.0);
        let through = 0.03 * run.cell_areas[1];
        assert!((run.volumes[1] / through - 1.0).abs() < 1e-6);
        assert!(run.totals.iter().all(|&depth| (depth - 0.03).abs() < 1e-12));
        assert_eq!(run.hours, 0.0);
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
        run.sample(None, 10800.).unwrap();
        assert!(run.volumes[0].abs() < 1e-10, "{}", run.volumes[0]);
        assert!(run.volumes[1] > 0.0);
        run.accept(None);
        run.record(&mut output);
        assert!((output.cumulative_infiltration_inches[4] - 2.).abs() < 1e-5);
        assert!(output.cumulative_infiltration_inches[5].abs() < 1e-5);
        assert!(output.cumulative_excess_inches[4].abs() < 1e-5);
        assert!((output.cumulative_excess_inches[5] - 2.).abs() < 1e-5);
        assert_eq!(output.cumulative_percolation_inches.len(), 8);
        assert_eq!(&output.cumulative_percolation_inches[6..], &[0., 0.]);
    }

    /// The rain, loss and totals of a step on worker threads are the serial ones bit for bit.
    #[test]
    fn workers_do_not_change_the_rain_of_a_step() {
        const CELLS: usize = 20_000;
        let small = crate::forcing::tests::two_cell_area();
        let cells = (0..CELLS)
            .map(|i| crate::mesh::Cell {
                surface_area: 100.0 + (i % 97) as f32 * 0.37,
                faces: 0..0,
                ..small.mesh.cells[0].clone()
            })
            .collect();
        let mesh = Mesh::with_edge_vectors(cells, Vec::new(), Vec::new(), CELLS, Vec::new());
        let geometry = crate::geometry::Geometry {
            areas: vec![FlowArea::new("test".into(), mesh, small.tables.share())],
        };
        let area = &geometry.areas[0];
        let date = "01Jan2000 00:00:00";
        let rain = GriddedRain::read_area_hydrograph(
            fast_unsteady_bundle::precipitation_hydrograph::AreaPrecipitation {
                area: area.name.clone(),
                start_date: date.into(),
                ordinates: vec![[0., 0.], [0.02, 1.3], [0.05, 0.7], [0.125, 2.]],
            },
            &geometry,
            fast_unsteady_results::time::parse_datetime(date).unwrap(),
        )
        .unwrap();
        let numbers: Vec<_> = (0..CELLS).map(|i| 40.0 + (i % 59) as f32).collect();
        let loss = InfiltrationLoss::fully_pervious_curve_numbers(&numbers);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let [mut serial, mut parallel] = [(); 2].map(|()| RainRun::new(area, &rain, Some(&loss)));
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for _ in 0..40 {
            serial.sample(None, 240.0).unwrap();
            parallel.sample(Some(&pool), 240.0).unwrap();
            assert_eq!(bits(&serial.volumes), bits(&parallel.volumes));
            let (a, b) = (serial.accept(None), parallel.accept(Some(&pool)));
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(bits(&serial.totals), bits(&parallel.totals));
        assert!(serial.totals[0] > 0.0 && serial.volumes.iter().sum::<f64>() > 0.0);
    }

    #[cfg(feature = "faer")]
    #[test]
    fn a_flooded_outlet_reports_its_invert_unless_an_unramped_pool_sets_the_stage() {
        use crate::boundary::{BoundaryFace, BoundaryKind, BoundaryLine};
        use crate::swe_elm::test_strip::{EAST, Plan, strip};

        let area = strip();
        let lines = [BoundaryLine {
            name: "Outlet".into(),
            kind: BoundaryKind::NormalDepth {
                energy_slope: 0.001,
            },
            faces: vec![BoundaryFace {
                index: EAST,
                fraction: 1.0,
            }],
        }];
        let plan = Plan::new("rain-outlet");
        let engine = plan.engine_with(&area, &lines);
        // Both starts have 2 ft of water over the outlet cell. With zero imposed
        // flow a stage line can flood the cell, but the still outlet reports its invert.
        for (unramped_pool, expected) in [(false, 0.0), (true, 2.0)] {
            let mut output = AreaOutput::for_run(&area.mesh, &lines, 1, false);
            record(
                &mut output,
                &area,
                &engine,
                AdditionalOutputs::default(),
                20.0,
                true,
                true,
                true,
                None,
                LineRules {
                    unstepped: true,
                    precipitation: true,
                    unramped_pool,
                    ..LineRules::default()
                },
            );
            let line = &output.boundaries[0];
            for block in [&line.base, &line.hydrograph] {
                assert_eq!(block.total, [[expected, 0.0]]);
                assert_eq!(block.stages, [expected]);
                assert_eq!(block.flows, [0.0]);
            }
        }
    }

    /// An envelope-only output records the extrema a full one does and keeps no row by cells or
    /// faces.
    #[cfg(feature = "faer")]
    #[test]
    fn an_envelope_only_output_keeps_the_extrema_and_no_wide_row() {
        use crate::swe_elm::test_strip::{Plan, strip};
        let (plan, area) = (Plan::new("envelope"), strip());
        let record = |envelope_only| {
            let mut engine = plan.engine(&area);
            engine.track_face_outputs();
            let additional = AdditionalOutputs {
                face_flow: true,
                face_water_surface: true,
                ..Default::default()
            };
            let mut output = AreaOutput::for_run(&area.mesh, &[], 9, envelope_only);
            let mut started = vec![false; area.mesh.faces.len()];
            for k in 0..9 {
                let mut diagnostic = AreaIteration::default();
                if k > 0 {
                    let controls = StepControls {
                        seconds: 2.0,
                        stage_tolerance: 1e-7,
                        volume_tolerance: 1e-7,
                        maximum_sweeps: 20,
                    };
                    let result = engine.step(2.0 * k as f64, None, controls).unwrap();
                    diagnostic = result.diagnostic;
                }
                let summary = output.summary.as_mut().unwrap();
                record_summary_at(
                    summary,
                    &area,
                    &engine,
                    2.0 * k as f64,
                    diagnostic,
                    &mut started,
                );
                record(
                    &mut output,
                    &area,
                    &engine,
                    additional,
                    2.0,
                    true,
                    true,
                    k == 0,
                    None,
                    LineRules::default(),
                );
            }
            output
        };
        let (full, envelope) = (record(false), record(true));
        assert_eq!(full.water_surface.len(), 9 * area.mesh.cells.len());
        for wide in [
            &envelope.water_surface,
            &envelope.face_velocity,
            &envelope.face_flow,
            &envelope.face_water_surface,
        ] {
            assert_eq!(wide.capacity(), 0);
        }
        let text = |output: &AreaOutput| {
            format!(
                "{:?} {:?} {:?}",
                output.summary, output.computations, output.hydrograph_computations
            )
        };
        assert_eq!(text(&full), text(&envelope));
        // The strip starts at rest and flows, so the peaks are not all at time zero.
        let peaks = &full.summary.as_ref().unwrap().maximum_stage;
        assert!(peaks.iter().any(|peak| peak.days > 0.0));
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
                cell_volume: std::sync::Arc::new(Tables::from_owned(
                    std::iter::once(0..2).collect(),
                    vec![[10.0, 0.0], [11.0, 100.0]],
                )),
                face_area: std::sync::Arc::new(Tables::from_owned(vec![0..0; 4], Vec::new())),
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
        // A warm-up step keeps its rain in the mesh too, with or without a boundary ramp.
        assert!(solver.warm_step_with_rain(1.0, controls, &[-1.0]).is_err());
        for (weight, volume) in [(0.5, 125.0), (1.0, 150.0)] {
            solver
                .warm_step_with_rain(weight, controls, &[25.0])
                .unwrap();
            assert_eq!(total_storage(&area, &solver.state().stage), volume);
        }
        solver.warm_step_with_rain(1.0, controls, &[0.0]).unwrap();
        assert_eq!(total_storage(&area, &solver.state().stage), 150.0);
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
                cell_volume: std::sync::Arc::new(Tables::from_owned(
                    (0..SQUARES)
                        .map(|square| 2 * square..2 * square + 2)
                        .collect(),
                    [[10.0, 0.0], [11.0, 100.0]].repeat(SQUARES),
                )),
                face_area: std::sync::Arc::new(Tables::from_owned(
                    vec![0..0; 4 * SQUARES],
                    Vec::new(),
                )),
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

    #[cfg(feature = "faer")]
    #[test]
    fn cell_water_surface_error_and_face_courant_match_swe_step() {
        use crate::swe_elm::test_strip::{Plan, strip};
        let (plan, area) = (Plan::new("addvars"), strip());
        let mut engine = plan.engine(&area);
        // Deliberately do NOT call engine.track_face_outputs(): Cell Water Surface Error and
        // Face Courant do not require section/friction tracking.
        let additional = AdditionalOutputs {
            cell_water_surface_error: true,
            face_courant: true,
            ..Default::default()
        };
        assert!(!additional.needs_swe_face_tracking());
        let mut output = AreaOutput::for_run(&area.mesh, &[], 5, false);
        let controls = StepControls {
            seconds: 2.0,
            stage_tolerance: 1e-7,
            volume_tolerance: 1e-7,
            maximum_sweeps: 20,
        };
        for k in 0..5 {
            if k > 0 {
                engine.step(2.0 * k as f64, None, controls).unwrap();
            }
            record(
                &mut output,
                &area,
                &engine,
                additional,
                controls.seconds as f32,
                true,
                false,
                k == 0,
                None,
                LineRules::default(),
            );
            let cells = area.mesh.cells.len();
            let phys = area.mesh.physical_cell_count;
            let faces = area.mesh.faces.len();
            let err_row = &output.cell_water_surface_error[k * cells..(k + 1) * cells];
            let cfl_row = &output.face_courant[k * faces..(k + 1) * faces];
            if k == 0 {
                assert!(err_row.iter().all(|&v| v == 0.0));
                assert!(cfl_row.iter().all(|&v| v == 0.0));
            } else {
                for (c, &err) in err_row[..phys].iter().enumerate() {
                    let bed = f64::from(area.mesh.cells[c].minimum_elevation);
                    let expected = (engine.state().stage[c]
                        - engine.outer_reference_stage()[c].max(bed))
                        as f32;
                    assert_eq!(err.to_bits(), expected.to_bits(), "step {k} cell {c}");
                }
                assert!(err_row[phys..].iter().all(|&v| v == 0.0));
                for (f, &cfl) in cfl_row.iter().enumerate() {
                    let expected = (engine.output_velocity()[f].abs()
                        * controls.seconds
                        * engine.courant_inverse_distance()[f])
                        as f32;
                    assert_eq!(cfl.to_bits(), expected.to_bits(), "step {k} face {f}");
                }
            }
        }
        assert!(output.face_courant.iter().any(|&v| v > 0.0));
    }
}
