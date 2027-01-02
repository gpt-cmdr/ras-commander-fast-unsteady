//! Standalone DW prototype. The production capability gate still refuses 2D solves.

pub(crate) mod adaptive_run;
mod connections;
pub(crate) mod direct;
#[path = "dw_substep.rs"]
pub mod dw_substep;
pub(crate) mod exchange;
#[cfg_attr(not(any(feature = "faer", feature = "mkl-link")), allow(dead_code))]
pub(crate) mod fv_lateral;
mod lateral;
#[cfg(test)]
mod redo_tests;
mod regions;
mod resident_plan;
pub(crate) mod slab;
pub(crate) mod warmup_rows;
pub(crate) use regions::RegionRun;
#[cfg(test)]
mod stream_tests;
#[cfg(feature = "gpu-amg")]
pub(crate) mod vram_dw;
#[cfg(feature = "gpu-amg")]
mod vram_rows;
pub use adaptive_run::{CourantOutput, StepCourant};
use connections::ConnectionStepper;
pub use direct::{
    DIRECT_NATIVE_HANDOVER_ENV, DIRECT_XS_SPLIT_ENV, DirectUpstreamModel, DirectUpstreamOutput,
    direct_native_handover_from_env,
};
pub use lateral::{LateralCoupledModel, LateralCoupledOutput};
pub use regions::{RegionBlock, RegionOutput};

use crate::adaptive::NativeCourantControls;
use crate::bench_window::Progress;
use crate::boundary::{self, BoundaryKind, BoundaryLine, InternalLine};
use crate::breach::Progress as BreachProgress;
pub use crate::coupling::ConnectionSample;
use crate::coupling::{PoolConnection, PoolRun, Series, warmup_outflow_fraction};
use crate::dw::InteriorFlux;
use crate::dw::{DiffusionWave, DwOptIns, Step, StepControls, Transfer};
use crate::evapotranspiration::Evapotranspiration;
use crate::forcing::{FaceForcing, MappedStage};
use crate::gate_coupling::FlowTolerance;
use crate::geometry::{FlowArea, Geometry};
use crate::infiltration::{InfiltrationLoss, LossState};
use crate::mesh::Mesh;
use crate::mesh_connection::{
    CREST_BELOW_CELLS_KEY, CrestPiece, MeshBreach, MeshConnection, MeshExchange,
};
use crate::pieces::Pieces;
use crate::precipitation::{GriddedRain, RainState};
use crate::reference_output;
use crate::restart_output;
use crate::rule_switches::RuleSwitches;
use crate::same_mesh::STOP_KEYS;
use crate::same_mesh_breach::BreachState;
use crate::same_mesh_link::{RampFlux, SameMeshLink, StructureFlux};
use crate::start_row::{FlowRow, StartFlows, StartRow};
use crate::volume_balance::VolumeBalance;
use fast_unsteady_bundle::capability::{Admissions, INITIAL_CONDITIONS_KEY};
use fast_unsteady_bundle::hdf::{H5, Value};
use fast_unsteady_bundle::precipitation_hydrograph;
use fast_unsteady_bundle::restart::{DwPlanFields, DwRestart};
use fast_unsteady_bundle::restart_write::{WriteRefusal, WriteRequest};
use fast_unsteady_bundle::units::UnitSystem;
use fast_unsteady_bundle::{Bundle, ruleset::RuleSet};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::time::{Instant, StepInterval, axis, parse_datetime, parse_interval};
use fast_unsteady_results::twod::{
    AreaComputation, AreaIteration, AreaIterations, AreaSeries, AreaSummary, BlockRows,
    BoundarySeries, DssIntervals, Extremum, MeshLinkSample, PoolResult, SeriesValues, StreamedRows,
    add_area_summary, add_area_volume_attributes, add_base_computations, add_boundary_lines,
    add_coupled_run_summary, add_dss_hydrograph_computations, add_iterations, add_mesh_link,
    add_pool_connection, add_restarted_area_summary, add_same_mesh_connection,
    fixed_step_series_through,
};
use fast_unsteady_results::{ResultsTree, VolumeAccounting};
use std::collections::BTreeMap;
use std::sync::Arc;

const PLAN: &str = "Plan Data/Plan Parameters";
const INITIAL: &str = "Event Conditions/Unsteady/Initial Conditions";
/// Smallest mesh whose host loops use several threads between the steps of a device session.
#[cfg(feature = "gpu-amg")]
const DEVICE_AREA_THREADED_CELLS: usize = 8192;

enum StartupAdmission {
    Admitted(Admissions),
    Restart,
}

#[derive(Debug)]
pub struct AreaControls {
    pub step: StepControls,
    /// The implicit weighting factor of the warm-up steps (`2D Theta Warmup`), the area warm-up
    /// and the combined steps alike.
    pub warm_theta: f64,
    pub warm_seconds: i64,
    pub warm_step_seconds: f64,
    pub ramp_fraction: f64,
}

/// The plan's `Gravity` attribute narrowed to float32, NaN when absent, unreadable or not positive.
pub(crate) fn plan_gravity(parameters: &BTreeMap<String, Value>) -> f32 {
    parameters
        .get("Gravity")
        .and_then(Value::as_f64)
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(f32::NAN)
}

#[derive(Debug)]
pub struct Model {
    pub geometry: Geometry,
    pub(crate) reference_locations: Vec<reference_output::Locations>,
    /// Additional 2D outputs the engine writes (none while the switch is off).
    pub(crate) additional: crate::additional_outputs::AdditionalOutputs,
    /// Why a requested Cell Velocity stays omitted, when the rule has not been read for the plan.
    pub cell_velocity_omitted: Option<crate::cell_velocity::Refusal>,
    /// The plan's float32 `Gravity` (ft/s²), for `Face Shear Stress`; NaN when unreadable.
    pub(crate) gravity: f32,
    pub precipitation: Option<GriddedRain>,
    /// Independent area records in geometry order. A missing record leaves that mesh dry.
    /// Each record has one uniform stencil, local to the named mesh.
    area_records: Vec<Option<GriddedRain>>,
    /// Native's per-area precipitation flag: the plan HDF holds the `Precipitation` group,
    /// whatever its mode or amount. The router refuses a normal-depth line when the group exists
    /// without a gridded record, because no HEC-RAS run confirms that case.
    pub(crate) precipitation_group: bool,
    /// An area rain record and imposed flow at time zero, before any ramp or warm-up.
    pub(crate) unramped_area_flow: bool,
    /// The loss layer's parameters, read-only: the storms of an ensemble hold one copy.
    pub(crate) infiltration: Vec<Option<Arc<InfiltrationLoss>>>,
    /// Constant evapotranspiration of a fixed-step diffusion-wave plan with gridded rain; the
    /// precheck refuses it elsewhere.
    pub(crate) evapotranspiration: Option<Evapotranspiration>,
    pub(crate) pool_connection: Option<PoolConnection>,
    mesh_links: Vec<MeshLink>,
    /// Same-mesh connections in the qualified form (design C).
    pub(crate) same_mesh_links: Vec<SameMeshLink>,
    pub(crate) bridges: Vec<crate::bridge::Bridge>,
    /// Read by the opt-in mode-32 bridge trial. Its SA/2D bridge connections take the plan's
    /// combined 1D-2D warmup after the area warmup, with or without bridge feedback.
    bridge_trial: bool,
    /// Set for the duration of a [`Model::prepare_device_areas`] run: each area the
    /// host multi-area loop starts steps its volume solve on a device session.
    #[cfg(feature = "gpu-amg")]
    pub(crate) device_areas: std::sync::atomic::AtomicBool,
    /// Area and cell of each mode-32 bridge deck cell (`2DBR Cells`), read by the bridge trial
    /// with or without feedback. Native seeds them in the step-start active grid at level 0,
    /// like the cells of the same-mesh connections with outlets (BaldEagle p05: 3976 active cells).
    bridge_structure_cells: Vec<(usize, usize)>,
    /// Authored initial water surface of each area (`Initial Storage Elev`), if any.
    initial_elevations: Vec<Option<f32>>,
    /// Per-cell IC point levels of each area; empty unless the caller opted in.
    point_levels: Vec<Vec<f32>>,
    restart: Option<DwRestart>,
    /// A `Prior WS` startup of the only area: its starting state, read from the preprocessed
    /// `Initial Conditions/2D Flow Areas/<area>` group.
    pub(crate) prior: Option<PriorState>,
    pub(crate) restart_targets: Vec<restart_output::Target>,
    pub(crate) connection_warmup_steps: usize,
    /// The plan's `1D-2D Number of Warmup Steps` for every plan, 0 when absent; the first
    /// output row follows it (`start_row`). Only a run with a connection takes the steps.
    pub(crate) plan_warmup_count: usize,
    /// `HDF Write Warmup = True` in a plan with combined warm-up steps: the run writes a Base
    /// Output row for each of them (`warmup_rows`), and an area without a connection takes them.
    pub(crate) write_warmup: bool,
    /// Apply the first-output-row rule also where no retained result covers it (`start_row`).
    pub(crate) unverified_first_row: bool,
    /// Opt-in: dry cells count in the volume test of a step (`crate::dw::STRICT_VOLUME_ENV`).
    pub(crate) strict_volume: bool,
    pub(crate) substep: Option<dw_substep::Config>,
    /// Threads of the diffusion-wave hydraulic loops in a Courant-stepping run, the calling
    /// thread included (1: serial). Results do not depend on it.
    pub(crate) hydraulic_threads: usize,
    pub native_courant: Option<NativeCourantControls>,
    /// Land-cover calibration regions of a 2D-only plan (`None` without regions).
    pub(crate) calibration: Option<regions::CalibrationRegions>,
    /// The HEC-RAS release whose rules the run follows (docs/rulesets.md).
    pub ruleset: RuleSet,
    /// Opt-in corrections of native defects (docs/native-defects.md); none by default.
    pub corrections: crate::corrections::Corrections,
    /// Assumption switches (`crate::assumed_rules`); all off by default.
    pub rules: crate::assumed_rules::AssumedRules,
    /// The plan's 1D-2D flow tolerances, read when a same-mesh connection has a gate.
    pub(crate) gate_flow_tolerance: Option<FlowTolerance>,
    /// How many times a step that does not converge is halved ([`crate::pieces`]). 0, which the
    /// readers leave, accepts it as HEC-RAS 7.0.2 does; `route::solve` sets it.
    pub(crate) redo_halvings: u32,
    pub boundaries: Vec<Vec<BoundaryLine>>,
    /// Flow hydrographs on internal boundary-condition lines of each area, read only under
    /// their opt-in (`boundary::INTERNAL_LINE_KEY`); empty otherwise.
    pub(crate) internal_lines: Vec<Vec<InternalLine>>,
    pub areas: Vec<AreaControls>,
    pub start: Instant,
    pub end: Instant,
    pub output_seconds: i64,
    /// The computation interval (the first step's under Courant stepping).
    pub base_step: StepInterval,
}

/// A gated ogee connection between two 2D areas, evaluated explicitly each step.
#[derive(Debug)]
struct MeshLink {
    connection: MeshConnection,
    pieces: Vec<CrestPiece>,
    /// The gate openings; `None` without gates.
    schedule: Option<Series>,
    breach: Option<MeshBreach>,
}

impl MeshLink {
    fn read_all(bundle: &Bundle, geometry: &Geometry) -> Result<Vec<Self>, String> {
        let h = &bundle.h5;
        let attributes = "Geometry/Structures/Attributes";
        let links = MeshConnection::read_all(bundle, geometry)?;
        if links.is_empty() {
            return Ok(Vec::new());
        }
        let names = h.compound_strings(attributes, &["Connection"])?;
        let approach = h.compound_f32(attributes, "Weir Design Spillway HT")?;
        let sidecar =
            std::fs::read(&bundle.summary.boundary_sidecar.path).map_err(|e| e.to_string())?;
        let sidecar = String::from_utf8_lossy(&sidecar);
        let breaches = crate::breach::read(&sidecar, crate::plan_gravity::plan_two_g(h)?)?;
        links
            .into_iter()
            .map(|mut connection| {
                let id = names
                    .iter()
                    .position(|row| row[0] == connection.name)
                    .ok_or("two-mesh connection is missing from the structure table")?;
                // The crest forms use no approach height; other approach ratios and the
                // broad-crested crest wait behind the switch.
                let off_ratio = (approach[id] / connection.design_head - 0.6).abs() > 1e-6;
                let qualified_crest = connection.is_ungated_broad_crest()
                    || connection.weir_shape == "Ogee" && !off_ratio;
                let read_crest = connection.crest_laws
                    && matches!(connection.weir_shape.as_str(), "Ogee" | "Broad Crested");
                let outlets = connection.gates.len() + usize::from(connection.culverts.is_some());
                if !(qualified_crest || read_crest) || outlets > 1 {
                    return Err(format!(
                        "{}: two-mesh routing requires an ogee crest with approach ratio 0.6 \
                         and one sluice gate group, culverts or no outlet, or a broad crest \
                         without gates",
                        connection.name
                    ));
                }
                if let Some((station, elevation, required)) = connection.crest_below_cells() {
                    if !connection.crest_laws {
                        return Err(format!(
                            "{CREST_BELOW_CELLS_KEY}: {}: crest {elevation} ft at station \
                             {station} is below the {required} ft cell minimum; HEC-RAS run logs \
                             report such a crest raised",
                            connection.name
                        ));
                    }
                    // Behind the switch the run takes the raised crest.
                    connection.crest = connection.raised_crest();
                }
                let node = usize::try_from(connection.node_pointer)
                    .map_err(|_| "invalid connection node pointer")?;
                let schedule = connection
                    .gates
                    .first()
                    .map(|group| {
                        Series::gate(&sidecar, node, &group.name, bundle.summary.written_by)
                    })
                    .transpose()?;
                let breach = crate::breach::for_node(bundle, &breaches, node)?
                    .map(|input| MeshBreach::new(input, &connection))
                    .transpose()?;
                if breach.is_some() && connection.gates.is_empty() {
                    return Err(format!(
                        "{}: a breach of a two-mesh connection without a gate group is not \
                         qualified",
                        connection.name
                    ));
                }
                Ok(Self {
                    pieces: connection.crest_pieces()?,
                    connection,
                    schedule,
                    breach,
                })
            })
            .collect()
    }

    /// The gate opening at `hour`, zero without gates.
    fn opening(&self, hour: f32) -> f32 {
        self.schedule
            .as_ref()
            .map_or(0.0, |schedule| schedule.at(hour))
    }

    /// Structure node and name of the breached connection.
    fn breach_identity(&self) -> Option<(usize, &str)> {
        self.breach
            .as_ref()
            .map(|breach| (breach.input.node, self.connection.name.as_str()))
    }

    /// Record the connection-face velocities of both sides from the accepted discharges.
    fn record_velocities(
        &self,
        runs: &mut [AreaRun<'_>],
        discharge: &[&[f64]],
        exchange: &MeshExchange,
    ) {
        let sides = [
            (&self.connection.headwater, &exchange.headwater_areas),
            (&self.connection.tailwater, &exchange.tailwater_areas),
        ];
        for (side, areas) in sides {
            runs[side.area].forcing.record_connection_velocities(
                side.faces.iter().copied(),
                discharge[side.area],
                areas,
            );
        }
        // Native reports no velocity on a headwater face that holds a gate opening (p18 face
        // 171) until an open breach crosses it; crest faces keep theirs.
        let headwater = &self.connection.headwater;
        let gate_faces = self
            .connection
            .gates
            .iter()
            .flat_map(|group| {
                group
                    .openings
                    .iter()
                    .map(|opening| headwater.faces[headwater.interval(opening.station)])
            })
            .filter(|face| !exchange.breach_headwater_faces.contains(face));
        runs[headwater.area]
            .forcing
            .zero_connection_velocities(gate_faces);
    }

    /// `previous` holds each area's stages at the start of the previous step: native reads
    /// the face water surfaces before this step updates them. The step covers `span` seconds,
    /// and `progress` is the breach before it.
    fn exchange(
        &self,
        runs: &[AreaRun<'_>],
        previous: &[Vec<f64>],
        span: [f64; 2],
        progress: BreachProgress,
    ) -> Result<MeshExchange, String> {
        let [hw, tw] = [&self.connection.headwater, &self.connection.tailwater].map(|s| s.area);
        self.connection.exchange(
            &self.pieces,
            self.opening((span[1] / 3600.0) as f32),
            &runs[hw].state.stage,
            &runs[tw].state.stage,
            [&previous[hw], &previous[tw]],
            self.breach.as_ref().map(|breach| (breach, progress, span)),
        )
    }
}

/// Signed face transfers for each area.
type AreaFlows = Vec<Vec<(usize, f64)>>;

/// Per-area face transfers of every mesh link in the step over `span` seconds, scaled by the
/// combined warmup fraction. `breaches` holds each link's breach before the step.
fn link_flows(
    links: &[MeshLink],
    runs: &[AreaRun<'_>],
    previous: &[Vec<f64>],
    span: [f64; 2],
    breaches: &[BreachProgress],
    fraction: f32,
) -> Result<(AreaFlows, Vec<MeshExchange>), String> {
    let mut flows = vec![Vec::new(); runs.len()];
    let mut exchanges = Vec::with_capacity(links.len());
    for (link, &progress) in links.iter().zip(breaches) {
        let exchange = link.exchange(runs, previous, span, progress)?;
        let scale = |&(face, q): &(usize, f64)| {
            if fraction == 1.0 {
                (face, q)
            } else {
                (face, f64::from(q as f32 * fraction))
            }
        };
        flows[link.connection.headwater.area].extend(exchange.headwater.iter().map(scale));
        flows[link.connection.tailwater.area].extend(exchange.tailwater.iter().map(scale));
        exchanges.push(exchange);
    }
    Ok((flows, exchanges))
}

#[derive(Debug)]
pub struct AreaOutput {
    /// The run keeps the summary extrema and no base row by cells or faces.
    pub(crate) envelope_only: bool,
    pub water_surface: Vec<f32>,
    pub(crate) restart_checkpoints: Vec<restart_output::Checkpoint>,
    pub(crate) reference: Option<reference_output::Samples>,
    pub face_velocity: Vec<f32>,
    /// `Face Flow` per base-output row and face, cfs (empty unless the additional-output switch
    /// is on and the plan names it).
    pub face_flow: Vec<f32>,
    /// `Face Water Surface` per base-output row and face, ft (empty unless the switch is on and
    /// the plan names it).
    pub face_water_surface: Vec<f32>,
    /// `Face Shear Stress` per base-output row and face, lb/ft² (empty unless the plan names it
    /// and the route writes it).
    pub face_shear_stress: Vec<f32>,
    /// `Cell Velocity - Velocity X` / `- Y` per base-output row and cell, ft/s (empty unless the
    /// switch is on, the plan names it and the rule applies).
    pub cell_velocity_x: Vec<f32>,
    pub cell_velocity_y: Vec<f32>,
    /// `Cell Water Surface Error` per base-output row and cell, ft (empty unless the plan names
    /// it). Signed final outer-iteration correction (`stage - outer_reference`), ghost cells zero.
    pub cell_water_surface_error: Vec<f32>,
    /// `Face Courant` per base-output row and face, dimensionless (`|V_f| * dt / dx_f`, empty
    /// unless the plan names it).
    pub face_courant: Vec<f32>,
    pub cell_count: usize,
    pub face_count: usize,
    pub computations: Vec<AreaComputation>,
    pub hydrograph_computations: Vec<AreaComputation>,
    /// DSS Adaptive Hydrograph Output rows (Courant stepping only).
    pub adaptive_computations: Vec<AreaComputation>,
    pub iterations: Vec<AreaIteration>,
    pub boundaries: Vec<BoundarySeries>,
    /// Per boundary line: the rows whose written line stage rests on a flow threshold of the
    /// normal-depth line-stage rule under rain that no HEC-RAS run has confirmed (see
    /// `forcing::line_stage_rests_on_assumption`).
    pub assumed_line_stage_rows: Vec<usize>,
    pub summary: Option<AreaSummary>,
    pub volume_accounting: VolumeAccounting,
    /// The storage gained beyond the booked flows (negative: short of them), acre-ft, and its
    /// share of the starting storage and inflow in percent, when that share reaches
    /// [`VOLUME_WARNING_PERCENT`]. Withdrawals count as booked.
    pub unbalanced: Option<[f64; 2]>,
    /// External inflow and outflow, then internal inflow and outflow through two-mesh
    /// connections, acre-ft.
    pub split_volume: [f32; 4],
    /// Starting and ending storage and external inflow and outflow, ft³.
    pub external_volume: [f64; 4],
    /// Infiltrated depth since the last curve-number reset per base-output row and cell,
    /// inches (empty without infiltration).
    pub cumulative_infiltration_inches: Vec<f32>,
    /// Running sum of the rainfall excess per base-output row and cell, inches (empty without
    /// infiltration).
    pub cumulative_excess_inches: Vec<f32>,
    /// Base-output cumulative percolation depth in inches for deficit-and-constant.
    pub cumulative_percolation_inches: Vec<f32>,
    /// Gross cumulative rainfall per base-output row and cell, inches (empty without rain).
    pub cumulative_precipitation_inches: Vec<f32>,
    /// Cumulative evapotranspiration of standing water per base-output row and cell, inches
    /// (empty without evapotranspiration).
    pub cumulative_evapotranspiration_inches: Vec<f32>,
    /// Mode-32 bridge series of the opt-in bridge trial (empty otherwise).
    pub bridges: Vec<fast_unsteady_results::twod::BridgeSeries>,
    /// Native output prepends warm-up rows in memory after the solve.
    pub(crate) in_memory: bool,
    /// Slim runs write warm-up rows on this same sink before the main time axis.
    preceding_rows: usize,
    /// Zero rows only for explicitly retained viscosity components.
    eddy: [Vec<f32>; 3],
    /// The HDF stage sink the base rows are streamed to ([`Self::stream_row`]).
    pub(crate) sink: Option<fast_unsteady_h5::stage::Sink>,
    /// Per [`BaseSeries`]: the rows streamed to the stage, no longer in memory.
    pub(crate) streamed: [Option<StreamedRows>; BaseSeries::ALL.len()],
    /// Requested series suppressed by the slim policy. Keep their names for the receipt.
    pub(crate) dropped: [bool; BaseSeries::ALL.len()],
    /// The steps that did not converge at first ([`crate::pieces`]).
    pub redone: crate::pieces::RedoneSteps,
    pub substep: Option<dw_substep::Stats>,
    /// The state being recorded ends a later piece of its interval than the first.
    pub(crate) later_piece: bool,
}

/// A base series of a 2D area that a staged solve may stream ([`AreaOutput::series`]): rows by
/// cells or faces, written under the area's base-output group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseSeries {
    WaterSurface,
    FaceVelocity,
    FaceFlow,
    FaceWaterSurface,
    FaceShearStress,
    CellVelocityX,
    CellVelocityY,
    FaceEddy,
    CellEddyX,
    CellEddyY,
    CellWaterSurfaceError,
    FaceCourant,
    CumulativePrecipitation,
    CumulativeInfiltration,
    CumulativeExcess,
    CumulativePercolation,
    CumulativeEvapotranspiration,
}

impl BaseSeries {
    pub const ALL: [Self; 17] = [
        Self::WaterSurface,
        Self::FaceVelocity,
        Self::FaceFlow,
        Self::FaceWaterSurface,
        Self::FaceShearStress,
        Self::CellVelocityX,
        Self::CellVelocityY,
        Self::FaceEddy,
        Self::CellEddyX,
        Self::CellEddyY,
        Self::CellWaterSurfaceError,
        Self::FaceCourant,
        Self::CumulativePrecipitation,
        Self::CumulativeInfiltration,
        Self::CumulativeExcess,
        Self::CumulativePercolation,
        Self::CumulativeEvapotranspiration,
    ];

    /// The dataset's name in the area's base-output group.
    pub fn dataset(self) -> &'static str {
        match self {
            Self::WaterSurface => "Water Surface",
            Self::FaceVelocity => "Face Velocity",
            Self::FaceFlow => "Face Flow",
            Self::FaceWaterSurface => "Face Water Surface",
            Self::FaceShearStress => "Face Shear Stress",
            Self::CellVelocityX => "Cell Velocity - Velocity X",
            Self::CellVelocityY => "Cell Velocity - Velocity Y",
            Self::FaceEddy => "Face Eddy Viscosity",
            Self::CellEddyX => "Cell Eddy Viscosity - Eddy Viscosity X",
            Self::CellEddyY => "Cell Eddy Viscosity - Eddy Viscosity Y",
            Self::CellWaterSurfaceError => "Cell Water Surface Error",
            Self::FaceCourant => "Face Courant",
            Self::CumulativePrecipitation => "Cell Cumulative Precipitation Depth",
            Self::CumulativeInfiltration => "Cell Cumulative Infiltration Depth",
            Self::CumulativeExcess => "Cell Cumulative Excess Depth",
            Self::CumulativePercolation => "Cell Cumulative Percolation Depth",
            Self::CumulativeEvapotranspiration => "Cell Cumulative Evapotranspiration Depth",
        }
    }

    fn per_cell(self) -> bool {
        !matches!(
            self,
            Self::FaceVelocity
                | Self::FaceFlow
                | Self::FaceEddy
                | Self::FaceWaterSurface
                | Self::FaceShearStress
                | Self::FaceCourant
        )
    }
}

impl AreaOutput {
    fn values(&self, series: BaseSeries) -> &Vec<f32> {
        match series {
            BaseSeries::WaterSurface => &self.water_surface,
            BaseSeries::FaceVelocity => &self.face_velocity,
            BaseSeries::FaceFlow => &self.face_flow,
            BaseSeries::FaceWaterSurface => &self.face_water_surface,
            BaseSeries::FaceShearStress => &self.face_shear_stress,
            BaseSeries::CellVelocityX => &self.cell_velocity_x,
            BaseSeries::CellVelocityY => &self.cell_velocity_y,
            BaseSeries::FaceEddy => &self.eddy[0],
            BaseSeries::CellEddyX => &self.eddy[1],
            BaseSeries::CellEddyY => &self.eddy[2],
            BaseSeries::CellWaterSurfaceError => &self.cell_water_surface_error,
            BaseSeries::FaceCourant => &self.face_courant,
            BaseSeries::CumulativePrecipitation => &self.cumulative_precipitation_inches,
            BaseSeries::CumulativeInfiltration => &self.cumulative_infiltration_inches,
            BaseSeries::CumulativeExcess => &self.cumulative_excess_inches,
            BaseSeries::CumulativePercolation => &self.cumulative_percolation_inches,
            BaseSeries::CumulativeEvapotranspiration => &self.cumulative_evapotranspiration_inches,
        }
    }

    fn values_mut(&mut self, series: BaseSeries) -> &mut Vec<f32> {
        match series {
            BaseSeries::WaterSurface => &mut self.water_surface,
            BaseSeries::FaceVelocity => &mut self.face_velocity,
            BaseSeries::FaceFlow => &mut self.face_flow,
            BaseSeries::FaceWaterSurface => &mut self.face_water_surface,
            BaseSeries::FaceShearStress => &mut self.face_shear_stress,
            BaseSeries::CellVelocityX => &mut self.cell_velocity_x,
            BaseSeries::CellVelocityY => &mut self.cell_velocity_y,
            BaseSeries::FaceEddy => &mut self.eddy[0],
            BaseSeries::CellEddyX => &mut self.eddy[1],
            BaseSeries::CellEddyY => &mut self.eddy[2],
            BaseSeries::CellWaterSurfaceError => &mut self.cell_water_surface_error,
            BaseSeries::FaceCourant => &mut self.face_courant,
            BaseSeries::CumulativePrecipitation => &mut self.cumulative_precipitation_inches,
            BaseSeries::CumulativeInfiltration => &mut self.cumulative_infiltration_inches,
            BaseSeries::CumulativeExcess => &mut self.cumulative_excess_inches,
            BaseSeries::CumulativePercolation => &mut self.cumulative_percolation_inches,
            BaseSeries::CumulativeEvapotranspiration => {
                &mut self.cumulative_evapotranspiration_inches
            }
        }
    }

    /// A base series for the results tree: its values, or the rows streamed to the HDF stage.
    /// The value field of a streamed series is empty (it holds no more than the row being
    /// recorded during the run).
    pub fn series(&self, series: BaseSeries) -> SeriesValues<'_> {
        if self.dropped[series as usize] {
            return SeriesValues::Dropped;
        }
        match self.streamed[series as usize] {
            Some(rows) => SeriesValues::Streamed(rows),
            None => SeriesValues::Values(self.values(series)),
        }
    }

    /// Decide before collecting output values. The solver still uses its original switches
    /// for hydraulic state, diagnostics and summaries.
    pub(crate) fn collect_series(&mut self, series: BaseSeries, has_flow: bool) -> bool {
        if self.in_memory {
            return true;
        }
        let keep = self
            .sink
            .as_ref()
            .and_then(|s| s.slim_policy())
            .is_none_or(|policy| policy.keeps_series(series.dataset(), has_flow));
        self.dropped[series as usize] = !keep;
        keep
    }

    pub(crate) fn select_outputs(
        &mut self,
        mut requested: crate::additional_outputs::AdditionalOutputs,
    ) -> crate::additional_outputs::AdditionalOutputs {
        use BaseSeries::*;
        if !self.slim() {
            return requested;
        }
        let has_flow = requested.face_flow;
        if requested.face_eddy_viscosity {
            for series in [FaceEddy, CellEddyX, CellEddyY] {
                if self.collect_series(series, has_flow) {
                    let width = if series.per_cell() {
                        self.cell_count
                    } else {
                        self.face_count
                    };
                    self.values_mut(series).resize(width, 0.0);
                }
            }
        }
        self.collect_series(FaceVelocity, has_flow);
        requested.face_water_surface =
            requested.face_water_surface && self.collect_series(FaceWaterSurface, has_flow);
        requested.summary_face_shear =
            requested.summary_face_shear && self.collect_series(FaceShearStress, has_flow);
        requested.cell_water_surface_error = requested.cell_water_surface_error
            && self.collect_series(CellWaterSurfaceError, has_flow);
        requested.face_courant =
            requested.face_courant && self.collect_series(FaceCourant, has_flow);
        if requested.cell_velocity {
            let x = self.collect_series(CellVelocityX, has_flow);
            let y = self.collect_series(CellVelocityY, has_flow);
            requested.cell_velocity = x || y;
        }
        requested
    }

    fn slim(&self) -> bool {
        self.sink
            .as_ref()
            .is_some_and(|s| s.slim_policy().is_some())
    }

    fn add_eddy(&self, tree: &mut ResultsTree, area: &str, rows: usize) -> Result<(), String> {
        use fast_unsteady_results::twod;
        if self.slim() {
            let values = [
                BaseSeries::FaceEddy,
                BaseSeries::CellEddyX,
                BaseSeries::CellEddyY,
            ]
            .map(|series| self.series(series));
            twod::add_eddy_viscosity_series(
                tree,
                area,
                rows,
                self.cell_count,
                self.face_count,
                values,
            )
        } else {
            twod::add_eddy_viscosity_zeros(tree, area, rows, self.cell_count, self.face_count)
        }
    }

    /// SWE drivers historically buffer native rows. Stream only in a slim stage.
    pub(crate) fn stream_slim(&mut self, area: &str) -> Result<(), String> {
        if self.slim() {
            self.stream_row(area)?;
        }
        Ok(())
    }

    pub(crate) fn append_velocities(&mut self, mesh: &Mesh, velocity: &[f64], weights: &[f64]) {
        crate::cell_velocity::append_selected(
            mesh,
            velocity,
            weights,
            (!self.dropped[BaseSeries::CellVelocityX as usize])
                .then_some(&mut self.cell_velocity_x),
            (!self.dropped[BaseSeries::CellVelocityY as usize])
                .then_some(&mut self.cell_velocity_y),
        );
    }

    /// After base row `computations.len() - 1` is recorded, hand the rows of the wide series to
    /// the HDF stage and drop them from memory. At this point the ghost corrections and velocity
    /// signs are final, and the series are append-only.
    ///
    /// A slim sink travels with the output, including on an asynchronous recorder thread.
    pub(crate) fn stream_row(&mut self, area: &str) -> Result<(), String> {
        if self.in_memory {
            return Ok(());
        }
        let Some(number) = self.computations.len().checked_sub(1) else {
            return Ok(());
        };
        self.stream_row_at(area, number)
    }

    /// SWE records precipitation on the solver thread while a resident device writer
    /// owns the base computations and their row count.
    pub(crate) fn stream_row_at(&mut self, area: &str, number: usize) -> Result<(), String> {
        use fast_unsteady_h5::stage::Sink;
        if number == 0 && self.sink.is_none() && !self.in_memory {
            self.sink = Sink::current();
        }
        let Some(sink) = self.sink.clone() else {
            return Ok(());
        };
        let root = format!("{}/2D Flow Areas/{area}", fast_unsteady_results::BASE_TS);
        let mut rows = Vec::new();
        let mut sent = Vec::new();
        for series in BaseSeries::ALL {
            if self.dropped[series as usize]
                || (sink.slim_policy().is_none()
                    && matches!(
                        series,
                        BaseSeries::CellVelocityX | BaseSeries::CellVelocityY
                    ))
            {
                continue;
            }
            let width = if series.per_cell() {
                self.cell_count
            } else {
                self.face_count
            };
            let values = self.values(series);
            let path = || format!("{root}/{}", series.dataset());
            match self.streamed[series as usize] {
                None if number == 0 && values.len() == width => {
                    if let Some(row) = sink.row(path(), self.preceding_rows, values)? {
                        rows.push(row);
                        sent.push(series);
                    }
                }
                // Too narrow, or first written after the first row: kept in memory.
                None => {}
                Some(streamed) if streamed.rows == number && values.len() == width => {
                    rows.push(
                        sink.row(path(), self.preceding_rows + number, values)?
                            .ok_or_else(|| format!("{}: a streamed row is too narrow", path()))?,
                    );
                    sent.push(series);
                }
                Some(streamed) => {
                    return Err(format!(
                        "{}: base row {number} has {} values after {} streamed rows of {width}",
                        path(),
                        values.len(),
                        streamed.rows
                    ));
                }
            }
        }
        for series in sent {
            let generation = sink.generation();
            let mut values = std::mem::take(self.values_mut(series));
            let entry = self.streamed[series as usize].get_or_insert(StreamedRows {
                generation,
                rows: 0,
                width: values.len(),
                extremes: Default::default(),
            });
            entry.extremes.update(&values);
            entry.rows += 1;
            // Keep one row's allocation for the next row; release any reservation for the run.
            values.clear();
            values.shrink_to(entry.width);
            *self.values_mut(series) = values;
        }
        sink.send(rows)
    }
}

impl AreaOutput {
    /// The output of a run with summaries and `rows` base rows, which an envelope-only run does
    /// not keep.
    pub(crate) fn for_run(
        mesh: &Mesh,
        boundaries: &[BoundaryLine],
        rows: usize,
        envelope_only: bool,
    ) -> Self {
        let rows = if envelope_only { 0 } else { rows };
        Self {
            envelope_only,
            ..Self::new(mesh, boundaries, rows, true)
        }
    }

    pub(crate) fn new(
        mesh: &Mesh,
        boundaries: &[BoundaryLine],
        rows: usize,
        summaries: bool,
    ) -> Self {
        use fast_unsteady_h5::stage::{STREAM_MIN_WIDTH, is_active};
        // Inside a staged solve a series this wide is streamed row by row and holds one row at a
        // time: reserving every row of the run would commit that memory before row 0.
        let staged = is_active();
        let slim = fast_unsteady_h5::stage::is_slim();
        let reserve = |width: usize| {
            let rows = if slim || (staged && width >= STREAM_MIN_WIDTH) {
                rows.min(1)
            } else {
                rows
            };
            Vec::with_capacity(rows * width)
        };
        Self {
            envelope_only: false,
            water_surface: reserve(mesh.cells.len()),
            restart_checkpoints: Vec::new(),
            reference: None,
            face_velocity: if slim {
                Vec::new()
            } else {
                reserve(mesh.faces.len())
            },
            face_flow: Vec::new(),
            face_water_surface: Vec::new(),
            face_shear_stress: Vec::new(),
            cell_velocity_x: Vec::new(),
            cell_velocity_y: Vec::new(),
            cell_water_surface_error: Vec::new(),
            face_courant: Vec::new(),
            cell_count: mesh.cells.len(),
            face_count: mesh.faces.len(),
            computations: Vec::with_capacity(rows),
            hydrograph_computations: Vec::new(),
            adaptive_computations: Vec::new(),
            iterations: Vec::new(),
            boundaries: boundaries
                .iter()
                .map(|line| boundary_series(mesh, line))
                .collect(),
            assumed_line_stage_rows: vec![0; boundaries.len()],
            summary: summaries.then(|| AreaSummary::new(mesh.cells.len(), mesh.faces.len())),
            volume_accounting: VolumeAccounting::default(),
            unbalanced: None,
            split_volume: [0.0; 4],
            external_volume: [0.0; 4],
            cumulative_infiltration_inches: Vec::new(),
            cumulative_excess_inches: Vec::new(),
            cumulative_percolation_inches: Vec::new(),
            cumulative_precipitation_inches: Vec::new(),
            cumulative_evapotranspiration_inches: Vec::new(),
            bridges: Vec::new(),
            in_memory: false,
            preceding_rows: 0,
            eddy: Default::default(),
            sink: if slim {
                fast_unsteady_h5::stage::Sink::current()
            } else {
                None
            },
            streamed: [None; BaseSeries::ALL.len()],
            dropped: [false; BaseSeries::ALL.len()],
            redone: Default::default(),
            substep: None,
            later_piece: false,
        }
    }

    /// Whether the state being recorded ends the first step of the main run.
    pub(crate) fn ends_first_step(&self) -> bool {
        self.iterations.len() == 2 && !self.later_piece
    }

    /// The warning of an area whose water balance is off ([`Self::unbalanced`]). The default solve
    /// repeats HEC-RAS here, so a result can agree with native and still get it.
    pub fn volume_warning(&self, area: &str) -> Option<String> {
        let [error, percent] = self.unbalanced?;
        let than = if error < 0.0 { "less" } else { "more" };
        Some(format!(
            "2D area '{area}': the water balance is off by {percent:.3} % of the starting storage and inflow: the cells end with {:.4e} acre-ft {than} water than the booked flows leave them. A diffusion-wave step is accepted without testing the cells that drain, and an outflow is booked as a mean of two steps when theta is below 1; the default solve does both as HEC-RAS does (docs/native-defects.md, ND-4). {} closes the balance.",
            error.abs(),
            crate::corrections::CORRECT_DRYING_CELL_MASS
        ))
    }

    /// One warning per normal-depth line whose written `Stage` rested, on at least one row, on a
    /// flow threshold of the line-stage rule under rain that no HEC-RAS run has confirmed.
    pub fn line_stage_warnings(&self) -> impl Iterator<Item = String> + '_ {
        self.boundaries
            .iter()
            .zip(&self.assumed_line_stage_rows)
            .filter(|&(_, &rows)| rows > 0)
            .map(|(line, rows)| {
                format!(
                    "normal-depth line '{}': the written Stage on {rows} output row(s) rests on an assumption. Under rain the line's last face stood more than 10 ft above the line's lowest stage and carried flow, so a flow threshold (0.01, 0.1, 1 or 5 cfs, chosen by the 20, 30 and 50 ft bands) decided between the lowest stage and the flow-weighted mean. No HEC-RAS run has confirmed those thresholds. Hydraulic results do not depend on this column.",
                    line.name
                )
            })
    }
}

#[derive(Debug)]
pub struct Output {
    pub times: Vec<Instant>,
    pub computation_times: Vec<Instant>,
    pub step_seconds: Vec<f32>,
    pub storage_connection: Vec<ConnectionSample>,
    /// Per output row and mesh link: the accepted exchange and the gate opening.
    pub mesh_links: Vec<Vec<(MeshExchange, f32)>>,
    /// Exchange of every linked connection at the start and after each accepted step.
    pub mesh_link_steps: Vec<Vec<MeshExchange>>,
    /// Rows of every same-mesh connection (area order) at the start and after each step.
    pub same_mesh_steps: Vec<Vec<MeshLinkSample>>,
    pub pool_results: Option<PoolResult>,
    pub areas: Vec<AreaOutput>,
    /// Calibration-region series of a fixed-step 2D-only run.
    pub calibration_regions: Option<RegionOutput>,
    /// The Base Output rows of the combined warm-up steps, when the plan writes them.
    pub warmup: Option<warmup_rows::WarmupRows>,
}

impl Model {
    /// Why correction ND-4 does not cover this plan: a flow it does not limit or book.
    pub(crate) fn drying_correction_gap(&self) -> Option<&'static str> {
        let structures = !self.same_mesh_links.is_empty()
            || !self.mesh_links.is_empty()
            || !self.bridges.is_empty()
            || self.bridge_trial
            || self.pool_connection.is_some();
        if structures {
            Some("a plan with a 2D connection, a storage area or a bridge")
        } else if self.evapotranspiration.is_some() {
            Some("a plan with evapotranspiration")
        } else if self.internal_lines.iter().any(|lines| !lines.is_empty()) {
            Some("a plan with a flow on an internal boundary line")
        } else {
            None
        }
    }

    /// The writes `request` asks for and the plan fields their files record, or why they cannot
    /// be written exactly.
    pub(crate) fn restart_write_plan(
        &self,
        bundle: &Bundle,
        request: WriteRequest,
    ) -> Result<(DwPlanFields, Vec<restart_output::Target>), WriteRefusal> {
        if bundle.summary.file_version != fast_unsteady_bundle::restart::RELEASE_DW
            || bundle.summary.units_system != "US Customary"
            || self.ruleset != RuleSet::Hecras70
        {
            return Err(WriteRefusal::new(
                "restart.write_2d_version",
                "unsupported release or units for 2D restart output",
            ));
        }
        if self.geometry.areas.len() != 1
            || self.restart.is_some()
            || self.pool_connection.is_some()
            || !self.mesh_links.is_empty()
            || !self.same_mesh_links.is_empty()
            || !self.bridges.is_empty()
        {
            return Err(WriteRefusal::new(
                "restart.write_2d_scope",
                "2D restart output requires a computed start on one standalone area",
            ));
        }
        let area = &self.geometry.areas[0];
        let infiltration = bundle
            .h5
            .exists(&format!(
                "{}/{}/Infiltration",
                crate::geometry::AREAS,
                area.name
            ))
            .map_err(|error| WriteRefusal::new("restart.write_2d_scope", error))?;
        // The curve-number record is written on a fixed step without percent impervious, the
        // form graded against native files; any other loss layer or clock is refused.
        let curve_number = self
            .infiltration
            .first()
            .and_then(Option::as_ref)
            .is_some_and(|l| !l.is_deficit_constant() && !l.is_green_ampt() && !l.has_impervious());
        if let Some(reason) = restart_write_refusal(
            self.areas[0].step.theta == 1.0,
            infiltration && !(curve_number && self.native_courant.is_none()),
            self.additional.any(),
        ) {
            return Err(WriteRefusal::new("restart.write_2d_scope", reason));
        }
        let project = &bundle.summary.project_stem;
        let plan = &bundle.summary.plan_number;
        let (step_hours, targets) = match self.native_courant {
            None => {
                let step = self.base_step.whole_seconds().ok_or_else(|| {
                    WriteRefusal::new(
                        "restart.write_2d_scope",
                        "a restart file of a run with a fractional-second computation interval",
                    )
                })?;
                let targets =
                    restart_output::targets(request, self.start, self.end, step, project, plan)?;
                (step as f64 / 3600.0, targets)
            }
            Some(settings) => {
                let same_mesh = !self.same_mesh_links.is_empty();
                let accept_native = crate::adaptive::courant_accept_native(same_mesh)
                    .map_err(|error| WriteRefusal::new("restart.write_2d_scope", error))?;
                let clock = crate::adaptive::NativeStepController::with_ladder(
                    settings,
                    self.base_step_seconds(),
                    self.output_seconds,
                    self.rules,
                    accept_native,
                )
                .map_err(|error| WriteRefusal::new("restart.write_2d_scope", error))?;
                // A write time takes a whole number of seconds; the Courant steps always end on
                // it only when it is a multiple of the largest step on the ladder.
                let targets =
                    restart_output::targets(request, self.start, self.end, 1, project, plan)?;
                for target in &targets {
                    let on_ladder = clock
                        .ticks(target.elapsed_seconds)
                        .is_some_and(|ticks| ticks % clock.largest_ticks() == 0);
                    if !on_ladder && target.elapsed_seconds != self.end - self.start {
                        return Err(WriteRefusal::new(
                            "restart.write_time_unaligned",
                            format!(
                                "{} s after the start is not on the largest Courant step",
                                target.elapsed_seconds
                            ),
                        ));
                    }
                }
                // The record holds the starting step of the ladder.
                (clock.next_hours(), targets)
            }
        };
        let fields = DwPlanFields {
            initial_elevation: self.initial_elevations[0],
            step_hours,
        };
        Ok((fields, targets))
    }

    /// [`Self::restart_write_plan`], keeping the write times for the solve to capture.
    pub(crate) fn plan_restart_write(
        &mut self,
        bundle: &Bundle,
        request: WriteRequest,
    ) -> Result<DwPlanFields, WriteRefusal> {
        let (fields, targets) = self.restart_write_plan(bundle, request)?;
        self.restart_targets = targets;
        Ok(fields)
    }

    /// Enable output at the plan's compiled reference locations.
    pub fn enable_reference_output(&mut self, bundle: &Bundle) -> Result<(), String> {
        self.enable_reference_output_if_supported(bundle, true)
    }

    /// Enable output at the plan's compiled reference locations when supported (HEC-RAS 7.0 + US
    /// Customary). When `strict` is false (default-on behavior), unsupported rule sets or unit
    /// systems leave reference locations disabled so the plan still solves and reports them as
    /// omitted outputs instead of refusing.
    pub(crate) fn enable_reference_output_if_supported(
        &mut self,
        bundle: &Bundle,
        strict: bool,
    ) -> Result<(), String> {
        let locations = reference_output::read(&bundle.h5, &self.geometry)?;
        if locations.iter().any(|area| !area.is_empty()) {
            if UnitSystem::of(&bundle.summary.units_system).is_none()
                || self.ruleset != RuleSet::Hecras70
            {
                if strict {
                    return Err(
                        "2D reference output requires the 7.0 rule set and US Customary or SI units"
                            .into(),
                    );
                }
                return Ok(());
            }
            self.reference_locations = locations;
        }
        Ok(())
    }

    /// What the reference locations of an area with this authored `level` report on the first row.
    pub(crate) fn reference_start(&self, level: Option<f32>) -> reference_output::Start {
        if self.connection_warmup_steps > 0 {
            reference_output::Start::Stepped
        } else {
            self.reference_start_before_steps(level)
        }
    }

    /// The first row where no combined warm-up step came before it.
    pub(crate) fn reference_start_before_steps(
        &self,
        level: Option<f32>,
    ) -> reference_output::Start {
        if self.prior.is_some() || !self.point_levels.is_empty() {
            reference_output::Start::State
        } else {
            reference_output::Start::Level(level)
        }
    }

    /// Give the reference lines of a SWE-ELM area its authored initial elevation. The SWE-ELM
    /// start does not use it, but HEC-RAS reports it on the first row of a line.
    pub(crate) fn read_reference_elevations(&mut self, bundle: &Bundle) -> Result<(), String> {
        if self.reference_locations.iter().all(|l| l.is_empty()) {
            return Ok(());
        }
        let elevations = area_initial_elevations(bundle, self.geometry.areas.len())?;
        for (locations, elevation) in self.reference_locations.iter_mut().zip(elevations) {
            locations.initial_elevation = elevation;
        }
        Ok(())
    }

    /// Day value of the first saved row. Retained 7.0.2 results hold +0 when a plan with a
    /// connection (a storage pool, linked meshes, bridge or same-mesh connections) has warmup
    /// steps, and -0 when a plan has none. No retained result covers a plan with warmup steps and
    /// no connection: its day stays -0 unless `unverified_first_row` asks for +0.
    pub fn initial_output_day(&self, output: &Output) -> f64 {
        if output.pool_results.is_some() {
            0.0
        } else {
            self.start_day()
        }
    }

    /// The first row's day: +0 with warmup steps in a plan that has a connection (or that asks
    /// for the unverified rule), or that takes them under an area rain record on SWE-ELM, else -0.
    pub(crate) fn start_day(&self) -> f64 {
        let connected = self.write_warmup
            || self.pool_connection.is_some()
            || self.bridge_trial
            || !self.mesh_links.is_empty()
            || !self.same_mesh_links.is_empty();
        if self.connection_warmup_steps > 0
            || self.plan_warmup_count > 0 && (connected || self.unverified_first_row)
        {
            0.0
        } else {
            -0.0
        }
    }

    /// The wide Base Output series of one area besides `Water Surface` and `Face Velocity`.
    fn add_area_base_series(
        &self,
        tree: &mut ResultsTree,
        area: &str,
        values: &AreaOutput,
        rows: usize,
    ) -> Result<(), String> {
        let precipitation = values.series(BaseSeries::CumulativePrecipitation);
        if !precipitation.is_empty() {
            fast_unsteady_results::twod::add_cumulative_precipitation(
                tree,
                area,
                rows,
                values.cell_count,
                precipitation,
            )?;
        }
        let face_flow = values.series(BaseSeries::FaceFlow);
        if !face_flow.is_empty() {
            fast_unsteady_results::twod::add_face_flow(
                tree,
                area,
                rows,
                values.face_count,
                face_flow,
            )?;
        }
        let face_water_surface = values.series(BaseSeries::FaceWaterSurface);
        if !face_water_surface.is_empty() {
            fast_unsteady_results::twod::add_face_water_surface(
                tree,
                area,
                rows,
                values.face_count,
                face_water_surface,
            )?;
        }
        let face_shear_stress = values.series(BaseSeries::FaceShearStress);
        if !face_shear_stress.is_empty() {
            fast_unsteady_results::twod::add_face_shear_stress(
                tree,
                area,
                rows,
                values.face_count,
                face_shear_stress,
            )?;
        }
        if self.additional.face_eddy_viscosity {
            values.add_eddy(tree, area, rows)?;
        }
        if !values.series(BaseSeries::CellVelocityX).is_empty() {
            fast_unsteady_results::twod::add_cell_velocity(
                tree,
                area,
                rows,
                values.cell_count,
                values.series(BaseSeries::CellVelocityX),
                values.series(BaseSeries::CellVelocityY),
            )?;
        }
        fast_unsteady_results::twod::add_cumulative_losses(
            tree,
            area,
            rows,
            values.cell_count,
            values.series(BaseSeries::CumulativeInfiltration),
            values.series(BaseSeries::CumulativeExcess),
        )?;
        let percolation = values.series(BaseSeries::CumulativePercolation);
        if !percolation.is_empty() {
            fast_unsteady_results::twod::add_cumulative_percolation(
                tree,
                area,
                rows,
                values.cell_count,
                percolation,
            )?;
        }
        let evapotranspiration = values.series(BaseSeries::CumulativeEvapotranspiration);
        if !evapotranspiration.is_empty() {
            fast_unsteady_results::twod::add_cumulative_evapotranspiration(
                tree,
                area,
                rows,
                values.cell_count,
                evapotranspiration,
            )?;
        }
        Ok(())
    }

    fn independent_acres(&self, two_d_only: bool) -> Option<f64> {
        (two_d_only && self.geometry.areas.len() > 1 && self.mesh_links.is_empty()).then(|| {
            self.geometry
                .areas
                .iter()
                .flat_map(|area| &area.mesh.cells[..area.mesh.physical_cell_count])
                .map(|cell| f64::from(cell.surface_area))
                .sum::<f64>()
                / 43_560.0
        })
    }

    /// Assemble the native-layout result tree from a fixed-step development run.
    pub fn fixed_step_result_tree(
        &self,
        bundle: &Bundle,
        output: &Output,
    ) -> Result<ResultsTree, String> {
        let dss = DssIntervals::read(bundle, self.base_step)?;
        let areas: Vec<_> = self
            .geometry
            .areas
            .iter()
            .zip(&output.areas)
            .map(|(area, result)| AreaSeries {
                name: &area.name,
                cell_count: result.cell_count,
                face_count: result.face_count,
                water_surface: result.series(BaseSeries::WaterSurface),
                face_velocity: result.series(BaseSeries::FaceVelocity),
            })
            .collect();
        let initial_day = self.initial_output_day(output);
        let mut tree = fixed_step_series_through(
            bundle,
            &output.times,
            &output.step_seconds,
            &areas,
            initial_day,
            self.end,
        )?;
        if !self.reference_locations.is_empty() {
            reference_output::write(
                &mut tree,
                &self.geometry,
                &self.reference_locations,
                &output.areas,
                output.times.len(),
                ((self.end - self.start) / dss.hydrograph_seconds + 1) as usize,
                None,
            )?;
        }
        for (area, values) in areas.iter().zip(&output.areas) {
            add_base_computations(&mut tree, area.name, &values.computations);
            add_boundary_lines(&mut tree, area.name, &values.boundaries)?;
            add_area_bridges(&mut tree, &values.bridges, &dss, self.output_seconds)?;
            let summary = values
                .summary
                .as_ref()
                .ok_or("fixed-step result tree requires recorded summaries")?;
            if self.restart.is_some() {
                add_restarted_area_summary(&mut tree, area.name, summary)?;
            } else {
                add_area_summary(&mut tree, area.name, summary)?;
            }
            add_dss_hydrograph_computations(&mut tree, area.name, &values.hydrograph_computations);
            self.add_area_base_series(&mut tree, area.name, values, output.times.len())?;
            if self.additional.summary_face_shear {
                fast_unsteady_results::twod::add_summary_maximum_face_shear_zeros(
                    &mut tree,
                    area.name,
                    values.face_count,
                )?;
            }
        }
        let cores = bundle
            .summary
            .plan_parameters
            .get("2D Cores (per mesh)")
            .and_then(|value| match value {
                Value::Ints(values) => values.iter().copied().max(),
                value => value.as_i64(),
            })
            .and_then(|cores| i32::try_from(cores).ok())
            .unwrap_or(1);
        let volume: Vec<_> = areas
            .iter()
            .zip(&output.areas)
            .map(|(a, v)| (a.name, v.volume_accounting))
            .collect();
        let max_wsel_error = fast_unsteady_fd1d::placeholder::maximum_placeholder_wsel_error(
            bundle,
            output.computation_times.len().saturating_sub(1),
        )
        .map_err(|error| error.to_string())?
        .unwrap_or(0.0);
        // The reader verifies that 2D Only agrees with the absence of cross sections.
        // A river-coupled plan can have several areas without any mesh-to-mesh links.
        if let Some(acres) = self.independent_acres(bundle.summary.cross_sections == 0) {
            fast_unsteady_results::twod::add_independent_run_summary(
                &mut tree,
                cores,
                &volume,
                max_wsel_error,
                acres,
            );
        } else {
            add_coupled_run_summary(
                &mut tree,
                cores,
                &volume,
                output.pool_results.as_ref().map(|r| &r.volume),
                max_wsel_error,
            );
        }
        let iterations: Vec<_> = areas
            .iter()
            .zip(&output.areas)
            .map(|(a, v)| AreaIterations {
                name: a.name,
                steps: &v.iterations,
            })
            .collect();
        let base = self.base_step.steps_in(self.output_seconds) as usize;
        let hydro = self.base_step.steps_in(dss.hydrograph_seconds) as usize;
        let profile = self.base_step.steps_in(dss.profile_seconds) as usize;
        let blocks = BlockRows::Stride([base, hydro, profile]);
        add_iterations(&mut tree, &iterations, base, hydro)?;
        if let Some(pool) = &output.pool_results {
            add_pool_connection(&mut tree, pool, &blocks, self.start)?;
        }
        if !self.mesh_links.is_empty() {
            for (area, values) in areas.iter().zip(&output.areas) {
                add_area_volume_attributes(
                    &mut tree,
                    area.name,
                    &values.volume_accounting,
                    values.split_volume,
                );
            }
            // The plan balance takes external fluxes only: the transfer between the meshes
            // cancels before rounding.
            let [start, end, inflow, outflow] = output.areas.iter().fold([0.0; 4], |mut sum, a| {
                for (total, value) in sum.iter_mut().zip(a.external_volume) {
                    *total += value;
                }
                sum
            });
            let error = (end - start) - (inflow - outflow);
            let root = format!(
                "{}/Summary/Volume Accounting",
                fast_unsteady_results::UNSTEADY
            );
            if let Some((_, attrs)) = tree.groups.iter_mut().find(|(path, _)| *path == root) {
                for attr in attrs.iter_mut() {
                    let value = match attr.name.as_str() {
                        "Error" => error / VolumeTally::FT3_PER_ACRE_FOOT,
                        "Error Percent" if start + inflow > 0.0 => {
                            100.0 * (error / (start + inflow)).abs()
                        }
                        "Total Boundary Flux of Water In" => {
                            inflow / VolumeTally::FT3_PER_ACRE_FOOT
                        }
                        "Total Boundary Flux of Water Out" => {
                            outflow / VolumeTally::FT3_PER_ACRE_FOOT
                        }
                        _ => continue,
                    };
                    *attr = fast_unsteady_h5::build::attr_f32(&attr.name.clone(), value as f32);
                }
            }
        }
        match (&self.calibration, &output.calibration_regions) {
            (None, None) => {}
            (Some(_), Some(regions)) => {
                let blocks = ["Base Output", "DSS Hydrograph Output"].map(|block| {
                    format!(
                        "{}/Output/Output Blocks/{block}/Unsteady Time Series",
                        fast_unsteady_results::UNSTEADY
                    )
                });
                regions::add_region_series(&mut tree, &blocks, regions)?;
            }
            _ => return Err("calibration-region series are missing from the run".into()),
        }
        for (k, link) in self.mesh_links.iter().enumerate() {
            let samples: Vec<_> = output
                .mesh_link_steps
                .iter()
                .map(|step| link.connection.result_sample(&step[k]))
                .collect();
            add_mesh_link(
                &mut tree,
                &link
                    .connection
                    .output_geometry(link.breach.as_ref().map(|breach| breach.input.station))?,
                &samples,
                &blocks,
                self.start,
            )?;
        }
        // Same-mesh links are numbered in area order, as `same_mesh_steps` rows are.
        let mut ordered: Vec<_> = self.same_mesh_links.iter().collect();
        ordered.sort_by_key(|link| link.layout.area);
        for (k, link) in ordered.into_iter().enumerate() {
            let samples: Vec<_> = output
                .same_mesh_steps
                .iter()
                .map(|row| row[k].clone())
                .collect();
            add_same_mesh_connection(
                &mut tree,
                &self.geometry.areas[link.layout.area].name,
                &link.output_geometry(),
                &samples,
                &blocks,
                self.start,
            )?;
        }
        self.prepend_warmup_rows(&mut tree, output)?;
        fast_unsteady_results::twod::add_compute_messages(&mut tree);
        Ok(tree)
    }

    /// Number of admitted two-mesh connections (qualified Dam form).
    pub fn mesh_link_count(&self) -> usize {
        self.mesh_links.len()
    }

    /// Number of admitted same-mesh connections (design C qualified form).
    pub fn same_mesh_count(&self) -> usize {
        self.same_mesh_links.len()
    }

    /// Whether any connection of the plan breaches.
    pub(crate) fn has_breach(&self) -> bool {
        self.pool_connection
            .as_ref()
            .is_some_and(PoolConnection::has_breach)
            || self
                .mesh_links
                .iter()
                .any(|link| link.breach_identity().is_some())
            || self
                .same_mesh_links
                .iter()
                .any(|link| link.breach_identity().is_some())
    }

    /// The warning of each weir-equation connection the run drowned beyond the compared range.
    pub fn drowned_weir_warnings(&self) -> Vec<String> {
        (self.same_mesh_links.iter())
            .filter_map(SameMeshLink::drowned_warning)
            .collect()
    }

    /// The same-mesh crest tables read above their last knot over the last run's
    /// accepted steps; `None` without a same-mesh connection.
    pub fn same_mesh_cap_rows(&self) -> Option<crate::same_mesh_link::CapRowReads> {
        (!self.same_mesh_links.is_empty())
            .then(|| crate::same_mesh_link::CapRowReads::collect(&self.same_mesh_links))
    }

    /// Whether this model writes the `Calibration Regions` series its plan asks for.
    ///
    /// The region tally and rows do not read rain, infiltration or the time-step control: rain
    /// and infiltration reach a row only through the storage, and so stay in its volume error.
    /// Native Courant stepping books the Base and Adaptive blocks and resamples the fixed block,
    /// and a same-mesh connection books its gates in the internal term. A storage pool (its
    /// gates, crest and breach) and a two-mesh link move water through boundary faces of the
    /// mesh; the tally books those faces on the perimeter, as HEC-RAS 7.0.2 does (derived
    /// BaldEagle p18 and p19 regions; `docs/calibration-regions.md`).
    pub fn writes_calibration_regions(&self) -> bool {
        self.calibration.is_some()
    }

    /// Read a 2D-only DW plan. Two 2D areas joined by an SA/2D connection are admitted only in
    /// the qualified Dam form (an ogee crest with approach ratio 0.6 and one sluice gate group,
    /// whole-file L1 on BaldEagle p18); [`MeshLink`] refuses every other connection.
    pub fn read(bundle: &Bundle) -> Result<Self, String> {
        Self::read_with_reach(bundle, false, "Diffusion Wave")
    }

    /// Read a single-mesh DW rating-curve bridge fixture. `with_drag` selects whether to apply
    /// the experimental bridge feedback or run the control. The default route refuses mode 32;
    /// `--allow-unqualified-feature geometry.2d_bridges` reads the plan here.
    pub fn read_bridge_trial(bundle: &Bundle, with_drag: bool) -> Result<Self, String> {
        Self::read_bridges(bundle, "Diffusion Wave", with_drag)
    }

    /// Read a single-mesh plan whose structures are mode-32 bridges and same-mesh connections,
    /// for `equation` (`Diffusion Wave` or `SWE-ELM`), with or without the rating-curve drag.
    /// The connections take the same-mesh route of [`Self::read_admitting`] beside the bridges.
    pub(crate) fn read_bridges(
        bundle: &Bundle,
        equation: &str,
        with_drag: bool,
    ) -> Result<Self, String> {
        Self::read_bridges_admitting(bundle, equation, with_drag, Admissions::default())
    }

    /// [`Self::read_bridges`] with the same input admissions as a standalone computed start.
    /// Bridge mode skips pool and two-mesh readers. Same-mesh links still use their own
    /// precheck and crest policy. The same-mesh precipitation exception excludes bridges.
    pub(crate) fn read_bridges_admitting(
        bundle: &Bundle,
        equation: &str,
        with_drag: bool,
        inputs: Admissions,
    ) -> Result<Self, String> {
        let bridges = crate::bridge::Bridge::read_all(bundle)?;
        // Also check direct reads and controls without drag, before placing any outlets.
        if let Some(detail) = crate::bridge::collision::check(bundle, &bridges)? {
            return Err(format!("{}: {detail}", crate::bridge::KEY));
        }
        let rows = bundle
            .h5
            .compound_strings("Geometry/Structures/Attributes", &["Type"])?;
        if bridges.is_empty() || bundle.h5.exists("Geometry/Storage Areas/Attributes")? {
            return Err("bridge trial requires mode-32 connections and no storage area".into());
        }
        let mut model = Self::read_with_options(
            bundle,
            false,
            equation,
            false,
            false,
            true,
            StartupAdmission::Admitted(inputs),
        )?;
        if rows.len() != bridges.len() + model.same_mesh_links.len() {
            return Err(
                "bridge trial requires every structure to be a mode-32 bridge or a same-mesh \
                 connection"
                    .into(),
            );
        }
        if model.geometry.areas.len() != 1 {
            return Err("bridge trial requires one 2D area".into());
        }
        if model.native_courant.is_some() {
            return Err("bridge trial requires fixed stepping".into());
        }
        if model.ruleset == RuleSet::Hecras66 && equation != "Diffusion Wave" {
            return Err(
                "2D bridges under the HEC-RAS 6.6 rules require the diffusion wave equations: \
                 other equation sets are not compared with HEC-RAS 6.6"
                    .into(),
            );
        }
        for note in bridges
            .iter()
            .filter_map(crate::bridge::Bridge::shared_cells)
        {
            eprintln!(
                "fast-unsteady: warning: 2D bridge {note}. HEC-RAS 6.6 counts them in both stage \
                 averages, and so does this run, which can distort the drag and the flow; HEC-RAS \
                 7.0.2 refuses the geometry"
            );
        }
        model.bridge_structure_cells = bridges
            .iter()
            .flat_map(|bridge| bridge.deck.iter().map(move |deck| (bridge.area, deck.cell)))
            .collect();
        if with_drag {
            model.bridges = bridges;
        }
        Ok(model)
    }

    /// The mode-32 bridges the run applies rating-curve drag on (empty without the opt-in).
    pub fn bridge_count(&self) -> usize {
        self.bridges.len()
    }

    /// One note per bridge with cells on both of its sides, which only the HEC-RAS 6.6 rules run.
    pub(crate) fn shared_bridge_cells(&self) -> Vec<String> {
        self.bridges
            .iter()
            .filter_map(crate::bridge::Bridge::shared_cells)
            .collect()
    }

    pub(crate) fn read_admitting(
        bundle: &Bundle,
        equation: &str,
        allow_breach: bool,
        inputs: Admissions,
        allow_restart: bool,
    ) -> Result<Self, String> {
        let startup = if allow_restart {
            StartupAdmission::Restart
        } else {
            StartupAdmission::Admitted(inputs)
        };
        Self::read_with_options(bundle, false, equation, false, allow_breach, false, startup)
    }

    fn read_with_reach(bundle: &Bundle, coupled: bool, equation: &str) -> Result<Self, String> {
        Self::read_with_options(
            bundle,
            coupled,
            equation,
            false,
            false,
            false,
            StartupAdmission::Admitted(Admissions::default()),
        )
    }

    /// [`Self::read_with_reach`] for a reach that may breach a lateral weir.
    fn read_with_breached_reach(
        bundle: &Bundle,
        equation: &str,
        allow_breach: bool,
    ) -> Result<Self, String> {
        Self::read_with_options(
            bundle,
            true,
            equation,
            false,
            allow_breach,
            false,
            StartupAdmission::Admitted(Admissions::default()),
        )
    }

    fn read_with_reach_options(
        bundle: &Bundle,
        coupled: bool,
        equation: &str,
        direct: bool,
    ) -> Result<Self, String> {
        Self::read_with_options(
            bundle,
            coupled,
            equation,
            direct,
            false,
            false,
            StartupAdmission::Admitted(Admissions::default()),
        )
    }

    fn read_with_options(
        bundle: &Bundle,
        coupled: bool,
        equation: &str,
        direct: bool,
        allow_breach: bool,
        bridge_trial: bool,
        startup_admission: StartupAdmission,
    ) -> Result<Self, String> {
        let _phase = crate::phases::enter(crate::phases::Phase::Model);
        reader_options_admitted(direct, allow_breach, bridge_trial)?;
        let inputs = match startup_admission {
            StartupAdmission::Admitted(inputs) => inputs,
            StartupAdmission::Restart => Admissions::default(),
        };
        crate::step_stats::refuse_probe_settings()?;
        // Refuses a bad value here, so no engine runs on one.
        RuleSwitches::from_env()?;
        let h = &bundle.h5;
        // The 2D reader never reads `Plan Data/Encroachments` or the encroached 1D property
        // tables; refuse them for direct library callers as the capability report does.
        if let Some(feature) = fast_unsteady_bundle::capability::encroachment_features(h)?
            .into_iter()
            .next()
        {
            return Err(format!("{}: {}", feature.key, feature.detail));
        }
        let parameters = &bundle.summary.plan_parameters;
        let only = if coupled { "False" } else { "True" };
        // An SI plan is read in US Customary units, as HEC-RAS computes it
        // ([`fast_unsteady_bundle::units`]); only its 2D-only form has been graded.
        let units = match UnitSystem::of(&bundle.summary.units_system) {
            Some(UnitSystem::UsCustomary) => true,
            Some(UnitSystem::Si) => !coupled,
            None => false,
        };
        if !units
            || parameters.get("2D Only").and_then(Value::as_text) != Some(only)
            || coupled != (bundle.summary.cross_sections != 0)
        {
            return Err(format!(
                "DW solver requires US Customary units (or SI Units on a 2D-only plan) and 2D \
                 Only = {only}"
            ));
        }
        // The per-area equation check below admits DW only. HEC-RAS applies the
        // plan-wide Coriolis option to shallow-water momentum equations.
        let authored_breach = crate::breach::present(bundle)?;
        if authored_breach && !allow_breach {
            return Err("2D breach routing needs its opt-in".into());
        }
        // In a coupled plan the reach reader binds every breach record to a lateral weir, or
        // refuses the plan; the mesh itself has no breach.
        let authored_breach = authored_breach && !coupled;
        let (event_groups, event_sets) = h.members("Event Conditions/Unsteady")?;
        if !event_sets.is_empty()
            || event_groups.iter().any(|group| {
                !matches!(group.as_str(), "Boundary Conditions" | "Initial Conditions")
            })
        {
            return Err(format!(
                "unsupported event inputs: {event_groups:?}, {event_sets:?}"
            ));
        }
        let mut geometry = Geometry::from_bundle(bundle)?;
        let mut pool_connection = if coupled || bridge_trial {
            None
        } else {
            PoolConnection::read(bundle, &geometry)?
        };
        if equation != "Diffusion Wave"
            && !(equation == crate::swe_elm::SWE_ELM && crate::swe_elm::submerged_crest_from_env()?)
            && let Some(pool) = &mut pool_connection
        {
            pool.require_free_crest();
        }
        // Two-mesh links and authored area elevations are DW features (p4a); SWE-ELM plans keep
        // the reader they were qualified with.
        let dw_only = !coupled && pool_connection.is_none() && equation == "Diffusion Wave";
        let mesh_links = if dw_only && !bridge_trial {
            MeshLink::read_all(bundle, &geometry)?
        } else {
            Vec::new()
        };
        // Mode-32 bridges are same-mesh connections outside the routing-type-1 form: the
        // bridge trial reads them through `crate::bridge`, and these readers skip them.
        let mut same_mesh_links = if coupled {
            Vec::new()
        } else {
            // Read off diffusion-wave results only.
            SameMeshLink::read_all(bundle, &mut geometry, equation == "Diffusion Wave")?
        };
        if inputs.same_mesh_above_last_knot {
            same_mesh_links
                .iter_mut()
                .for_each(SameMeshLink::extend_above_last_knot);
        }
        // A storage-area connection may stand beside them. With mesh overflow the crest sections
        // are all a connection adds, and they sit in the face tables both equation sets read, so
        // the SWE-ELM pool route steps them as it steps any other face. A weir-equation crest
        // prescribes the flow of its faces (`swe_elm::weir`).
        let swe_overflow =
            equation == "SWE-ELM" && same_mesh_links.iter().all(SameMeshLink::is_overflow_only);
        if (coupled || !(equation == "Diffusion Wave" || swe_overflow))
            && !same_mesh_links.is_empty()
        {
            return Err(
                "same-mesh connections are admitted in 2D-only plans: diffusion wave, or SWE-ELM \
                 without gates and culverts, either beside a storage connection too"
                    .into(),
            );
        }
        if authored_breach {
            let breached: Vec<(usize, &str)> = pool_connection
                .iter()
                .filter_map(PoolConnection::breach_identity)
                .chain(mesh_links.iter().filter_map(MeshLink::breach_identity))
                .chain(
                    same_mesh_links
                        .iter()
                        .filter_map(SameMeshLink::breach_identity),
                )
                .collect();
            check_breach_records(bundle, &breached)?;
            // SWE-ELM takes the breach of the storage-area connection of one area and of a
            // mesh-overflow connection inside it (a breach beside weir-equation overflow or
            // culverts is refused where the connection is read).
            let swe_breach = equation == "SWE-ELM"
                && geometry.areas.len() == 1
                && mesh_links.is_empty()
                && !breached.is_empty();
            if coupled
                || !(equation == "Diffusion Wave" || swe_breach)
                || NativeCourantControls::read(h)?.is_some()
                || crate::route::has_gridded_rain(bundle)?
            {
                return Err(
                    "breach requires a fixed-step diffusion-wave plan, or one SWE-ELM area whose \
                     storage-area or mesh-overflow connection breaches, without gridded rain"
                        .into(),
                );
            }
        }
        let initial_attrs = h.attrs(INITIAL)?;
        let startup = initial_attrs.get("Startup Mode").and_then(Value::as_text);
        let restart = if startup == Some("Restart File") {
            if !matches!(startup_admission, StartupAdmission::Restart) {
                return Err(
                    "ic.restart_file: diffusion-wave replay requires ic.2d_startup_mode".into(),
                );
            }
            // The qualified restart form carries one mesh and no structure, connection or
            // breach state. Every route main added since is named here so that it refuses
            // with a reason instead of relying on the decoder to reject the layout.
            if !dw_only
                || direct
                || bridge_trial
                || authored_breach
                || geometry.areas.len() != 1
                || !mesh_links.is_empty()
                || !same_mesh_links.is_empty()
            {
                return Err(
                    "ic.restart_file: restart requires standalone single-area diffusion wave"
                        .into(),
                );
            }
            let read_stage = || {
                let area = &geometry.areas[0];
                let point_path =
                    format!("Geometry/2D Flow Areas/{}/FacePoints Coordinate", area.name);
                let points = h
                    .shape(&point_path)?
                    .and_then(|shape| shape.first().copied())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or("missing DW restart face-point count")?;
                let path = fast_unsteady_bundle::restart::input_path(bundle, &initial_attrs)?;
                fast_unsteady_bundle::restart::read_dw(
                    &path,
                    &bundle.summary.file_version,
                    [area.mesh.cells.len(), points, area.mesh.faces.len()],
                    area.mesh.physical_cell_count,
                    &bundle.summary.plan.simulation_start,
                )
            };
            Some(read_stage().map_err(|e| format!("ic.restart_file: {e}"))?)
        } else {
            None
        };
        let prior = if startup == Some(fast_unsteady_bundle::capability::PRIOR_WS_MODE) {
            if direct
                || coupled
                || bridge_trial
                || authored_breach
                || pool_connection.is_some()
                || geometry.areas.len() != 1
                || !mesh_links.is_empty()
                || !same_mesh_links.is_empty()
            {
                return Err(format!(
                    "{}: Startup Mode = Prior WS requires one standalone 2D area",
                    fast_unsteady_bundle::capability::PRIOR_WS_KEY
                ));
            }
            let mut prior = PriorState::read(h, &geometry.areas[0])?;
            prior.initial_elevation = area_initial_elevations(bundle, 1)?[0];
            Some(prior)
        } else {
            None
        };
        // A lateral-coupled layout with storage-area pools lists its pools and areas together.
        let coupled_pools = coupled && h.exists("Geometry/Storage Areas/Attributes")?;
        let mut initial_elevations = if direct {
            direct::initial_elevations(bundle, geometry.areas.len())?
        } else if coupled_pools && restart.is_none() {
            interleaved_area_elevations(bundle, geometry.areas.len())?
        } else if !dw_only || restart.is_some() || prior.is_some() {
            vec![None; geometry.areas.len()]
        } else {
            area_initial_elevations(bundle, geometry.areas.len())?
        };
        let (initial_groups, initial_sets) = h.members(INITIAL)?;
        // The admitted IC point form: the per-cell group holds the points' flooded regions.
        let point_data = inputs.ic_point_levels
            && dw_only
            && !direct
            && initial_groups == ["2D Flow Areas"]
            && initial_sets
                .iter()
                .any(|name| name == "IC Point Elevations");
        let initial_sets: Vec<String> = initial_sets
            .into_iter()
            .filter(|name| !(point_data && name.starts_with("IC Point ")))
            .collect();
        // Otherwise per-cell groups and IC point or unknown datasets are never applied.
        // `route::precheck` refuses them by key before a model is built; the error repeats that
        // key for any caller that reads the model directly.
        if (!initial_groups.is_empty() && !point_data && prior.is_none())
            || initial_sets.iter().any(|name| {
                !matches!(
                    name.as_str(),
                    "Storage Area Elevations" | "Storage Area Fixed" | "Storage Area Names"
                )
            })
        {
            return Err(format!(
                "{}: Initial Conditions holds per-cell, point or unrecognised members (groups {initial_groups:?}, datasets {initial_sets:?}); the prototype requires computed initial conditions without point or restart data",
                fast_unsteady_bundle::capability::INITIAL_CONDITIONS_KEY
            ));
        }
        // The pools' own starting levels belong to the FD storage reader.
        if (!initial_sets.is_empty() && pool_connection.is_none() && !direct && !coupled_pools)
            || (startup != Some("Computed") && restart.is_none() && prior.is_none())
        {
            return Err(
                "prototype requires computed initial conditions without point or restart data"
                    .into(),
            );
        }

        let area_rain = if inputs.precipitation_hydrograph {
            Some(precipitation_hydrograph::read_all(bundle)?).filter(|records| !records.is_empty())
        } else {
            None
        };
        let mut internal_lines = Vec::new();
        let boundaries = boundary::read_with_reach(
            bundle,
            &geometry,
            coupled,
            area_rain.is_some(),
            inputs.internal_lines.then_some(&mut internal_lines),
        )?;
        // The equal split of a zero energy slope is graded on SWE-ELM only.
        if equation != "SWE-ELM"
            && let Some(line) = boundaries.iter().flatten().find(|line| {
                matches!(line.kind, BoundaryKind::Flow { energy_slope, .. } if energy_slope == 0.0)
            })
        {
            return Err(format!(
                "BC line {:?}: an energy slope of 0 for distributing the flow is supported under \
                 SWE-ELM only",
                line.name
            ));
        }
        if let Some(connection) = &pool_connection {
            connection.check_boundaries(&boundaries[connection.area])?;
        }
        let n = geometry.areas.len();
        if n > 1 && mesh_links.is_empty() && !coupled {
            check_shared_boundary_names(
                boundaries.iter().flatten().map(|line| line.name.as_str()),
                internal_lines
                    .iter()
                    .flatten()
                    .map(|line| line.name.as_str()),
            )?;
        }
        let areas = AreaControlReader { parameters, len: n };
        let requested = crate::additional_outputs::AdditionalOutputs::requested(parameters);
        let cell_velocity_omitted = if requested.cell_velocity {
            crate::cell_velocity::refusal(
                &bundle.summary.units_system,
                &fast_unsteady_bundle::omitted_outputs::run_texts(bundle),
            )
        } else {
            None
        };
        let additional = crate::additional_outputs::AdditionalOutputs::gated(
            crate::additional_outputs::AdditionalOutputs {
                cell_velocity: requested.cell_velocity && cell_velocity_omitted.is_none(),
                ..requested
            },
        );
        let names = areas.texts("2D Names")?;
        let methods = areas.texts("2D Equation Set")?;
        let solvers = areas.texts("2D Matrix Solver")?;
        let turbulence = areas.texts("2D Turbulence Formulation")?;
        let slices = areas.ints("2D Number of Time Slices")?;
        let iterations = areas.ints("2D Maximum Iterations")?;
        let stage_tol = areas.floats("2D Water Surface Tolerance")?;
        let volume_tol = areas.floats("2D Volume Tolerance")?;
        let theta = areas.floats("2D Theta")?;
        let warm_theta = areas.floats("2D Theta Warmup")?;
        // "2D Advanced Convergence" turns on a stalled-iteration test that is not implemented.
        // Older plan HDFs lack the attribute; a missing attribute means off.
        let advanced = match parameters.get("2D Advanced Convergence") {
            Some(_) => Some(areas.ints("2D Advanced Convergence")?),
            None => None,
        };
        let ramp = areas.floats("2D Boundary Condition Ramp Up Fraction")?;
        let warm = areas.floats("2D Initial Conditions Ramp Up Time (hrs)")?;
        // A plan whose only connections are same-mesh ones applies the stored warm-up step to
        // five decimals of an hour (see `same_mesh_warm_step_hours`).
        let same_mesh_connections_only = !same_mesh_links.is_empty()
            && pool_connection.is_none()
            && mesh_links.is_empty()
            && !bridge_trial;
        let warm_step_seconds = parameters
            .get("1D-2D Warmup Time Step (hours)")
            .and_then(Value::as_f64)
            .filter(|dt| dt.is_finite() && *dt > 0.0)
            .map(|dt| {
                if same_mesh_connections_only {
                    same_mesh_warm_step_hours(dt) * 3600.0
                } else {
                    dt * 3600.0
                }
            });
        let plan_warmup_count = combined_warmup_count(bundle)?;
        let write_warmup = plan_warmup_count.is_some_and(|count| count > 0)
            && parameters
                .get("HDF Write Warmup")
                .and_then(Value::as_text)
                .map(str::trim)
                == Some("True");
        let connection_warmup_steps = if pool_connection.is_some()
            || write_warmup
            || !mesh_links.is_empty()
            || !same_mesh_links.is_empty()
            || bridge_trial
        {
            plan_warmup_count
                .ok_or_else(|| format!("{PLAN}: invalid combined warmup step count"))?
        } else if coupled || direct || restart.is_some() || prior.is_some() {
            // A reach beside the mesh has its own warm-up. No result covers a restart or a prior
            // water surface with warm-up steps.
            0
        } else {
            plan_warmup_count.unwrap_or(0)
        };
        if n > 1 && mesh_links.is_empty() && !coupled {
            if initial_elevations.iter().any(Option::is_some)
                || point_data
                || restart.is_some()
                || prior.is_some()
            {
                return Err(
                    "independent areas require a computed start without authored elevations".into(),
                );
            }
            if theta.iter().any(|&v| v != 1.0)
                || warm.iter().any(|&v| v != 0.0)
                || plan_warmup_count.unwrap_or(0) > 0
            {
                return Err(
                    "independent diffusion-wave areas require theta 1 and no warm-up".into(),
                );
            }
            if boundaries.iter().flatten().any(|line| {
                matches!(&line.kind, BoundaryKind::Flow { series, .. } if series.at(0.0) != 0.0)
            }) {
                return Err("independent areas require zero initial imposed flow".into());
            }
        }
        let gate_flow_tolerance = same_mesh_links
            .iter()
            .any(|link| link.has_outlets() || link.breach_identity().is_some())
            .then(|| FlowTolerance::read(&bundle.summary.plan_parameters))
            .transpose()?;
        let start = parse_datetime(&bundle.summary.plan.simulation_start)?;
        let area_hydrograph = area_rain.is_some();
        let mut unramped_area_flow = false;
        if area_hydrograph && warm == [0.0] {
            for line in boundaries.iter().flatten() {
                let BoundaryKind::Flow { series, .. } = &line.kind else {
                    continue;
                };
                let flow = series.at(0.0);
                // An initially dry withdrawal can diverge after the first row. SWE-ELM
                // also books the withdrawn volume differently from HEC-RAS (ND-2).
                if flow < 0.0
                    && (equation == "SWE-ELM"
                        || !pool_wets_cells(&geometry.areas[0].mesh, initial_elevations[0]))
                {
                    return Err(format!(
                        "{}: an initial withdrawal with area precipitation requires diffusion wave and an initial pool",
                        precipitation_hydrograph::OUT_OF_SCOPE
                    ));
                }
                unramped_area_flow |= flow != 0.0;
            }
            if unramped_area_flow
                && (connection_warmup_steps > 0 || prior.is_some() || restart.is_some())
            {
                return Err(format!(
                    "{}: zero-ramp imposed flow with area precipitation requires a fresh start without warm-up steps",
                    precipitation_hydrograph::OUT_OF_SCOPE
                ));
            }
            if unramped_area_flow && equation == "SWE-ELM" {
                initial_elevations = area_initial_elevations(bundle, geometry.areas.len())?;
            }
        }
        let native_courant = NativeCourantControls::read(h)?;
        if n > 1 && mesh_links.is_empty() && !coupled && native_courant.is_some() {
            return Err("independent areas require fixed steps".into());
        }
        // Both clocks sample area rain at step end, with different rate rounding.
        let mut area_records = Vec::new();
        let mut precipitation = if let Some(records) = area_rain {
            area_records.resize_with(n, || None);
            for record in records {
                let i = geometry
                    .areas
                    .iter()
                    .position(|a| a.name == record.area)
                    .ok_or_else(|| format!("unknown precipitation area {:?}", record.area))?;
                area_records[i] = Some(if native_courant.is_some() {
                    GriddedRain::read_area_hydrograph_constant_rate(record, &geometry, start)?
                } else {
                    GriddedRain::read_area_hydrograph(record, &geometry, start)?
                });
            }
            // Single-mesh callers (including SWE-ELM) use the original one-stencil product.
            if n == 1 {
                area_records.pop().flatten()
            } else {
                None
            }
        } else {
            GriddedRain::read_bundle(bundle, &geometry, start)?
        };
        for rain in precipitation
            .iter_mut()
            .chain(area_records.iter_mut().flatten())
        {
            rain.scale_depths(crate::precipitation::RainScale::current());
        }
        let precipitation_group = crate::precipitation::has_active_group(h)?;
        let ruleset = bundle.summary.ruleset.unwrap_or(RuleSet::Hecras70);
        let infiltration = geometry
            .areas
            .iter()
            .map(|area| {
                if precipitation.is_none() {
                    return Ok(None);
                }
                // Curve numbers and impervious fractions require exact geometry.
                bundle
                    .shared_geometry(&format!("2d.infiltration/{}", area.name), || {
                        let cells = area.mesh.physical_cell_count;
                        InfiltrationLoss::read(h, &area.name, cells, bundle.summary.written_by)
                            .map(|layer| layer.map(Arc::new))
                    })
                    .map(|layer| Option::clone(&layer))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let evapotranspiration = Evapotranspiration::read(h)?;
        // The fixed-step diffusion-wave driver alone takes the sink; the precheck refuses the
        // other forms first, with their reasons.
        if evapotranspiration.is_some()
            && (precipitation.is_none()
                || area_hydrograph
                || native_courant.is_some()
                || restart.is_some()
                || connection_warmup_steps > 0
                || equation != "Diffusion Wave"
                || infiltration
                    .iter()
                    .flatten()
                    .any(|layer| !layer.is_deficit_constant() || layer.has_impervious()))
        {
            return Err("evapotranspiration outside the graded diffusion-wave form".into());
        }
        // Courant stepping and the curve-number loss compose with the record; the precheck
        // admits the loss layer and the Courant switch behind their own opt-ins. Structures
        // compose only as same-mesh connections, under that form's own opt-in.
        if area_hydrograph {
            let structures = crate::route::rows(bundle, "Geometry/Structures/Attributes")?;
            let same_mesh_only =
                inputs.same_mesh_connections && structures == same_mesh_links.len() as u64;
            if precipitation_group
                || (structures != 0 && !same_mesh_only)
                || crate::route::rows(bundle, "Geometry/Storage Areas/Attributes")? != 0
            {
                return Err(format!(
                    "{}: precipitation hydrograph requires a plan without global precipitation, storage areas or structures other than opted-in same-mesh connections",
                    precipitation_hydrograph::OUT_OF_SCOPE
                ));
            }
        }
        let end = parse_datetime(&bundle.summary.plan.simulation_end)?;
        let output_seconds = parse_interval(&bundle.summary.plan.output_interval)?;
        let base_step = StepInterval::parse(&bundle.summary.plan.computation_interval)?;
        let base_step_seconds = base_step.seconds();
        if let Some(saved) = &restart {
            let mut infiltrated = false;
            for area in &geometry.areas {
                infiltrated |= h.exists(&format!(
                    "Geometry/2D Flow Areas/{}/Infiltration",
                    area.name
                ))?;
            }
            if let Some(reason) = restart_loss_mismatch(saved.loss.is_some(), infiltrated) {
                return Err(format!("ic.restart_file: {reason}"));
            }
            // The saved curve-number state is restored on a fixed step without percent
            // impervious, the form graded against native restarts; any other layer refuses.
            let unqualified_loss = (native_courant.is_some() && infiltrated)
                || infiltration.iter().flatten().any(|layer| {
                    layer.is_deficit_constant() || layer.is_green_ampt() || layer.has_impervious()
                });
            if let Some(reason) = restart_refusal(
                theta.first().copied() == Some(1.0),
                unqualified_loss,
                additional.any(),
            ) {
                return Err(format!("ic.restart_file: {reason}"));
            }
        }
        if restart.is_some() {
            // Checked here as well as when the run starts so that `capabilities` refuses
            // exactly what `solve` refuses.
            let window = end - start;
            if window < 0 || !base_step.divides(window) {
                return Err(
                    "ic.restart_file: restart window must end on a fixed computation step".into(),
                );
            }
            // A Courant-stepped run ends each base output interval on a step; a window that
            // ends between them is not graded.
            if native_courant.is_some() && window % output_seconds != 0 {
                return Err(
                    "ic.restart_file: a Courant-stepped restart window must be a whole number of \
                     base output intervals"
                        .into(),
                );
            }
        }
        let shallow_water = matches!(equation, crate::swe_elm::SWE_ELM | crate::swe_elm::SWE_LIA);
        let mut controls = Vec::with_capacity(n);
        for area in &geometry.areas {
            let i = names
                .iter()
                .position(|name| name == &area.name)
                .ok_or_else(|| format!("{PLAN}: missing controls for {:?}", area.name))?;
            if additional.face_eddy_viscosity && turbulence[i] != "None" {
                return Err(format!(
                    "{PLAN}: Face Eddy Viscosity is written only for turbulence formulation None, \
                     not {:?} (area {:?})",
                    turbulence[i], area.name
                ));
            }
            let turbulence_inactive = match turbulence[i].as_str() {
                "None" => true,
                // Zero coefficients mix nothing (138k-cell plan, 7.0.2, both equation sets).
                "Non-Conservative" => {
                    areas.floats("2D Longitudinal Mixing Coefficient")?[i] == 0.0
                        && areas.floats("2D Transverse Mixing Coefficient")?[i] == 0.0
                        && areas.floats("2D Smagorinsky Mixing Coefficient")?[i] == 0.0
                }
                _ => false,
            };
            if methods[i] != equation
                || !(solvers[i].eq_ignore_ascii_case("PARDISO")
                    || solvers[i].eq_ignore_ascii_case("PARDISO (Direct)"))
                || !turbulence_inactive
                // p4a admits zero time slices (BaldEagle p18); the shallow-water sets keep their
                // qualified one.
                || !if shallow_water {
                    slices[i] == 1
                } else {
                    (0..=1).contains(&slices[i])
                }
                || !accepts_warmup_theta(
                    theta[i],
                    warm_theta[i],
                    warm[i],
                    plan_warmup_count,
                    coupled || direct,
                )
                || (pool_connection
                    .as_ref()
                    .is_some_and(|conn| geometry.areas[conn.area].name == area.name)
                    && theta[i] != 1.0)
                || !(0.0..=1.0).contains(&ramp[i])
                || !warm[i].is_finite()
                || warm[i] < 0.0
                || iterations[i] <= 0
                || (!inputs.advanced_convergence && advanced.is_some_and(|flags| flags[i] != 0))
            {
                return Err(format!(
                    "unsupported controls for {:?}: method {:?}, solver {:?}, turbulence {:?}, slices {}",
                    area.name, methods[i], solvers[i], turbulence[i], slices[i]
                ));
            }
            controls.push(AreaControls {
                step: StepControls {
                    seconds: base_step_seconds,
                    theta: step_theta(equation, theta[i]),
                    stage_tolerance: stage_tol[i],
                    volume_tolerance: volume_tol[i],
                    max_iterations: iterations[i] as usize,
                    native_iteration_cap: false,
                    native_partial_structure_seeds: false,
                },
                warm_theta: step_theta(equation, warm_theta[i]),
                warm_seconds: (warm[i] * 3600.0).round() as i64,
                warm_step_seconds: match warm_step_seconds {
                    Some(dt) => warm_step_setting(dt, base_step_seconds),
                    None if warm[i] == 0.0
                        || pool_connection.is_some()
                        || !mesh_links.is_empty()
                        || !same_mesh_links.is_empty()
                        || stored_zero_warm_step(parameters)
                        || bridge_trial =>
                    {
                        base_step_seconds
                    }
                    None => return Err(format!("{PLAN}: invalid warmup time step")),
                },
                ramp_fraction: ramp[i],
            });
        }
        // Graded on fixed steps of 0.1 s to 0.5 s without connections (`docs/known-gaps.md`).
        if base_step.whole_seconds().is_none()
            && (native_courant.is_some()
                || coupled
                || direct
                || restart.is_some()
                || write_warmup
                || bridge_trial
                || pool_connection.is_some()
                || !mesh_links.is_empty()
                || !same_mesh_links.is_empty())
        {
            return Err(format!(
                "plan.fractional_step: a {base_step} s computation interval is supported on \
                 fixed-step 2D-only plans without connections, bridges, a restart start or \
                 warm-up rows"
            ));
        }
        if !base_step.divides(output_seconds) {
            return Err("base step must divide the output interval".into());
        }
        // HEC-RAS 7.0.2 runs on to a whole base step there (6 h 45 min at 2 min: 6 h 46 min).
        if native_courant.is_some() && !base_step.divides(end - start) {
            return Err("a Courant-stepped window must be a whole number of base steps".into());
        }
        // Coupled routes handle their own region series.
        let calibration = if coupled {
            None
        } else {
            regions::CalibrationRegions::read(bundle, &geometry)?
        };
        let point_levels = if point_data {
            geometry
                .areas
                .iter()
                .map(|area| area_point_levels(h, &area.name, area.mesh.physical_cell_count))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        // No native result covers the first row of an internal line after a restart or a prior
        // water surface.
        if internal_lines.iter().any(|lines| !lines.is_empty())
            && (restart.is_some() || prior.is_some())
        {
            return Err(format!(
                "{}: internal boundary-condition lines with a restart or prior water-surface \
                 start are not implemented",
                boundary::INTERNAL_LINE_KEY
            ));
        }
        let model = Self {
            geometry,
            additional,
            cell_velocity_omitted,
            gravity: plan_gravity(parameters),
            precipitation,
            area_records,
            // An area-wide record is precipitation too for the line-stage rule.
            precipitation_group: precipitation_group || area_hydrograph,
            unramped_area_flow,
            infiltration,
            evapotranspiration,
            pool_connection,
            mesh_links,
            same_mesh_links,
            bridges: Vec::new(),
            bridge_trial,
            #[cfg(feature = "gpu-amg")]
            device_areas: Default::default(),
            bridge_structure_cells: Vec::new(),
            initial_elevations,
            point_levels,
            restart,
            prior,
            restart_targets: Vec::new(),
            reference_locations: Vec::new(),
            connection_warmup_steps,
            plan_warmup_count: plan_warmup_count.unwrap_or(0),
            write_warmup,
            unverified_first_row: false,
            strict_volume: false,
            substep: None,
            hydraulic_threads: 1,
            native_courant,
            calibration,
            ruleset,
            corrections: Default::default(),
            rules: Default::default(),
            gate_flow_tolerance,
            redo_halvings: 0,
            boundaries,
            internal_lines,
            areas: controls,
            start,
            end,
            output_seconds,
            base_step,
        };
        // Checked while reading, so that `capabilities` refuses what `solve` would refuse.
        for i in 0..model.point_levels.len() {
            model.starting_stage(i)?;
        }
        Ok(model)
    }

    /// The product and stencil used by mesh i on either clock.
    fn rain_for_area(&self, i: usize) -> Option<(&GriddedRain, usize)> {
        if self.area_records.is_empty() {
            self.precipitation.as_ref().map(|rain| (rain, i))
        } else {
            self.area_records[i].as_ref().map(|rain| (rain, 0))
        }
    }

    /// Start the rain and the boundary series `seconds` later, over the initial water of the plan.
    /// For a probe ([`crate::step_stats::Probe`]): a run of such a model is not one of the plan.
    pub(crate) fn advance_forcing(&mut self, seconds: f64) {
        boundary::advance(&mut self.boundaries, &mut self.internal_lines, seconds);
        for rain in self
            .precipitation
            .iter_mut()
            .chain(self.area_records.iter_mut().flatten())
        {
            rain.advance(seconds);
        }
    }

    /// The starting water surface of area `i`: the boundary seed, raised to the area's authored
    /// pool level and then to its IC point levels.
    fn starting_stage(&self, i: usize) -> Result<Vec<f64>, String> {
        let mesh = &self.geometry.areas[i].mesh;
        if let Some(prior) = &self.prior {
            return Ok(prior.stage(mesh));
        }
        let mut stage = boundary::initial_stage(mesh, &self.boundaries[i]);
        if let Some(elevation) = self.initial_elevations[i] {
            // Cells below the authored pool level start at that level.
            for z in &mut stage {
                *z = z.max(f64::from(elevation));
            }
        }
        if let Some(levels) = self.point_levels.get(i) {
            apply_point_levels(mesh, &mut stage, levels)?;
        }
        Ok(stage)
    }

    /// Before any step the outlet has no discharge, even where a pool or a stage
    /// line has already flooded the area (Chippewa_2D p02, 6.6 and 7.0.2).
    fn still_dw_start(&self, i: usize) -> bool {
        use crate::forcing::InitialFaces;
        if self.unramped_area_flow {
            return true;
        }
        self.plan_warmup_count == 0
            && self.areas[i].warm_seconds == 0
            && matches!(self.initial_faces(i), InitialFaces::Pool(_) | InitialFaces::Dry)
            && self.boundaries[i].iter().any(|line| {
                matches!(&line.kind, BoundaryKind::Flow { series, .. } if series.at(0.0) >= 0.0)
            })
    }

    /// A stage boundary can wet cells even in the absence of an initial pool.
    pub(crate) fn unramped_area_pool(&self) -> bool {
        self.unramped_area_flow
            && pool_wets_cells(&self.geometry.areas[0].mesh, self.initial_elevations[0])
    }

    /// The SWE-ELM area rain start uses the same pool and boundary seed as diffusion wave.
    pub(crate) fn unramped_swe_stage(&self) -> Result<Option<Vec<f64>>, String> {
        self.unramped_area_flow
            .then(|| self.starting_stage(0))
            .transpose()
    }

    /// The authored pool for first-row flow reporting on a plain initial elevation start.
    /// Restart, prior-surface and point-level starts have their own cell stages.
    fn initial_faces(&self, i: usize) -> crate::forcing::InitialFaces {
        use crate::forcing::InitialFaces;
        if self.restart.is_some()
            || self.prior.is_some()
            || self
                .point_levels
                .get(i)
                .is_some_and(|levels| !levels.is_empty())
        {
            return InitialFaces::State;
        }
        match self.initial_elevations[i] {
            Some(level) => InitialFaces::Pool(level),
            None if self.boundaries[i].iter().any(|line| {
                matches!(
                    line.kind,
                    crate::boundary::BoundaryKind::Stage {
                        use_initial_stage: true,
                        ..
                    }
                )
            }) =>
            {
                InitialFaces::Dry
            }
            None => InitialFaces::State,
        }
    }

    /// Apply the opted-in diffusion-wave rules to every area's steps, warm-up included (see
    /// [`DwOptIns`]). The default turns none on.
    pub fn set_dw_opt_ins(&mut self, opt_ins: DwOptIns) {
        for area in &mut self.areas {
            area.step.native_iteration_cap = opt_ins.iteration_cap;
            area.step.native_partial_structure_seeds = opt_ins.partial_structure_seeds;
        }
    }

    /// Write the named additional outputs whatever the INTEGRATION switch says. For oracle tests
    /// only: no route or driver calls it, so the switch decides every real run.
    #[must_use]
    pub fn with_additional_outputs(
        mut self,
        additional: crate::additional_outputs::AdditionalOutputs,
    ) -> Self {
        self.additional = additional;
        self
    }

    /// Run the fixed-step driver. A plan with native Courant-controlled stepping
    /// (`native_courant` set) is not stepped by this driver; use `run_native_courant`, as the
    /// route does.
    pub fn run(&self, make_solver: fn() -> Box<dyn LinearSolver>) -> Result<Output, String> {
        self.run_with(make_solver, RunOptions::default())
    }

    /// The computation interval on the routes that take whole seconds only; the reader refuses a
    /// fraction there.
    pub fn base_step_seconds(&self) -> i64 {
        self.base_step
            .whole_seconds()
            .expect("the reader admits a fractional step on fixed-step 2D-only plans")
    }

    /// Run the fixed-step driver with test hooks: a rainfall callback and the prototype Courant
    /// subdivision (`RunOptions::courant`), which is not native Courant stepping. Native
    /// Courant-controlled plans need `run_native_courant`.
    pub fn run_with(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
        options: RunOptions<'_>,
    ) -> Result<Output, String> {
        self.run_with_hydrograph(make_solver, options, None, None)
    }

    /// Run the fixed-step driver and retain computation diagnostics at a DSS stride.
    pub fn run_fixed_step_outputs(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
        hydrograph_seconds: i64,
    ) -> Result<Output, String> {
        self.run_fixed_step_outputs_with_threads(make_solver, hydrograph_seconds, 1)
    }

    /// Run fixed-step output with the requested number of hydraulic face workers.
    /// The correction solver retains its own parity configuration.
    pub fn run_fixed_step_outputs_with_threads(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
        hydrograph_seconds: i64,
        threads: usize,
    ) -> Result<Output, String> {
        if self.native_courant.is_some() {
            return Err("fixed-step output requires a fixed computation clock".into());
        }
        if self.pool_connection.is_some() && self.precipitation.is_some() {
            return Err("coupled fixed-step precipitation output is unsupported".into());
        }
        if hydrograph_seconds <= 0 || !self.base_step.divides(hydrograph_seconds) {
            return Err("DSS hydrograph interval must fall on the computation grid".into());
        }
        let workers = worker_pool(threads)?;
        self.run_with_hydrograph(
            make_solver,
            RunOptions::default(),
            Some(hydrograph_seconds),
            workers,
        )
    }

    fn run_with_hydrograph(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
        options: RunOptions<'_>,
        hydrograph_seconds: Option<i64>,
        workers: Option<Arc<rayon::ThreadPool>>,
    ) -> Result<Output, String> {
        // The loop counts in ticks of the computation interval's clock, seconds for a whole one.
        if self.substep.is_some() {
            self.check_substep()?;
            if options.courant.is_some() || options.rainfall.is_some() {
                return Err("local refinement requires the fixed plan clock and plan rain".into());
            }
        }
        let clock = self.base_step;
        let hydrograph_due =
            |time| hydrograph_seconds.is_some_and(|interval| time % clock.ticks_in(interval) == 0);
        // Native Courant stepping runs on its own clock (`run_native_courant`).
        if self.native_courant.is_some() && options.courant.is_none() {
            return Err("native Courant stepping requires the adaptive run".into());
        }
        // A rejected trial would advance a connection's breach twice.
        if options.courant.is_some() && self.has_breach() {
            return Err("a breach requires a fixed computation step".into());
        }
        let base = clock.ticks();
        let duration = self.end - self.start;
        let whole_window = duration >= 0 && clock.divides(duration);
        if self.restart.is_some() && !whole_window {
            return Err("restart window must end on a fixed computation step".into());
        }
        let base_end = if whole_window {
            last_base_row(self.start, self.end, self.output_seconds)
        } else {
            self.end
        };
        let times = axis(self.start, base_end, self.output_seconds)?;
        let minimum = match options.courant {
            Some(control) => control.minimum_step(base)?,
            None => base,
        };
        let mut connection = self.pool_connection.as_ref().map(PoolConnection::start);
        let connection_area = self.pool_connection.as_ref().map(|m| m.area);
        let mut runs = Vec::with_capacity(self.geometry.areas.len());
        for i in 0..self.geometry.areas.len() {
            runs.push(self.start_area(
                i,
                times.len(),
                make_solver(),
                hydrograph_seconds.is_some(),
                workers.clone(),
                connection.as_mut().filter(|_| connection_area == Some(i)),
            )?);
        }
        let mut connections = ConnectionStepper::new(self, connection, &runs, times.len());
        connections.warm_up(
            &mut runs,
            options.courant.is_some(),
            hydrograph_seconds.is_some(),
        )?;
        for run in &mut runs {
            run.start_balance()?;
        }
        let warmup = warmup_rows::WarmupRows::collect(
            runs.iter_mut().map(|run| run.warmup.take()),
            connections.take_warmup_links(),
        );
        let mut region_run = match &self.calibration {
            Some(_) if options.courant.is_some() => {
                return Err(
                    "calibration-region output of this driver covers fixed-step 2D-only plans \
                     (native Courant stepping writes them on its own driver)"
                        .into(),
                );
            }
            Some(geometry) => Some(regions::RegionRun::new(geometry, &mut runs)),
            None => None,
        };
        let mut refinement = self.substep.map(dw_substep::Refiner::new);
        if refinement.is_some() {
            runs[0].output.substep = Some(Default::default());
            if runs[0].output.summary.is_none() {
                runs[0].volume.initial_storage = runs[0].storage();
            }
        }
        let mut time = 0;
        // Native's fixed-step clock in hours (the rain interpolation time).
        let mut rain_hours = 0.0_f64;
        let mut day_clock = restart_output::DayClock::new(self.start);
        let mut proposed = base;
        let mut accepted_step = base;
        // The prototype Courant driver retries steps by its own rule.
        let redo_halvings = if options.courant.is_some() {
            0
        } else {
            self.redo_halvings
        };
        for run in &mut runs {
            run.redoes = redo_halvings > 0;
        }
        let mut step_seconds = Vec::with_capacity(times.len());
        let mut computation_times = vec![self.start];
        connections.begin(&runs, hydrograph_seconds.is_some())?;
        let mut progress = Progress::start(duration)?;
        // The window may end between output intervals; the tail advances to the end.
        let tail = (base_end < self.end).then_some(self.end);
        for output_time in times.iter().copied().chain(tail) {
            let base_output = output_time <= base_end;
            let target = clock.ticks_in(output_time - self.start);
            while time < target {
                let mut step = proposed.min(target - time);
                // The prototype Courant driver may reject a trial and retry a shorter step. The
                // rain interpolation objects advance on every trial, so a retry restarts from
                // the last accepted step's state (the loss model already does). Native Courant
                // stepping (`run_native_courant`) never retries a step.
                let rain_snapshot: Option<Vec<RainState>> = options
                    .courant
                    .filter(|_| {
                        options.rainfall.is_none()
                            && (self.precipitation.is_some() || !self.area_records.is_empty())
                    })
                    .map(|_| {
                        runs.iter()
                            .filter_map(|run| run.rain.as_ref().map(|r| r.state.clone()))
                            .collect()
                    });
                let mut pieces = Pieces::new(redo_halvings);
                loop {
                    let next = time + step;
                    let span = pieces.span(clock.at(time), clock.at(next), clock.at(step));
                    let start = pieces
                        .may_split()
                        .then(|| runs.iter().map(AreaRun::before_step).collect::<Vec<_>>());
                    let rain_cursor = refinement
                        .as_ref()
                        .and_then(|_| runs[0].rain.as_ref())
                        .map(|rain| rain.state.cursor());
                    let mut maximum_courant: f64 = 0.0;
                    let connection_flows = connections.trial(&runs, span.end, span.seconds)?;
                    let mut accepted_states = Vec::with_capacity(runs.len());
                    for (i, area) in runs.iter_mut().enumerate() {
                        if let Some(rainfall) = options.rainfall {
                            area.sources.fill(0.0);
                            rainfall(i, span.start + span.seconds * 0.5, &mut area.sources)?;
                        } else if let Some((rain, stencil)) = self.rain_for_area(i) {
                            area.rain_sources(
                                rain,
                                stencil,
                                rain_hours,
                                rain_hours + span.seconds / 3600.0,
                                span.seconds,
                            )?;
                        }
                        if options.rainfall.is_some() || area.rain.is_some() {
                            for (rate, cell) in
                                area.sources.iter_mut().zip(&area.geometry.mesh.cells)
                            {
                                // Evapotranspiration takes water out of a cell.
                                let drying = area.evapotranspiration.is_some();
                                if !rate.is_finite() || (*rate < 0.0 && !drying) {
                                    return Err(
                                        "rainfall requires finite nonnegative rates in ft/s".into(),
                                    );
                                }
                                *rate *= f64::from(cell.surface_area);
                            }
                        }
                        let flows = connection_flows.face_flows(i);
                        let state = area.advance(span.end, span.seconds, None, flows)?;
                        if options.courant.is_some() {
                            maximum_courant = maximum_courant.max(
                                area.forcing
                                    .maximum_courant(clock.at(step), &state.discharge),
                            );
                        }
                        accepted_states.push(state);
                    }
                    if let Some(courant) = options.courant {
                        if maximum_courant > courant.maximum && step > minimum {
                            step /= 2;
                            if let Some(snapshot) = &rain_snapshot {
                                let states = runs.iter_mut().filter_map(|run| run.rain.as_mut());
                                for (depths, state) in states.zip(snapshot) {
                                    depths.state.clone_from(state);
                                }
                            }
                            continue;
                        }
                        proposed = if maximum_courant < courant.minimum
                            && step < base
                            && next % (2 * step) == 0
                        {
                            2 * step
                        } else {
                            step
                        };
                    }
                    let settled =
                        pieces.settles(runs.iter().all(|run| run.diagnostics().status >= 0));
                    if let Some(start) = start.filter(|_| !settled) {
                        pieces.split();
                        for (run, start) in runs.iter_mut().zip(start) {
                            run.redo_step(start)?;
                        }
                        continue;
                    }
                    // A rejected coarse attempt must not update slope history,
                    // book transfers or replace the normal retry decision.
                    let refined = if let Some(refiner) = &mut refinement {
                        refiner.refine(
                            self,
                            &mut runs[0],
                            &mut accepted_states[0],
                            span,
                            [rain_hours, rain_hours + span.seconds / 3600.0],
                            rain_cursor.as_ref(),
                        )?
                    } else {
                        false
                    };
                    connections.accept(
                        &mut runs,
                        &accepted_states,
                        connection_flows,
                        span.end,
                        span.seconds,
                    );
                    let p_accept = crate::prof::phase("model.accept");
                    for (run, state) in runs.iter_mut().zip(accepted_states) {
                        if !refined
                            && (run.output.summary.is_some()
                                || run.balance.is_some()
                                || run.output.substep.is_some())
                        {
                            run.accept_coarse_volume(&state, span.end, span.seconds);
                        }
                        if run.restart_loss
                            || run.same_mesh.iter().any(|link| link.keeps_step_start())
                        {
                            run.step_start_stage.clone_from(&run.state.stage);
                        }
                        run.replace_state(state);
                        run.last_step_seconds = span.seconds;
                        if let Some(depths) = &mut run.rain {
                            for (total, step) in depths.total.iter_mut().zip(&depths.step) {
                                *total += step;
                            }
                        }
                        if let Some(depths) = &mut run.evapotranspiration {
                            for (total, step) in depths.total.iter_mut().zip(&depths.step) {
                                *total += step;
                            }
                        }
                        if options.rainfall.is_none()
                            && let Some(loss) = &mut run.loss
                        {
                            loss.accept_trial();
                        }
                        run.forcing.accept_flow_stages();
                        let diagnostic = run.diagnostics();
                        pieces.record(&mut run.output, diagnostic);
                        run.record_summary_seconds(span.end, refined);
                        run.balance_step(span.end)?;
                    }
                    drop(p_accept);
                    connections.accepted(&runs, span.end)?;
                    if !pieces.first() {
                        connections.join_last_rows();
                    }
                    rain_hours += span.seconds / 3600.0;
                    if let Some(regions) = &mut region_run {
                        regions.step_or_refined(
                            &runs,
                            span.seconds / 3600.0,
                            refinement.as_mut().and_then(|r| r.perimeter.take()),
                        );
                    }
                    if !pieces.accept(settled || refined) {
                        continue;
                    }
                    time = next;
                    for run in &mut runs {
                        pieces.finish(&mut run.output, clock.at(step), clock.at(time) / 3600.0);
                    }
                    day_clock.advance(clock.at(step) / 3600.0);
                    computation_times.push(clock.instant(self.start, time));
                    accepted_step = step;
                    progress.step(clock.at(time) / 3600.0, clock.at(step))?;
                    // The prototype Courant driver does not record the native clock: its
                    // checkpoints are missing and the write refuses.
                    if options.courant.is_none()
                        && self
                            .restart_targets
                            .iter()
                            .any(|target| clock.ticks_in(target.elapsed_seconds) == time)
                    {
                        // A fixed-step file records the base step after the save, at the
                        // window's end as well.
                        let run = &mut runs[0];
                        let checkpoint = run.checkpoint(restart_output::CheckpointClock {
                            elapsed_hours: rain_hours,
                            following_hours: rain_hours + clock.at(base) / 3600.0,
                            clock_hours: day_clock.hours(),
                        });
                        run.output.restart_checkpoints.push(checkpoint);
                    }
                    if time < target && hydrograph_due(time) {
                        for run in &mut runs {
                            run.record(false, true)?;
                            run.hand_on()?;
                        }
                        if let Some(regions) = &mut region_run {
                            regions.write(1, rain_hours, &runs);
                        }
                    }
                    break;
                }
            }
            let _p = crate::prof::phase("model.record");
            for run in &mut runs {
                run.record(base_output, hydrograph_due(time))?;
                run.hand_on()?;
            }
            if !base_output {
                break;
            }
            if let Some(regions) = &mut region_run {
                regions.write(0, rain_hours, &runs);
                if hydrograph_due(time) {
                    regions.write(1, rain_hours, &runs);
                }
            }
            step_seconds.push(clock.at(accepted_step) as f32);
            connections.record_output();
        }
        progress.finish()?;
        let connection_steps = connections.finish(&runs);
        Ok(Output {
            areas: runs
                .into_iter()
                .map(|mut a| {
                    a.report_balance();
                    let summaries = a.output.summary.is_some();
                    if summaries || a.output.substep.is_some() {
                        a.finish_volume(summaries);
                    }
                    if summaries {
                        a.output.split_volume = [
                            a.volume.flux_in,
                            a.volume.flux_out,
                            a.volume.internal_inflow,
                            a.volume.internal_outflow,
                        ]
                        .map(|v| (v / VolumeTally::FT3_PER_ACRE_FOOT) as f32);
                        a.output.external_volume = [
                            a.volume.initial_storage,
                            a.storage(),
                            a.volume.flux_in,
                            a.volume.flux_out,
                        ];
                    }
                    a.output
                })
                .collect(),
            times,
            computation_times,
            step_seconds,
            storage_connection: connection_steps.storage_connection,
            mesh_links: connection_steps.mesh_links,
            mesh_link_steps: connection_steps.mesh_link_steps,
            same_mesh_steps: connection_steps.same_mesh_steps,
            pool_results: connection_steps.pool_results,
            calibration_regions: region_run.map(regions::RegionRun::finish),
            warmup,
        })
    }

    fn start_area(
        &self,
        i: usize,
        rows: usize,
        solver: Box<dyn LinearSolver>,
        summaries: bool,
        workers: Option<Arc<rayon::ThreadPool>>,
        pool: Option<&mut PoolRun<'_>>,
    ) -> Result<AreaRun<'_>, String> {
        let warm_step = self.areas[i].warm_step_seconds;
        self.start_area_with_warm_step(i, rows, solver, summaries, workers, pool, warm_step)
    }

    /// Start an area with an explicit warmup step (Courant stepping caps it at the starting
    /// step).
    #[allow(clippy::too_many_arguments)]
    fn start_area_with_warm_step(
        &self,
        i: usize,
        rows: usize,
        solver: Box<dyn LinearSolver>,
        summaries: bool,
        workers: Option<Arc<rayon::ThreadPool>>,
        pool: Option<&mut PoolRun<'_>>,
        warm_step_seconds: f64,
    ) -> Result<AreaRun<'_>, String> {
        self.start_area_with_initial_fd_stage(
            i,
            rows,
            solver,
            summaries,
            workers,
            pool,
            warm_step_seconds,
            None,
        )
    }

    /// Apply the initial FD end stage as perimeter forcing during the area warmup.
    #[allow(clippy::too_many_arguments)]
    fn start_area_with_initial_fd_stage<'a>(
        &'a self,
        i: usize,
        rows: usize,
        solver: Box<dyn LinearSolver>,
        summaries: bool,
        workers: Option<Arc<rayon::ThreadPool>>,
        pool: Option<&mut PoolRun<'_>>,
        warm_step_seconds: f64,
        initial_fd_stage: Option<MappedStage<'a>>,
    ) -> Result<AreaRun<'a>, String> {
        self.start_area_with_initial_fd(
            i,
            rows,
            solver,
            summaries,
            workers,
            pool,
            warm_step_seconds,
            initial_fd_stage,
            None,
        )
    }

    /// Deliver the initial FD reach-end flow through mapped perimeter faces during the area
    /// warmup (a reach drained into the area).
    #[allow(clippy::too_many_arguments)]
    fn start_area_with_initial_fd_flow<'a>(
        &'a self,
        i: usize,
        rows: usize,
        solver: Box<dyn LinearSolver>,
        summaries: bool,
        workers: Option<Arc<rayon::ThreadPool>>,
        warm_step_seconds: f64,
        initial_fd_flow: crate::forcing::MappedFlow<'a>,
    ) -> Result<AreaRun<'a>, String> {
        self.start_area_with_initial_fd(
            i,
            rows,
            solver,
            summaries,
            workers,
            None,
            warm_step_seconds,
            None,
            Some(initial_fd_flow),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start_area_with_initial_fd<'a>(
        &'a self,
        i: usize,
        rows: usize,
        solver: Box<dyn LinearSolver>,
        summaries: bool,
        workers: Option<Arc<rayon::ThreadPool>>,
        mut pool: Option<&mut PoolRun<'_>>,
        warm_step_seconds: f64,
        initial_fd_stage: Option<MappedStage<'a>>,
        initial_fd_flow: Option<crate::forcing::MappedFlow<'a>>,
    ) -> Result<AreaRun<'a>, String> {
        let area = &self.geometry.areas[i];
        let mesh = &area.mesh;
        let setup = &self.areas[i];
        let bc = &self.boundaries[i];
        let restart = self.restart.as_ref();
        let stage = match restart {
            Some(state) => state.stage[..mesh.physical_cell_count].to_vec(),
            None => self.starting_stage(i)?,
        };
        let reference = self
            .reference_locations
            .get(i)
            .filter(|area| !area.is_empty());
        let mut output = AreaOutput::new(mesh, bc, rows, summaries);
        let warmup = self.warmup_recorder(i, &mut output);
        let internal = self.internal_lines.get(i).map_or(&[][..], Vec::as_slice);
        output
            .boundaries
            .extend(internal.iter().map(internal_series));
        output.reference = reference.map(|locations| {
            let start = self.reference_start(self.initial_elevations[i]);
            reference_output::Samples::new(locations, mesh, start)
        });
        let mut run = AreaRun {
            geometry: area,
            warmup,
            restart,
            reference,
            last_step_seconds: setup.step.seconds,
            warm_steps: 0,
            area_warm_steps: 0,
            controls: setup.step,
            warm_theta: setup.warm_theta,
            run_theta: setup.step.theta,
            redoes: false,
            engine: DiffusionWave::new(area, solver)?,
            #[cfg(feature = "gpu-amg")]
            device: None,
            forcing: FaceForcing::new(area, bc)?.with_theta(setup.step.theta),
            bridges: (!self.bridges.is_empty())
                .then(|| crate::bridge::DwBridges::new(&self.bridges, self.ruleset)),
            state: Step {
                stage,
                // The native initial result has zero face velocities on a restart.
                discharge: vec![0.0; mesh.faces.len()],
                iterations: 0,
                maximum_volume_residual: 0.0,
            },
            output,
            additional: self.additional,
            gravity: self.gravity,
            cell_velocity_input: Default::default(),
            precipitation_flag: self.precipitation_group
                && (self.area_records.is_empty() || self.rain_for_area(i).is_some()),
            loss: self.infiltration[i]
                .as_ref()
                .map(|layer| {
                    let mut loss = layer.state();
                    // A restart continues the saved storm: the loss state it carries replaces
                    // the dry start (the plan's layer and the file were matched when read).
                    if let Some(saved) = restart.and_then(|state| state.loss.as_ref()) {
                        loss.restore_curve_number(saved)?;
                    }
                    Ok::<_, String>(loss)
                })
                .transpose()?,
            rain: self.rain_for_area(i).map(|(rain, stencil)| RainDepths {
                source: (rain, stencil),
                step: vec![0.0; mesh.physical_cell_count],
                total: vec![0.0; mesh.physical_cell_count],
                state: rain.state(stencil),
            }),
            evapotranspiration: self.evapotranspiration.map(|potential| DryingDepths {
                potential,
                step: vec![0.0; mesh.physical_cell_count],
                total: vec![0.0; mesh.physical_cell_count],
                soil: vec![0.0; mesh.physical_cell_count],
            }),
            velocity_envelope_started: vec![false; if summaries { mesh.faces.len() } else { 0 }],
            volume: VolumeTally {
                rain_area: self.rain_for_area(i).map(|_| {
                    mesh.cells[..mesh.physical_cell_count]
                        .iter()
                        .map(|cell| f64::from(cell.surface_area))
                        .sum()
                }),
                book_withdrawals: self.corrections.bc_withdrawal_volume,
                cell_order_rain: self.rules.rain_sum_order,
                ..VolumeTally::default()
            },
            balance: None,
            sources: vec![0.0; mesh.physical_cell_count],
            boundary_flows_at_start: !self.mesh_links.is_empty()
                || self.write_warmup
                || (self.pool_connection.is_none() && self.connection_warmup_steps > 0),
            // A prior-water-surface start reports the unramped start value on its first row
            // (Chippewa_2D p02, Prior WS, 7.0.2).
            start_row: if self.prior.is_some() {
                StartRow::prior_start()
            } else {
                StartRow::of_run(
                    self.plan_warmup_count,
                    setup.warm_seconds,
                    pool.is_some()
                        || self.connection_warmup_steps > 0
                        || self.bridge_trial
                        || !self.mesh_links.is_empty()
                        || self
                            .same_mesh_links
                            .iter()
                            .any(|link| link.layout.area == i),
                    self.unverified_first_row,
                )
            },
            same_mesh: self
                .same_mesh_links
                .iter()
                .filter(|link| link.layout.area == i)
                .collect(),
            storage_connected: pool.is_some(),
            breaches: self
                .same_mesh_links
                .iter()
                .filter(|link| link.layout.area == i)
                .map(|_| BreachState::default())
                .collect(),
            gate_stage: Vec::new(),
            gate_flow_tolerance: self.gate_flow_tolerance,
            gate_applied: Vec::new(),
            ramp_evaluated: Vec::new(),
            region_warmup: Vec::new(),
            same_mesh_fraction: 1.0,
            area_ramp: false,
            step_start_stage: Vec::new(),
            crest_point_stage: Vec::new(),
            restart_loss: self.infiltration[i].is_some() && !self.restart_targets.is_empty(),
            stepped: false,
            initial_faces: self.initial_faces(i),
            unramped_start: self.plan_warmup_count == 0 && setup.warm_seconds == 0,
            prior: self.prior.as_ref(),
            internal,
            line_flows: Vec::new(),
        };
        run.engine.set_rain_last(self.rules.rain_last);
        run.engine
            .set_strict_volume(crate::dw::strict_volume(self.strict_volume)?);
        run.engine
            .set_conserve_drying(self.corrections.drying_cell_mass);
        run.forcing
            .set_moved_volumes(self.corrections.drying_cell_mass);
        run.engine
            .set_empty_grid_ends_step(self.ruleset == RuleSet::Hecras66);
        if let Some(rain) = &mut run.rain {
            rain.state.use_two_lanes(self.rules.rain_sum_order);
        }
        run.forcing.set_mapped_stage(initial_fd_stage)?;
        run.forcing.set_mapped_flow(initial_fd_flow)?;
        if let Some(bridges) = &run.bridges {
            run.output.bridges = bridges.output_series(area);
        }
        let link_faces: Vec<usize> = self
            .mesh_links
            .iter()
            .flat_map(|link| [&link.connection.headwater, &link.connection.tailwater])
            .filter(|side| side.area == i)
            .flat_map(|side| side.faces.iter().copied())
            .collect();
        // Native evaluates the step-start active grid for every DW area. Besides the wet cells,
        // it seeds every external boundary-condition-line cell and the cells of connection faces:
        // the storage connection's faces, else the two-mesh link faces.
        let connection_faces = match pool.as_ref() {
            Some(pool) => pool.all_connection_faces(),
            None => &link_faces[..],
        };
        let mut seeds: Vec<_> = bc
            .iter()
            .flat_map(|line| line.faces.iter().map(|face| face.index))
            .chain(connection_faces.iter().copied())
            .chain(
                initial_fd_stage
                    .into_iter()
                    .flat_map(|stage| stage.faces.iter().copied()),
            )
            .chain(
                initial_fd_flow
                    .into_iter()
                    .flat_map(|flow| flow.faces.iter().copied()),
            )
            .filter_map(|face| mesh.boundary_cell(face).map(|(cell, _)| cell))
            .collect();
        seeds.sort_unstable();
        seeds.dedup();
        run.engine.set_active_boundary_cells(seeds);
        // Same-mesh connections that move water between cells themselves seed the cells beside
        // their faces at level 0.
        let mut structures: Vec<usize> = self
            .same_mesh_links
            .iter()
            .filter(|l| l.layout.area == i)
            .flat_map(SameMeshLink::active_grid_seeds)
            .chain(
                self.bridge_structure_cells
                    .iter()
                    .filter(|&&(area, _)| area == i)
                    .map(|&(_, cell)| cell),
            )
            .collect();
        structures.sort_unstable();
        structures.dedup();
        run.engine.set_active_structure_cells(structures);
        // A native restart reads the saved state and skips the area warm-up; so does a prior
        // water surface (HEC-RAS 7.0.2 reports it unchanged as the first row).
        let area_steps = if self.restart.is_some() || self.prior.is_some() {
            0
        } else {
            area_warmup_steps(setup.warm_seconds, warm_step_seconds)
        };
        let same_mesh_here = self.same_mesh_links.iter().any(|l| l.layout.area == i);
        // The bridge trial's connections are in its only area. Native follows the area warmup
        // with the combined warmup, reaching model start after the last combined step
        // (BaldEagle p05 bridges: 20 steps of 5 s, then a 499.99997 cfs inflow row 0). An area
        // without a connection takes them too (Chippewa_2D and the 138k-cell plan, 7.0.2); linked meshes take
        // them together (`ConnectionStepper::warm_up`).
        let combined = pool.is_some() || same_mesh_here || self.bridge_trial;
        let connection_steps = if combined || self.mesh_links.is_empty() {
            self.connection_warmup_steps
        } else {
            0
        };
        let steps = area_steps + connection_steps;
        run.engine.set_workers(workers.clone());
        run.forcing.set_workers(workers);
        run.forcing.omit_structure_pressure_faces(
            run.same_mesh
                .iter()
                .flat_map(|link| link.equation_pressure_faces()),
        );
        run.forcing.update(&run.state.stage, 0.0, 1.0)?;
        #[cfg(feature = "gpu-amg")]
        if self.device_areas.load(std::sync::atomic::Ordering::Relaxed) {
            run.device = Some(vram_dw::DeviceArea::new(
                area,
                &run.state.stage,
                &run.controls,
                self.redo_halvings > 0,
            )?);
            // The calibration regions read the interior conductance off the host forcing.
            if self.calibration.is_none() {
                run.forcing.leave_interior_terms();
            }
            // The workers sleep while the device steps. On a small mesh waking them takes longer
            // than the loops they share: BaldEagle p19's summary took twice its serial time.
            if area.mesh.physical_cell_count < DEVICE_AREA_THREADED_CELLS {
                run.forcing.set_workers(None);
            }
        }
        if steps == 0
            && let Some(pool) = &mut pool
        {
            pool.accepted = pool.initial_conditions(&run.state.stage)?;
        }
        let ramp_hours = ramp_hours(setup.warm_seconds, setup.ramp_fraction);
        let mut warm_regions = self
            .calibration
            .as_ref()
            .filter(|_| self.ruleset == RuleSet::Hecras66 && connection_steps > 0)
            .map(RegionRun::start);
        let first_warmup = crate::step_stats::first_warmup_step(area_steps, run.state.stage.len());
        // Without an area ramp, a standalone pool's Starting Differences span
        // the first combined warm-up step, before the first saved profile.
        // Chippewa_2D p02, 6.6 and 7.0.2: every prior velocity is +0.
        let pool_warmup = area_steps == 0
            && connection_steps > 0
            && !combined
            && self.mesh_links.is_empty()
            && matches!(run.initial_faces, crate::forcing::InitialFaces::Pool(_));
        if pool_warmup {
            run.record_starting_state(0, true);
            if let Some(summary) = &mut run.output.summary {
                summary.starting_velocity[0].fill(0.0);
            }
        }
        let warmup_guard = (first_warmup <= steps).then(crate::bench_window::enter_warmup);
        for step in first_warmup..=steps {
            run.last_step_seconds = warm_step_seconds;
            let weight = ramp_weight(step, warm_step_seconds, ramp_hours);
            if step == area_steps + 1 && run.warmup.is_some() {
                let start = pool
                    .as_ref()
                    .map(|pool| pool.start_sample(&run.state.stage))
                    .transpose()?;
                run.record_warmup_row(setup.warm_seconds, start)?;
            }
            let trial = pool
                .as_ref()
                .map(|pool| {
                    if step <= area_steps {
                        pool.initial_conditions(&run.state.stage)
                    } else {
                        pool.trial(
                            0.0,
                            warm_step_seconds,
                            &run.state.stage,
                            warmup_outflow_fraction(steps - step, connection_steps),
                        )
                    }
                })
                .transpose()?;
            let flows = trial
                .as_ref()
                .map_or(&[][..], |step| step.face_flows.as_slice());
            // The first output row is written after the last warmup step, so a connection
            // without a gate reports the stage that step started from (BaldEagle N1, 7.0.2).
            if run.same_mesh.iter().any(|link| link.keeps_step_start()) {
                run.step_start_stage.clone_from(&run.state.stage);
            }
            // An area-wide rain record also falls through the combined warm-up, at its first
            // period's rate, and a loss layer takes its part of it (138k-cell plan with a curve number of
            // 70, 7.0.2). Gridded rain does not (Sugar Creek with 20 steps: a dry first row).
            let warm_rain = self
                .rain_for_area(i)
                .and_then(|(rain, _)| rain.warmup_rate())
                .filter(|_| step > area_steps);
            if let Some(rate) = warm_rain {
                run.warm_rain(rate, warm_step_seconds)?;
            }
            // The combined warm-up brings a same-mesh connection in with the ramp of a storage
            // connection: the part of the gate's flow in the native warm-up rows of a derived
            // BaldEagle p03 is this fraction in each of its 20 steps.
            run.same_mesh_fraction = if step > area_steps {
                warmup_outflow_fraction(steps - step, connection_steps)
            } else {
                1.0
            };
            run.area_ramp = step <= area_steps;
            run.state = run.advance(0.0, warm_step_seconds, Some(weight), flows)?;
            if warm_rain.is_some() {
                run.sources.fill(0.0);
            }
            if let Some((pool, trial)) = pool.as_mut().zip(trial) {
                if step > area_steps {
                    run.forcing.record_connection_velocities(
                        pool.all_connection_faces().iter().copied(),
                        &run.state.discharge,
                        &trial.connection_areas,
                    );
                }
                pool.accepted = trial;
            }
            run.forcing.accept_flow_stages();
            if step > area_steps {
                run.book_warmup_volume(warm_step_seconds);
                if let Some(regions) = &mut warm_regions {
                    regions.step_area(i, &run, warm_step_seconds / 3600.0);
                }
            }
            if pool_warmup && step == 1 {
                run.record_starting_state(1, false);
            }
            if area_steps > 0
                && connection_steps > 0
                && (area_steps..=area_steps + 1).contains(&step)
            {
                run.record_starting_state(step - area_steps, true);
            }
            if step > area_steps && step < steps {
                let sample = pool.as_ref().map(|pool| pool.result_sample());
                run.record_warmup_row(setup.warm_seconds, sample)?;
            }
            if !self.mesh_links.is_empty() && step == area_steps && self.connection_warmup_steps > 0
            {
                run.record_starting_state(0, true);
            }
        }
        drop(warmup_guard);
        run.same_mesh_fraction = 1.0;
        run.area_ramp = false;
        run.warm_steps = steps;
        run.area_warm_steps = area_steps;
        if !run.stepped && self.still_dw_start(i) {
            run.forcing.prepare_unramped_area_flow();
        }
        run.region_warmup = warm_regions.map_or_else(Vec::new, |regions| regions.totals());
        if self.mesh_links.is_empty() {
            run.finish_start(summaries);
        }
        Ok(run)
    }
}

/// Refuse a plan whose breach records do not each stand on a connection of `breached` (structure
/// node and name), or whose HDF breach names do not bind to those connections.
fn check_breach_records(bundle: &Bundle, breached: &[(usize, &str)]) -> Result<(), String> {
    let sidecar =
        std::fs::read(&bundle.summary.boundary_sidecar.path).map_err(|e| e.to_string())?;
    let two_g = crate::plan_gravity::plan_two_g(&bundle.h5)?;
    let records = crate::breach::read(&String::from_utf8_lossy(&sidecar), two_g)?;
    if records.is_empty() {
        return Err("the plan asks for a breach without a breach record".into());
    }
    for record in &records {
        if !breached.iter().any(|&(node, _)| node == record.node) {
            return Err(format!(
                "the breach of structure node {} is not on a supported connection",
                record.node
            ));
        }
    }
    let names: Vec<&str> = breached.iter().map(|&(_, name)| name).collect();
    crate::breach::check_binding(bundle, &names)
}

/// Add an area's 2D bridge series. A plan without bridges writes none and skips the DSS profile
/// stride check, so its Instantaneous Profile interval need not be a multiple of the base output
/// interval (Chippewa p02: 10 min profiles, 30 min base output).
pub fn add_area_bridges(
    tree: &mut ResultsTree,
    bridges: &[fast_unsteady_results::twod::BridgeSeries],
    dss: &DssIntervals,
    output_seconds: i64,
) -> Result<(), String> {
    if bridges.is_empty() {
        return Ok(());
    }
    fast_unsteady_results::twod::add_2d_bridges(
        tree,
        bridges,
        bridge_profile_stride(dss, output_seconds)?,
    )
}

/// Base-output rows per DSS profile row, for the 2D bridge profile series.
pub fn bridge_profile_stride(dss: &DssIntervals, output_seconds: i64) -> Result<usize, String> {
    if output_seconds <= 0 || dss.profile_seconds % output_seconds != 0 {
        return Err("DSS profile interval is not a multiple of the base output interval".into());
    }
    usize::try_from(dss.profile_seconds / output_seconds).map_err(|e| e.to_string())
}

/// Per-cell IC point levels of one area, NaN where no point floods the cell. A nonzero
/// `IC Point Fixed` is refused (assumption: it changes the warm-up, which no route implements).
fn area_point_levels(h: &H5, area: &str, cells: usize) -> Result<Vec<f32>, String> {
    const INITIAL: &str = "Event Conditions/Unsteady/Initial Conditions";
    let fixed = format!("{INITIAL}/IC Point Fixed");
    if h.exists(&fixed)? && h.u8_array(&fixed)?.1.iter().any(|v| *v != 0) {
        return Err(format!(
            "{INITIAL_CONDITIONS_KEY}: a fixed IC point is not implemented"
        ));
    }
    let (_, mut levels) = h.f32_array(&format!("{INITIAL}/2D Flow Areas/{area}"))?;
    if levels.len() < cells {
        return Err(format!(
            "{INITIAL_CONDITIONS_KEY}: {area}: {} per-cell initial levels for {cells} cells",
            levels.len()
        ));
    }
    levels.truncate(cells);
    Ok(levels)
}

/// Raises each cell to its IC point level (assumed, ungraded: only the first output row
/// of a HEC-RAS 7.0.1 result has been compared). A level below what the area elevation or a stage
/// boundary already set is refused: which of the two HEC-RAS keeps is not established.
fn apply_point_levels(mesh: &Mesh, stage: &mut [f64], levels: &[f32]) -> Result<(), String> {
    for (cell, (z, &level)) in stage.iter_mut().zip(levels).enumerate() {
        if !level.is_finite() {
            continue;
        }
        let level = f64::from(level.max(mesh.cells[cell].minimum_elevation));
        if level < *z {
            return Err(format!(
                "{INITIAL_CONDITIONS_KEY}: the IC point level in cell {cell} is below the \
                 area's starting level"
            ));
        }
        *z = level;
    }
    Ok(())
}

/// The starting state of a `Prior WS` startup: the water surface per cell (ghost cells
/// included, `NaN` where the prior run had none) and the normal velocity per face, binary32 as
/// the preprocessor stores them from the prior result at its profile time.
#[derive(Debug, Clone)]
pub(crate) struct PriorState {
    pub water_surface: Vec<f32>,
    pub face_velocity: Vec<f32>,
    /// The area's authored initial elevation (`Initial Storage Elev`), if any. It does not set
    /// the start; the first output row reports the imposed-flow faces at it.
    pub initial_elevation: Option<f32>,
}

impl PriorState {
    fn read(h: &H5, area: &FlowArea) -> Result<Self, String> {
        let group = format!("{INITIAL}/2D Flow Areas/{}", area.name);
        let read = |name: &str, len: usize| -> Result<Vec<f32>, String> {
            let path = format!("{group}/{name}");
            let (shape, values) = h.f32_array(&path)?;
            if shape != [len as u64] {
                return Err(format!(
                    "{}: {path} has shape {shape:?}, expected [{len}]",
                    fast_unsteady_bundle::capability::PRIOR_WS_KEY
                ));
            }
            Ok(values)
        };
        let water_surface = read("Water Surface", area.mesh.cells.len())?;
        let face_velocity = read("Face Velocity", area.mesh.faces.len())?;
        // A prior run that left a cell without a value marks it NaN; any other non-finite
        // value is not a water surface. Face velocities are all finite.
        if water_surface.iter().any(|v| v.is_infinite())
            || face_velocity.iter().any(|v| !v.is_finite())
        {
            return Err(format!(
                "{}: {group} holds non-finite values",
                fast_unsteady_bundle::capability::PRIOR_WS_KEY
            ));
        }
        Ok(Self {
            water_surface,
            face_velocity,
            initial_elevation: None,
        })
    }

    /// The first output row's water surface of ghost cell `ghost` behind boundary face `face`:
    /// the prior value, raised to the face invert (HEC-RAS 7.0.2 Chippewa_2D p02, all 79 ghost
    /// cells; a `NaN` prior value reports the invert).
    pub(crate) fn first_row_ghost(&self, mesh: &Mesh, ghost: usize, face: usize) -> f32 {
        self.water_surface[ghost].max(mesh.faces[face].minimum_elevation)
    }

    /// The first output row's stage of imposed-flow face `face`: the face invert, raised to
    /// the area's initial elevation (the same 7.0.2 result).
    pub(crate) fn first_row_flow_face(&self, mesh: &Mesh, face: usize) -> f32 {
        let invert = mesh.faces[face].minimum_elevation;
        self.initial_elevation
            .map_or(invert, |level| invert.max(level))
    }

    /// The starting water surface of the physical cells: the prior value, raised to the cell's
    /// minimum elevation (HEC-RAS 7.0.2 starts a cell whose prior value lies below it, or is
    /// `NaN`, dry at that elevation).
    pub(crate) fn stage(&self, mesh: &Mesh) -> Vec<f64> {
        mesh.cells[..mesh.physical_cell_count]
            .iter()
            .zip(&self.water_surface)
            .map(|(cell, &ws)| {
                let (ws, floor) = (f64::from(ws), f64::from(cell.minimum_elevation));
                if ws > floor { ws } else { floor }
            })
            .collect()
    }

    /// The starting normal velocity per face, ft/s (or m/s).
    pub(crate) fn velocity(&self) -> Vec<f64> {
        self.face_velocity.iter().map(|&v| f64::from(v)).collect()
    }
}

/// Only physical cells strictly below the authored pool level gain water at startup.
fn pool_wets_cells(mesh: &Mesh, level: Option<f32>) -> bool {
    level.is_some_and(|z| {
        mesh.cells[..mesh.physical_cell_count]
            .iter()
            .any(|cell| z > cell.minimum_elevation)
    })
}

/// Per-area initial water surfaces from the execution sidecar. After the steady boundary cards
/// of the placeholder reach, native writes one value per storage or 2D area in geometry order;
/// 3.1E+38 means unset.
fn area_initial_elevations(bundle: &Bundle, areas: usize) -> Result<Vec<Option<f32>>, String> {
    if bundle.h5.exists("Geometry/Storage Areas/Attributes")? {
        return Ok(vec![None; areas]);
    }
    sidecar_storage_elevations(bundle, areas)
}

/// The 2D areas' starting elevations when the storage elements interleave pools and areas in
/// geometry order (BaldEagle g06: 190, 193, 194, 195, 255, LockHaven). The sidecar lists one
/// level per element in that order; an area is an element with a zero skyline row (`IROWZSA`),
/// and the areas keep their relative order in `Geometry/2D Flow Areas`.
fn interleaved_area_elevations(bundle: &Bundle, areas: usize) -> Result<Vec<Option<f32>>, String> {
    let (_, rows) = bundle
        .h5
        .i32_array("Geometry/GeomPreprocess/Skyline/IROWZSA")?;
    let levels = sidecar_storage_elevations(bundle, rows.len())?;
    let elevations: Vec<_> = rows
        .iter()
        .zip(levels)
        .filter(|&(&row, _)| row == 0)
        .map(|(_, level)| level)
        .collect();
    if elevations.len() != areas {
        return Err(format!(
            "storage elements list {} 2D areas for {areas} areas",
            elevations.len()
        ));
    }
    Ok(elevations)
}

fn sidecar_storage_elevations(bundle: &Bundle, areas: usize) -> Result<Vec<Option<f32>>, String> {
    let text = std::fs::read_to_string(&bundle.summary.boundary_sidecar.path)
        .map_err(|e| e.to_string())?;
    let mut lines = text.lines().map(str::trim);
    if !lines
        .by_ref()
        .any(|line| line == "Flow and Seasonal Roughness Flag (plan)")
    {
        return Err("execution sidecar has no steady boundary block".into());
    }
    let values: Vec<f32> = lines
        .skip(1)
        .skip_while(|line| line.split_whitespace().count() != 1)
        .take_while(|line| line.split_whitespace().count() == 1)
        .map(|line| line.parse::<f32>().map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    if values.len() != areas {
        return Err(format!(
            "execution sidecar has {} area initial elevations for {areas} 2D areas",
            values.len()
        ));
    }
    Ok(values
        .into_iter()
        .map(|value| (value.is_finite() && value < 1e38).then_some(value))
        .collect())
}

pub type Rainfall<'a> = dyn Fn(usize, f64, &mut [f64]) -> Result<(), String> + 'a;

#[derive(Default)]
pub struct RunOptions<'a> {
    /// Fill one local depth-rate value in ft/s per physical cell at the step midpoint.
    pub rainfall: Option<&'a Rainfall<'a>>,
    /// Optional Courant-based step subdivision for the prototype driver.
    pub courant: Option<CourantControl>,
}

#[derive(Debug, Clone, Copy)]
pub struct CourantControl {
    pub minimum: f64,
    pub maximum: f64,
    pub max_halvings: u32,
}

impl CourantControl {
    fn minimum_step(self, base: i64) -> Result<i64, String> {
        let subdivisions = 1i64.checked_shl(self.max_halvings).filter(|&x| x > 0);
        if !self.minimum.is_finite()
            || self.minimum < 0.0
            || !self.maximum.is_finite()
            || self.maximum <= self.minimum
            || subdivisions.is_none_or(|s| base % s != 0)
        {
            return Err("invalid Courant bounds or subdivision for base step".into());
        }
        Ok(base / subdivisions.unwrap())
    }
}

/// Gross rainfall depths per physical cell, ft, and the native interpolation state.
struct RainDepths<'a> {
    /// Product and area stencil used to materialize a deferred checkpoint.
    source: (&'a GriddedRain, usize),
    step: Vec<f64>,
    total: Vec<f64>,
    state: RainState,
}

/// Evapotranspiration of standing water per physical cell, ft: the trial step and the accepted
/// running total, with the rate (ft/s) the trial step leaves for the soil.
struct DryingDepths {
    potential: Evapotranspiration,
    step: Vec<f64>,
    total: Vec<f64>,
    soil: Vec<f64>,
}

struct BeforeStep {
    rain: Option<RainState>,
    bridges: Option<Vec<crate::bridge::Controller>>,
    breaches: Vec<BreachState>,
    beds: Arc<crate::cell_beds::CellBeds>,
    volume_stage: Option<Vec<f64>>,
}

struct AreaRun<'a> {
    geometry: &'a FlowArea,
    /// The rows of the combined warm-up steps, while the run records them.
    warmup: Option<warmup_rows::Recorder>,
    restart: Option<&'a DwRestart>,
    reference: Option<&'a reference_output::Locations>,
    last_step_seconds: f64,
    /// Warm-up steps taken before model start (area, combined and two-mesh warm-up).
    warm_steps: usize,
    /// The part of `warm_steps` that is the area's own initial-conditions ramp.
    area_warm_steps: usize,
    controls: StepControls,
    /// Weighting factor of the warm-up steps, and of the steps from model start.
    warm_theta: f64,
    run_theta: f64,
    /// The driver takes a step that does not converge again in smaller pieces
    /// ([`crate::pieces`]). One that runs out of solves then does not stop the run.
    redoes: bool,
    engine: DiffusionWave<'a>,
    /// The device session that steps this area's volume solve in place of `engine`
    /// ([`Model::prepare_device_areas`]).
    #[cfg(feature = "gpu-amg")]
    device: Option<vram_dw::DeviceArea>,
    forcing: FaceForcing<'a>,
    bridges: Option<crate::bridge::DwBridges<'a>>,
    state: Step,
    sources: Vec<f64>,
    output: AreaOutput,
    loss: Option<LossState<'a>>,
    /// Gross rainfall of the trial step and its accepted running total per physical cell, ft
    /// (`None` without rainfall).
    rain: Option<RainDepths<'a>>,
    evapotranspiration: Option<DryingDepths>,
    /// [`Model::precipitation_group`]: selects the normal-depth line stage rule.
    precipitation_flag: bool,
    velocity_envelope_started: Vec<bool>,
    volume: VolumeTally,
    balance: Option<VolumeBalance>,
    /// Report stage-driven and normal-depth boundary lines on the first output row from the
    /// face discharge of the later rows. Native does this after the joint warmup of linked
    /// meshes (BaldEagle p18) and after the warmup steps of an area with a same-mesh
    /// connection (BaldEagle p03); with no warmup steps it stays off (Chippewa_2D p02).
    boundary_flows_at_start: bool,
    additional: crate::additional_outputs::AdditionalOutputs,
    /// [`Model::gravity`], for `Face Shear Stress`.
    gravity: f32,
    /// Per-face velocity and flow area of the row being recorded (Cell Velocity input).
    cell_velocity_input: (Vec<f64>, Vec<f64>),
    /// How the first output row reports an imposed-flow boundary line (`start_row`).
    start_row: StartRow,
    /// Same-mesh connections in this area (design C); their gates follow the DW outer
    /// iterations.
    same_mesh: Vec<&'a SameMeshLink>,
    /// The storage connection ends in this area: the water it takes back is limited by the
    /// volume of the cell it comes from.
    storage_connected: bool,
    /// The breach of each connection in `same_mesh`.
    breaches: Vec<BreachState>,
    /// The stage of the last step's last gate evaluation.
    gate_stage: Vec<f64>,
    /// `Model::gate_flow_tolerance`, for this area's gates.
    gate_flow_tolerance: Option<FlowTolerance>,
    /// The gate transfers the last step took.
    gate_applied: Vec<Transfer>,
    /// The last evaluation of the last ramp step's structures, before blending ([`RampFlux`]).
    ramp_evaluated: Vec<Transfer>,
    /// The calibration-region totals of the combined warm-up steps, by region; empty where the
    /// release starts them at model start ([`RegionRun`]).
    region_warmup: Vec<[f64; 3]>,
    /// The part of the same-mesh connections' flow the next step moves: below 1 only in the early
    /// combined warm-up steps ([`warmup_outflow_fraction`]).
    same_mesh_fraction: f32,
    /// The next step belongs to the area's own initial-conditions ramp ([`RampFlux`]).
    area_ramp: bool,
    /// The stage at the start of the last accepted or warmup step, kept only when a same-mesh
    /// connection reads it ([`SameMeshLink::keeps_step_start`]); empty before any step.
    step_start_stage: Vec<f64>,
    /// The stage the last step's last evaluation of a weir-equation crest took its face points
    /// from; empty without such a crest and before any step.
    crest_point_stage: Vec<f64>,
    /// The area has a loss layer and the run writes restart files: keep the stage at the start of
    /// each accepted step, whose average depth the curve-number restart record carries.
    restart_loss: bool,
    /// Whether any step, a warm-up step included, has run in this area.
    stepped: bool,
    /// No warm-up steps and no initial-conditions ramp: the area starts on the first output row
    /// without having taken a step.
    unramped_start: bool,
    initial_faces: crate::forcing::InitialFaces,
    /// The starting state of a `Prior WS` start: it sets how the first output row reports the
    /// ghost cells and the imposed-flow faces.
    prior: Option<&'a PriorState>,
    /// The flow hydrographs on this area's internal boundary-condition lines.
    internal: &'a [InternalLine],
    /// The flow of each internal-line cell in the last step, ft³/s, line by line.
    line_flows: Vec<f32>,
}

/// The restart checkpoint of an area's state: the cell stages with each ghost cell at its
/// boundary face's stage, and the output velocity of every face, under `forcing` as the step
/// that reached `state` left it (shared by the host and the VRAM-resident drivers).
pub(crate) fn checkpoint_of(
    mesh: &Mesh,
    forcing: &FaceForcing<'_>,
    state: &Step,
    clock: restart_output::CheckpointClock,
) -> restart_output::Checkpoint {
    let mut stage = state.stage.clone();
    stage.resize(mesh.cells.len(), 0.0);
    let face_velocity = mesh
        .faces
        .iter()
        .enumerate()
        .map(|(face, geometry)| {
            if let Some((cell, _)) = mesh.boundary_cell(face) {
                let ghost = if geometry.cells[0] == cell {
                    geometry.cells[1]
                } else {
                    geometry.cells[0]
                };
                stage[ghost] = forcing.ghost_stage_at_face(face, state.stage[cell]);
            }
            forcing.output_velocity_exact(face, state.discharge[face], &state.stage, false)
        })
        .collect();
    restart_output::Checkpoint {
        clock,
        state: DwRestart {
            stage,
            face_velocity,
            next_step_seconds: None,
            loss: None,
        },
    }
}

impl AreaRun<'_> {
    /// Hand the hydrograph rows recorded so far to the linked solves that take them.
    fn hand_on(&self) -> Result<(), String> {
        crate::hydro::publish(&self.geometry.name, &self.output, self.reference)
    }

    fn checkpoint(&self, clock: restart_output::CheckpointClock) -> restart_output::Checkpoint {
        let mesh = &self.geometry.mesh;
        let mut checkpoint = checkpoint_of(mesh, &self.forcing, &self.state, clock);
        checkpoint.state.loss = self.loss.as_ref().and_then(|loss| {
            // The cell's water volume over its surface area at the start of the last step.
            let start = if self.step_start_stage.is_empty() {
                &self.state.stage
            } else {
                &self.step_start_stage
            };
            let cells = &mesh.cells[..mesh.physical_cell_count];
            let surface_area: Vec<f64> = cells.iter().map(|c| f64::from(c.surface_area)).collect();
            let average_depth: Vec<f64> = surface_area
                .iter()
                .enumerate()
                .map(|(cell, &area)| {
                    crate::htab::cell_storage(
                        self.geometry.tables.cell_volume.curve(cell),
                        area,
                        start[cell],
                    )
                    .0 / area
                })
                .collect();
            loss.curve_number_restart(&average_depth, &surface_area)
        });
        checkpoint
    }

    /// Make `state` the accepted one.
    fn replace_state(&mut self, state: Step) {
        let _replaced = std::mem::replace(&mut self.state, state);
        #[cfg(feature = "gpu-amg")]
        if let Some(device) = &mut self.device {
            device.recycle(_replaced);
        }
    }

    /// The iteration record of the last step, from the device session when one steps the area.
    fn diagnostics(&self) -> AreaIteration {
        #[cfg(feature = "gpu-amg")]
        if let Some(device) = &self.device {
            return device.diagnostics();
        }
        self.engine.diagnostics()
    }

    /// Close the start-up phase: diagnostics, initial storage and the time-zero summary.
    fn finish_start(&mut self, summaries: bool) {
        let diagnostic = self.diagnostics();
        self.output.iterations.push(diagnostic);
        if summaries {
            self.volume.initial_storage = self.storage();
        }
        self.record_summary(0);
    }

    /// Open the water balance of the time loop, when asked for. Only a loop that books and enters
    /// every step ([`Self::balance_step`]) opens one; the others refuse the request
    /// ([`crate::volume_balance::refuse`]).
    fn start_balance(&mut self) -> Result<(), String> {
        self.balance = VolumeBalance::start(&self.geometry.name, || self.storage())?;
        Ok(())
    }

    /// Enter the accepted step that ended at `end_seconds` in the water balance.
    fn balance_step(&mut self, end_seconds: f64) -> Result<(), String> {
        let Some(mut balance) = self.balance.take() else {
            return Ok(());
        };
        balance.step(end_seconds, self.storage(), self.volume.net_in())?;
        self.balance = Some(balance);
        Ok(())
    }

    fn report_balance(&self) {
        if let Some(balance) = &self.balance {
            balance.report(self.volume.withdrawn);
        }
    }

    /// Fill `sources` with the step's rain rate in ft/s (native interpolation) and book the
    /// gross step depth. With infiltration, the loss model routes the gross depth first.
    fn rain_sources(
        &mut self,
        rain: &GriddedRain,
        area: usize,
        begin_hours: f64,
        end_hours: f64,
        step_seconds: f64,
    ) -> Result<(), String> {
        let _p = crate::prof::phase("model.rain");
        let depths = self.rain.as_mut().ok_or("rain state missing")?;
        let workers = self.forcing.workers();
        rain.step_rates_in(
            workers,
            area,
            &mut depths.state,
            begin_hours,
            end_hours,
            step_seconds,
            &mut self.sources,
        )?;
        let span = (end_hours - begin_hours) * 3600.0;
        let gross = &self.sources;
        crate::par::each_mut(
            workers,
            crate::par::Cost::Memory,
            &mut depths.step,
            |cell, depth| *depth = gross[cell] * span,
        );
        if let Some(drying) = &mut self.evapotranspiration {
            for (cell, (&stage, &rate)) in self.state.stage.iter().zip(&self.sources).enumerate() {
                let surface = f64::from(self.geometry.mesh.cells[cell].surface_area);
                let curve = self.geometry.tables.cell_volume.curve(cell);
                let depth = crate::htab::cell_storage(curve, surface, stage).0 / surface;
                (drying.step[cell], drying.soil[cell]) =
                    drying.potential.split(depth, rate, step_seconds);
            }
        }
        if let Some(loss) = &mut self.loss {
            // Native routes the step's gross rate through the loss model and discharges the
            // excess rate (rain rate less infiltration rate, floored at +0) over the same step.
            let soil = self.evapotranspiration.as_ref().map(|d| d.soil.as_slice());
            loss.route_trial_drying_in(
                self.forcing.workers(),
                step_seconds,
                &mut self.sources,
                soil,
            )?;
        }
        if let Some(drying) = &self.evapotranspiration {
            for (rate, depth) in self.sources.iter_mut().zip(&drying.step) {
                *rate -= depth / step_seconds;
            }
        }
        Ok(())
    }

    /// Rain at `rate` (ft/s) on every cell for one warm-up step of `seconds`: the step takes
    /// volume sources (ft³/s) of the rate a loss layer leaves, and the gross depth joins the
    /// cumulative total.
    fn warm_rain(&mut self, rate: f64, seconds: f64) -> Result<(), String> {
        self.sources.fill(rate);
        if let Some(loss) = &mut self.loss {
            loss.route_trial_in(self.forcing.workers(), seconds, &mut self.sources)?;
            loss.accept_trial();
        }
        for (source, cell) in self.sources.iter_mut().zip(&self.geometry.mesh.cells) {
            *source *= f64::from(cell.surface_area);
        }
        if let Some(depths) = &mut self.rain {
            for total in &mut depths.total {
                *total += rate * seconds;
            }
        }
        Ok(())
    }

    /// Lower the beds of the cells beside a face that the last step's opening cuts below them.
    /// The stored volume after that step, which ended at `stage`, counts them already where the
    /// step counted it ([`CellBeds::after_step`]).
    fn lower_cut_beds(&mut self, stage: &[f64]) {
        let cut = self.breaches.iter().flat_map(BreachState::new_cut);
        let (mesh, grid) = (&self.geometry.mesh, self.engine.final_grid());
        if let Some(beds) = self.engine.beds().after_step(mesh, cut, stage, grid) {
            self.engine.set_beds(Arc::new(beds));
        }
    }

    fn accept_coarse_volume(&mut self, current: &Step, time: f64, seconds: f64) {
        let before = self.output.substep.as_ref().map(|_| self.volume.net_in());
        self.volume.accept(
            &self.forcing,
            &self.state,
            current,
            &self.sources,
            time,
            StepControls {
                seconds,
                ..self.controls
            },
        );
        if let (Some(before), Some(stats)) = (before, &mut self.output.substep) {
            stats.unrefined_balance(
                self.geometry,
                &self.state,
                current,
                self.volume.net_in() - before,
            );
        }
    }

    fn finish_volume(&mut self, summaries: bool) {
        let end = self.storage();
        if summaries {
            self.output.volume_accounting = self.volume.finish(end);
            self.output.unbalanced = self.volume.unbalanced(end);
        }
        if let Some(stats) = &mut self.output.substep {
            let (error, percent) = self.volume.reported_error(end);
            stats.run_volume_error_ft3 = error;
            stats.run_volume_error_acft = error / VolumeTally::FT3_PER_ACRE_FOOT;
            stats.run_volume_error_percent = percent;
        }
    }

    fn storage(&self) -> f64 {
        let beds = self.engine.beds();
        self.state
            .stage
            .iter()
            .enumerate()
            .map(|(cell, &stage)| {
                crate::htab::cell_storage(
                    self.geometry.tables.cell_volume.curve(cell),
                    f64::from(self.geometry.mesh.cells[cell].surface_area),
                    beds.stored_stage(cell, stage),
                )
                .0
            })
            .sum()
    }

    /// One step. The internal boundary-condition lines add their flow, sampled at the step's end
    /// as a flow line is, to the cells they cross as volume sources for this step only: the
    /// sources a rain step fills are restored afterwards, and the volume tally books the flow as
    /// boundary inflow, not as precipitation.
    fn advance(
        &mut self,
        sample_time: f64,
        seconds: f64,
        warmup_ramp: Option<f32>,
        connection_flows: &[(usize, f64)],
    ) -> Result<Step, String> {
        if self.internal.is_empty() {
            return self.advance_step(sample_time, seconds, warmup_ramp, connection_flows);
        }
        let sources = self.sources.clone();
        self.line_flows.clear();
        let mut inflow = 0.0;
        for line in self.internal {
            for (cell, flow) in line
                .cells
                .iter()
                .zip(line.cell_flows(sample_time, warmup_ramp))
            {
                self.sources[cell.cell] += f64::from(flow);
                inflow += f64::from(flow);
                self.line_flows.push(flow);
            }
        }
        self.volume.line_inflow = inflow;
        let result = self.advance_step(sample_time, seconds, warmup_ramp, connection_flows);
        self.sources = sources;
        result
    }

    fn advance_step(
        &mut self,
        sample_time: f64,
        seconds: f64,
        warmup_ramp: Option<f32>,
        connection_flows: &[(usize, f64)],
    ) -> Result<Step, String> {
        self.stepped = true;
        let theta = if warmup_ramp.is_some() {
            self.warm_theta
        } else {
            self.run_theta
        };
        self.controls.theta = theta;
        self.forcing.set_theta(theta);
        // The step reads the crest tables at this state: stop before a stepped face is read
        // above its last knot, or a step starts from a submerged gate.
        let hour = (sample_time / 3600.0) as f32;
        // A warm-up step ends at time zero, where no breach starts.
        let span = [(sample_time - seconds).max(0.0), sample_time];
        let beds = Arc::clone(self.engine.beds());
        let water = (self.geometry, &*beds);
        for (link, breach) in self.same_mesh.iter().zip(&mut self.breaches) {
            link.begin_breach_step(breach, water, &self.state.stage, span)?;
            link.check_crest_reads(water, &self.state.stage, hour, breach)?;
            link.check_gate_state(&self.state.stage, hour)?;
        }
        let cut = self.breaches.iter().flat_map(BreachState::cut_faces);
        self.forcing.set_cut_faces(cut.cloned().collect());
        self.forcing.set_beds(&beds);
        let step = StepControls {
            seconds,
            ..self.controls
        };
        let drag = self.bridges.as_mut().map_or(&[][..], |bridges| {
            bridges.advance(
                self.geometry,
                &self.state.stage,
                &self.state.discharge,
                seconds,
            )
        });
        self.forcing.update_with_ramp(
            &self.state.stage,
            sample_time,
            1.0,
            warmup_ramp,
            step.theta * seconds,
            drag,
        )?;
        for &(face, discharge) in connection_flows {
            self.forcing.add_connection_flow(face, discharge);
        }
        let gates = StructureFlux {
            links: &self.same_mesh,
            breaches: &self.breaches,
            area: self.geometry,
            beds: &beds,
            start: &self.state.stage,
            before: if self.step_start_stage.is_empty() {
                &self.state.stage
            } else {
                &self.step_start_stage
            },
            hour: (sample_time / 3600.0) as f32,
            last: Default::default(),
            tolerance: self.gate_flow_tolerance,
            applied: Default::default(),
            entered: Default::default(),
            last_read_start: Default::default(),
            fraction: self.same_mesh_fraction,
        };
        let gates = RampFlux::new(gates, &self.ramp_evaluated);
        let flux: &dyn InteriorFlux = if self.area_ramp { &gates } else { &gates.flux };
        let interior = !self.same_mesh.is_empty();
        if interior {
            for t in flux.evaluate(&self.state.stage)? {
                if matches!(t.mode, crate::dw::TransferMode::ReplaceFace) {
                    self.forcing
                        .add_interior_transfer(t.face, t.sign * t.discharge);
                }
            }
        }
        let mut limits =
            self.forcing
                .limit_withdrawals(&self.state.discharge, seconds, &self.sources);
        // The drying-cell correction moves water by its own rule and solves with fixed flows.
        if self.engine.conserves_drying() {
            limits.clear();
        }
        if self.storage_connected {
            limits.extend(self.forcing.limit_connection_withdrawals(
                connection_flows,
                &self.state.discharge,
                seconds,
            ));
        }
        if !limits.is_empty() {
            self.engine.set_volume_limits(limits);
        }
        // A device-stepped area solves under the same prepared boundary faces and sources;
        // its plan form has no same-mesh gates (`Model::device_areas_disqualifier`).
        #[cfg(feature = "gpu-amg")]
        if let Some(device) = self.device.as_mut() {
            device.set_bridges(drag)?;
            device.keep_unbalanced(self.redoes);
            return device
                .step(&self.forcing, &self.sources, step)
                .map_err(|e| format!("{:?} at t={sample_time} s: {e}", self.geometry.name));
        }
        let (terms, prepared) = self.forcing.prepared_terms();
        let take = if self.redoes {
            DiffusionWave::step_weighted_or_unbalanced
        } else {
            DiffusionWave::step_weighted
        };
        let mut sources = std::borrow::Cow::Borrowed(&self.sources[..]);
        for (cell, rate) in beds.missing_water(self.geometry, &self.state.stage, seconds) {
            sources.to_mut()[cell] += rate;
        }
        let result = take(
            &mut self.engine,
            &self.state.stage,
            terms,
            &sources,
            step,
            Some(prepared),
            interior.then_some(flux),
        )
        .map_err(|e| {
            // A stop that carries its own stable key reports under it, unwrapped.
            if STOP_KEYS.iter().any(|key| e.starts_with(key)) {
                e
            } else {
                format!("{:?} at t={sample_time} s: {e}", self.geometry.name)
            }
        });
        if let Ok(accepted) = &result {
            crate::cell_trace::record(
                &self.geometry.name,
                &self.geometry.mesh,
                sample_time,
                seconds,
                &self.state.stage,
                terms,
                &sources,
                accepted,
            );
        }
        if interior {
            let (last, applied) = (gates.flux.last.take(), gates.flux.applied.take());
            self.gate_stage = last;
            self.gate_applied = applied;
            if self
                .same_mesh
                .iter()
                .any(|link| link.has_equation_overflow())
            {
                self.crest_point_stage.clear();
                self.crest_point_stage
                    .extend_from_slice(gates.flux.last_face_point_stage());
            }
            self.ramp_evaluated = gates.evaluated.take();
            let water = crate::same_mesh_weir::WeirWater {
                stage: &self.gate_stage,
                start: &self.crest_point_stage,
                beds: &beds,
            };
            for link in &self.same_mesh {
                for (face, area) in link.overflow_velocity_sections(water) {
                    self.forcing.record_interior_weir_area(face, area);
                }
            }
        }
        // The step ends at the accepted stage: a submerged gate there stops the run.
        if let Ok(step) = &result {
            for (group, (link, breach)) in self.same_mesh.iter().zip(&self.breaches).enumerate() {
                link.check_gate_state(&step.stage, hour)?;
                link.check_breach(breach, &beds, &step.stage)?;
                link.check_outlet_source(&self.gate_applied, group, &beds, &step.stage, hour)?;
            }
            self.lower_cut_beds(&step.stage);
            if self.area_warm_steps > 0 && step.iterations == 0 {
                self.forcing.retain_ramp_velocity_signs();
            }
        }
        result
    }

    /// What a step changes before it is accepted and a second try must find as it was.
    fn before_step(&self) -> BeforeStep {
        BeforeStep {
            rain: self.rain.as_ref().map(|rain| rain.state.clone()),
            bridges: self.bridges.as_ref().map(|b| b.controllers()),
            breaches: self.breaches.clone(),
            beds: Arc::clone(self.engine.beds()),
            volume_stage: self.engine.volume_stage().map(<[f64]>::to_vec),
        }
    }

    /// Forget a step that was tried and not accepted.
    fn redo_step(&mut self, start: BeforeStep) -> Result<(), String> {
        #[cfg(feature = "gpu-amg")]
        if let Some(device) = &mut self.device {
            device.undo_step()?;
        }
        if let Some((rain, state)) = self.rain.as_mut().zip(start.rain) {
            rain.state = state;
        }
        if let Some((bridges, controllers)) = self.bridges.as_mut().zip(start.bridges) {
            bridges.set_controllers(controllers);
        }
        self.breaches = start.breaches;
        if !Arc::ptr_eq(self.engine.beds(), &start.beds) {
            self.engine.set_beds(start.beds);
        }
        if let Some(stage) = start.volume_stage {
            self.engine.track_volume_stage(&stage);
        }
        Ok(())
    }

    /// Same-mesh connection rows for the accepted state, in this area's link order.
    fn same_mesh_samples(&self, hour: f32) -> Result<Vec<MeshLinkSample>, String> {
        // Gate stages exist only in an area that has a connection.
        if self.same_mesh.is_empty() {
            return Ok(Vec::new());
        }
        let used = crate::same_mesh_link::used_gate_stage(
            self.stepped,
            &self.gate_stage,
            &self.state.stage,
        )?;
        self.same_mesh
            .iter()
            .enumerate()
            .map(|(group, link)| {
                let taken: Vec<Transfer> = self
                    .gate_applied
                    .iter()
                    .filter(|t| t.group == group)
                    .copied()
                    .collect();
                // A mesh crest without gates or culverts reports the step start unless a
                // breach pipe moved water. With no step yet, use the initial state.
                let report = if link.reports_step_start()
                    && !self.breaches[group].piping()
                    && !self.step_start_stage.is_empty()
                {
                    &self.step_start_stage
                } else if link.reports_last_evaluation() {
                    used
                } else {
                    &self.state.stage
                };
                // With no step yet, the initial state is what a step would begin with.
                let points = if self.crest_point_stage.is_empty() {
                    &self.state.stage
                } else {
                    &self.crest_point_stage
                };
                link.result_sample(
                    (self.geometry, &**self.engine.beds()),
                    [used, points],
                    &self.state.stage,
                    report,
                    &self.state.discharge,
                    hour,
                    &taken,
                    &self.breaches[group],
                    &|face| self.forcing.output_face_area(face),
                )
            })
            .collect()
    }

    /// Join the last evaluation of each weir-equation crest to the record of drowned crests.
    fn record_submergence(&self, hour: f32) {
        if self.crest_point_stage.is_empty() {
            return;
        }
        let water = crate::same_mesh_weir::WeirWater {
            stage: &self.gate_stage,
            start: &self.crest_point_stage,
            beds: self.engine.beds(),
        };
        for link in &self.same_mesh {
            link.record_submergence(water, hour);
        }
    }

    fn record_starting_state(&mut self, index: usize, initial: bool) {
        let Some(summary) = &mut self.output.summary else {
            return;
        };
        let mesh = &self.geometry.mesh;
        let stages = &mut summary.starting_stage[index];
        stages.extend(self.state.stage.iter().map(|&z| z as f32));
        stages.resize(mesh.cells.len(), 0.0);
        let velocities = &mut summary.starting_velocity[index];
        velocities.reserve(mesh.faces.len());
        for (face, geometry) in mesh.faces.iter().enumerate() {
            velocities.push(self.forcing.output_velocity(
                face,
                self.state.discharge[face],
                &self.state.stage,
                initial,
            ));
            if let Some((cell, _)) = mesh.boundary_cell(face) {
                let [a, b] = geometry.cells;
                let ghost = if a == cell { b } else { a };
                let stage = self
                    .forcing
                    .ghost_stage_at_face(face, self.state.stage[cell]);
                stages[ghost] = self.initial_faces.ghost(stage as f32, !self.stepped);
            }
        }
    }

    /// Count a main-step solve that a 1D-2D coupling retry discards. Native counts every
    /// sweep's correction cell in `Cell Last Iteration`.
    pub(super) fn count_discarded_solve(&mut self) {
        let diagnostic = self.diagnostics();
        if let Some(summary) = &mut self.output.summary
            && let Ok(cell) = usize::try_from(diagnostic.correction.1)
        {
            summary.last_iteration[cell] += 1;
            if diagnostic.status < 0 {
                summary.cumulative_iteration[cell] += 1;
            }
        }
    }

    fn record_summary(&mut self, elapsed_seconds: i64) {
        self.record_summary_seconds(elapsed_seconds as f64, false);
    }

    fn record_summary_seconds(&mut self, elapsed_seconds: f64, refined: bool) {
        let _p = crate::prof::phase("model.summary");
        let initial = elapsed_seconds == 0.0;
        // A refined interval already booked each piece on its own clock.
        if !initial
            && !refined
            && let Some((locations, samples)) = self.reference.zip(self.output.reference.as_mut())
        {
            samples.advance(locations, &self.state.discharge, self.last_step_seconds);
        }
        let starting = usize::from(!initial);
        if self.restart.is_none()
            && self
                .output
                .summary
                .as_ref()
                .is_some_and(|summary| summary.starting_stage[starting].is_empty())
        {
            self.record_starting_state(starting, initial);
        }
        let diagnostic = self.diagnostics();
        let first_main_step = self.output.ends_first_step();
        // A device-stepped area keeps no outer-iteration reference on the host: its
        // Maximum Error stays unrecorded, as on the single-area resident driver.
        #[cfg(feature = "gpu-amg")]
        let outer_reference = if self.device.is_some() {
            &self.state.stage[..]
        } else {
            self.engine.outer_reference()
        };
        #[cfg(not(feature = "gpu-amg"))]
        let outer_reference = self.engine.outer_reference();
        let Some(summary) = &mut self.output.summary else {
            return;
        };
        let mesh = &self.geometry.mesh;
        let days = ((elapsed_seconds / 3600.0) as f32) / 24.0;
        if initial {
            summary.minimum_velocity.fill(Extremum {
                value: f64::from(3.4e38_f32),
                days,
            });
        }
        // Every cell and every face updates only its own extrema, so the loops run in
        // parallel (on the forcing's worker pool) with the serial result bit for bit.
        let workers = self.forcing.workers();
        let stages = &self.state.stage;
        let beds = &**self.engine.beds();
        let cell_body = |cell: usize,
                         maximum_stage: &mut Extremum,
                         minimum_stage: &mut Extremum,
                         maximum_error: &mut Extremum| {
            let stage = stages[cell];
            let value = f64::from(stage as f32);
            if initial || value > maximum_stage.value {
                *maximum_stage = Extremum { value, days };
            }
            if !initial && (first_main_step || value < minimum_stage.value) {
                *minimum_stage = Extremum { value, days };
            }
            if !initial && beds.wet(cell, stage) {
                let error = f64::from((stage - outer_reference[cell]).abs() as f32);
                if error > maximum_error.value {
                    *maximum_error = Extremum { value: error, days };
                }
            }
        };
        let cells = stages.len();
        match crate::par::pool_for(workers, cells, crate::par::Cost::DiffusionStep) {
            Some(pool) => {
                use rayon::prelude::*;
                let (maximum, minimum, error) = (
                    &mut summary.maximum_stage[..cells],
                    &mut summary.minimum_stage[..cells],
                    &mut summary.maximum_error[..cells],
                );
                pool.install(|| {
                    maximum
                        .par_iter_mut()
                        .zip(minimum.par_iter_mut())
                        .zip(error.par_iter_mut())
                        .with_min_len(crate::par::GRAIN)
                        .enumerate()
                        .for_each(|(cell, ((maximum, minimum), error))| {
                            cell_body(cell, maximum, minimum, error);
                        });
                });
            }
            None => {
                for cell in 0..cells {
                    cell_body(
                        cell,
                        &mut summary.maximum_stage[cell],
                        &mut summary.minimum_stage[cell],
                        &mut summary.maximum_error[cell],
                    );
                }
            }
        }

        let forcing = &self.forcing;
        let discharge = &self.state.discharge;
        let wet_solve = diagnostic.correction.1 >= 0;
        let face_body =
            |face: usize, started: &mut bool, maximum: &mut Extremum, minimum: &mut Extremum| {
                let velocity = forcing.output_velocity(face, discharge[face], stages, initial);
                let value = f64::from(velocity);
                if !initial && value != 0.0 {
                    // The first nonzero sample initializes the native maximum to zero.
                    if *started {
                        if value.abs() > maximum.value.abs() {
                            *maximum = Extremum { value, days };
                        }
                    } else {
                        *started = true;
                    }
                }
                // A dry area retains the native uninitialized minimum until its first solve with a wet cell.
                if !initial && wet_solve && value.abs() < minimum.value.abs() {
                    *minimum = Extremum { value, days };
                }
            };
        let faces = mesh.faces.len();
        match crate::par::pool_for(workers, faces, crate::par::Cost::DiffusionStep) {
            Some(pool) => {
                use rayon::prelude::*;
                let (started, maximum, minimum) = (
                    &mut self.velocity_envelope_started[..faces],
                    &mut summary.maximum_velocity[..faces],
                    &mut summary.minimum_velocity[..faces],
                );
                pool.install(|| {
                    started
                        .par_iter_mut()
                        .zip(maximum.par_iter_mut())
                        .zip(minimum.par_iter_mut())
                        .with_min_len(crate::par::GRAIN)
                        .enumerate()
                        .for_each(|(face, ((started, maximum), minimum))| {
                            face_body(face, started, maximum, minimum);
                        });
                });
            }
            None => {
                for face in 0..faces {
                    face_body(
                        face,
                        &mut self.velocity_envelope_started[face],
                        &mut summary.maximum_velocity[face],
                        &mut summary.minimum_velocity[face],
                    );
                }
            }
        }
        if !initial && let Ok(cell) = usize::try_from(diagnostic.correction.1) {
            summary.last_iteration[cell] += 1;
            if diagnostic.status < 0 {
                summary.cumulative_iteration[cell] += 1;
            }
        }
    }

    /// Append the current state to the Base (`base`) and DSS (`dss`) output rows. The first row
    /// may split the imposed-flow lines itself; a line with no stage for its flow stops the run.
    fn record(&mut self, base: bool, dss: bool) -> Result<(), String> {
        let _p = crate::prof::phase("model.record_rows");
        if let Some(bridges) = &self.bridges {
            let samples = bridges.samples(self.geometry, &self.state.stage, &self.state.discharge);
            for (series, sample) in self.output.bridges.iter_mut().zip(samples) {
                if dss {
                    series.hydrograph.push(sample.clone());
                }
                if base {
                    series.base.push(sample);
                }
            }
        }
        let mesh = &self.geometry.mesh;
        // The start of this row in the value fields: streamed series hold only the row being
        // recorded, so the row count comes from the computations.
        let start = self.output.water_surface.len();
        let initial = self.output.computations.is_empty();
        let saved = self.restart.filter(|_| initial);
        if let Some((locations, samples)) = self.reference.zip(self.output.reference.as_mut()) {
            samples.record(
                locations,
                reference_output::AcceptedRow {
                    area: self.geometry,
                    forcing: &self.forcing,
                    state: &self.state,
                    initial,
                },
                base,
                dss,
            );
        }
        // Native's per-area precipitation flag (`Model::precipitation_group`).
        let precipitation = self.precipitation_flag;
        let flow_row = if initial {
            self.start_row.first_row()
        } else {
            FlowRow::after_step(self.output.iterations.last())
        };
        // Without a joint warmup that leaves the full hydrograph value on the faces, the first
        // row splits the unramped start value itself.
        let unramped = if initial && self.start_row.flows == StartFlows::Unramped {
            let mut faces = self.state.discharge.clone();
            self.forcing
                .unramped_start_flows(&self.state.stage, &mut faces)
                .map_err(|e| format!("first output row: {e}"))?;
            Some(faces)
        } else {
            None
        };
        let discharge = unramped.as_deref().unwrap_or(&self.state.discharge);
        // An area that has taken no step reports its flow lines at the cell stages: a same-mesh
        // area (BaldEagle p06) and an area with no warm-up steps and no ramp (a rain-on-grid
        // plan whose inflow line starts dry holds the dry cells' stages below the face inverts).
        // Other areas keep the stored stage until a native result shows them.
        let unstepped = first_row_at_cell_stages(
            initial,
            self.boundary_flows_at_start,
            self.stepped,
            !self.same_mesh.is_empty(),
            self.unramped_start,
        );
        let unapplied = if unstepped && self.prior.is_none() && saved.is_none() {
            self.forcing.unapplied_stage_faces()
        } else {
            Vec::new()
        };
        let lines = self.output.boundaries.len() - self.internal.len();
        for (index, line) in self.output.boundaries[..lines].iter_mut().enumerate() {
            let (mut stage, mut samples) = if saved.is_some() {
                self.forcing.restart_boundary_output(
                    index,
                    &self.state.stage,
                    &self.state.discharge,
                    precipitation,
                    flow_row,
                )
            } else {
                self.forcing.boundary_output(
                    index,
                    &self.state.stage,
                    discharge,
                    initial && !self.boundary_flows_at_start,
                    precipitation,
                    flow_row,
                )
            };
            if precipitation
                && self.forcing.is_normal_depth_line(index)
                && crate::forcing::line_stage_rests_on_assumption(&samples, precipitation)
            {
                self.output.assumed_line_stage_rows[index] += 1;
            }
            if unstepped
                && let Some(lowest) = self.forcing.unstepped_line_stages(
                    index,
                    &self.state.stage,
                    self.initial_faces,
                    &mut samples,
                )
            {
                stage = lowest;
            }
            if initial
                && let Some(prior) = self.prior
                && let Some(lowest) =
                    self.forcing
                        .flow_line_stages_at(index, &mut samples, |face| {
                            prior.first_row_flow_face(mesh, face)
                        })
            {
                stage = lowest;
            }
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
        // An internal line reports its cells' water surfaces, the lowest as the line stage, and
        // the flow its cells took in the last step. On the first row it follows the start-row
        // rule of a flow line (Silver Creek p10: no warm-up steps and a ramp, zero flow).
        let mut taken = self.line_flows.iter().copied();
        for (line, series) in self
            .internal
            .iter()
            .zip(&mut self.output.boundaries[lines..])
        {
            let stages: Vec<f32> = line
                .cells
                .iter()
                .map(|cell| self.state.stage[cell.cell] as f32)
                .collect();
            let last: Vec<f32> = taken.by_ref().take(line.cells.len()).collect();
            let flows: Vec<f32> = match (initial, self.start_row.flows) {
                (true, StartFlows::Zero) => vec![0.0; line.cells.len()],
                (true, StartFlows::Unramped) => line.cell_flows(0.0, None).collect(),
                _ if last.len() == line.cells.len() => last,
                _ => return Err(format!("internal line {:?}: no step flow", line.name)),
            };
            let stage = stages.iter().copied().fold(f32::INFINITY, f32::min);
            let flow = crate::forcing::line_total(flows.iter().copied());
            for block in [
                base.then_some(&mut series.base),
                dss.then_some(&mut series.hydrograph),
            ]
            .into_iter()
            .flatten()
            {
                block.total.push([stage, flow]);
                block.stages.extend_from_slice(&stages);
                block.flows.extend_from_slice(&flows);
            }
        }
        let additional = if base {
            self.output.select_outputs(self.additional)
        } else {
            self.additional
        };
        if base {
            self.output.water_surface.extend(
                saved
                    .map_or(&self.state.stage, |state| &state.stage)
                    .iter()
                    .map(|&z| z as f32),
            );
            self.output
                .water_surface
                .resize(start + mesh.cells.len(), 0.0);
            if additional.cell_water_surface_error {
                let err_start = self.output.cell_water_surface_error.len();
                if initial || saved.is_some() {
                    self.output
                        .cell_water_surface_error
                        .resize(err_start + mesh.cells.len(), 0.0);
                } else {
                    #[cfg(feature = "gpu-amg")]
                    let outer_reference = if let Some(device) = self.device.as_mut() {
                        device.outer_reference()?
                    } else {
                        Some(self.engine.outer_reference())
                    };
                    #[cfg(not(feature = "gpu-amg"))]
                    let outer_reference = Some(self.engine.outer_reference());
                    if let Some(outer_reference) =
                        outer_reference.filter(|r| r.len() >= mesh.physical_cell_count)
                    {
                        let beds = self.engine.beds().levels();
                        self.output.cell_water_surface_error.extend(
                            self.state.stage[..mesh.physical_cell_count]
                                .iter()
                                .zip(outer_reference)
                                .enumerate()
                                .map(|(c, (&z, &r))| (z - r.max(beds[c])) as f32),
                        );
                    }
                    self.output
                        .cell_water_surface_error
                        .resize(err_start + mesh.cells.len(), 0.0);
                }
            }
            if let Some(depths) = &self.rain {
                self.output
                    .cumulative_precipitation_inches
                    .extend(depths.total.iter().map(|&depth| depth as f32 * 12.0));
                self.output
                    .cumulative_precipitation_inches
                    .resize(start + mesh.cells.len(), 0.0);
            }
            if let Some(depths) = &self.evapotranspiration
                && self
                    .output
                    .collect_series(BaseSeries::CumulativeEvapotranspiration, false)
            {
                let inches = &mut self.output.cumulative_evapotranspiration_inches;
                inches.extend(depths.total.iter().map(|&depth| (12.0 * depth) as f32));
                inches.resize(start + mesh.cells.len(), 0.0);
            }
            if let Some(loss) = &self.loss {
                // (pervious fraction x 12) x depth, rounded to binary32; with no impervious
                // part this is 12 x depth.
                if self
                    .output
                    .collect_series(BaseSeries::CumulativeInfiltration, false)
                {
                    self.output
                        .cumulative_infiltration_inches
                        .extend(loss.cumulative_infiltration_inches());
                    self.output
                        .cumulative_infiltration_inches
                        .resize(start + mesh.cells.len(), 0.0);
                }
                self.output.cumulative_excess_inches.extend(
                    loss.cumulative_excess_ft()
                        .map(|depth| (12.0 * depth) as f32),
                );
                self.output
                    .cumulative_excess_inches
                    .resize(start + mesh.cells.len(), 0.0);
                if let Some(percolation) = loss.cumulative_percolation_inches()
                    && self
                        .output
                        .collect_series(BaseSeries::CumulativePercolation, false)
                {
                    self.output
                        .cumulative_percolation_inches
                        .extend(percolation);
                    self.output
                        .cumulative_percolation_inches
                        .resize(start + mesh.cells.len(), 0.0);
                }
            }
        }

        let mut maximum_velocity = (0.0_f32, -1);
        let mut shear_velocity = Vec::new();
        for (face, f) in mesh.faces.iter().enumerate() {
            if base
                && saved.is_none()
                && let Some((cell, _)) = mesh.boundary_cell(face)
            {
                let ghost = if f.cells[0] == cell {
                    f.cells[1]
                } else {
                    f.cells[0]
                };
                // The first row of a prior-water-surface start reports the prior value, raised
                // to the face invert.
                self.output.water_surface[start + ghost] = match self.prior {
                    Some(prior) if initial => prior.first_row_ghost(mesh, ghost, face),
                    // A stage line that is not applied yet (`FaceForcing::unapplied_stage_faces`).
                    _ if unapplied.binary_search(&face).is_ok() => {
                        (self.state.stage[cell] as f32).max(f.minimum_elevation)
                    }
                    _ => self.initial_faces.ghost(
                        self.forcing
                            .ghost_stage_at_face(face, self.state.stage[cell])
                            as f32,
                        initial && !self.stepped,
                    ),
                };
            }
            let exact = saved.map_or_else(
                || {
                    self.forcing.output_velocity_exact(
                        face,
                        self.state.discharge[face],
                        &self.state.stage,
                        initial,
                    )
                },
                |state| {
                    if state.face_velocity[face] > 0.0 {
                        -0.0
                    } else {
                        0.0
                    }
                },
            );
            let velocity = exact as f32;
            if base {
                if !self.output.dropped[BaseSeries::FaceVelocity as usize] {
                    self.output.face_velocity.push(velocity);
                }
                if additional.cell_velocity || additional.face_flow {
                    let flow = self.forcing.output_flow(
                        face,
                        self.state.discharge[face],
                        &self.state.stage,
                        initial,
                        velocity,
                    );
                    if additional.cell_velocity {
                        // The fit weighs each face by the area its flow and velocity imply.
                        let area = if exact == 0.0 {
                            0.0
                        } else {
                            (f64::from(flow) / exact).abs()
                        };
                        self.cell_velocity_input.0.push(exact);
                        self.cell_velocity_input.1.push(area);
                    }
                    if additional.face_flow {
                        self.output.face_flow.push(flow);
                    }
                }
                if additional.face_water_surface {
                    // The starting row has its own section for a perimeter face. A stage line
                    // that is not applied yet still leaves its faces at their own cells.
                    let starting = if !initial {
                        None
                    } else if unapplied.binary_search(&face).is_ok() {
                        crate::forcing::starting_perimeter_section(
                            self.forcing.area(),
                            face,
                            &self.state.stage,
                        )
                    } else {
                        self.forcing.starting_section(face, &self.state.stage)
                    };
                    let stage = match starting {
                        Some((stage, _, _)) => stage as f32,
                        None => self.forcing.output_face_stage(face),
                    };
                    self.output.face_water_surface.push(stage);
                }
                if additional.summary_face_shear {
                    shear_velocity.push(exact);
                }
                if additional.face_courant {
                    let courant = if initial {
                        0.0_f32
                    } else {
                        (exact.abs() * self.last_step_seconds * self.forcing.inverse_distance(face))
                            as f32
                    };
                    self.output.face_courant.push(courant);
                }
            }
            if maximum_velocity.1 < 0 || velocity.abs() > maximum_velocity.0 {
                maximum_velocity = (velocity.abs(), face as i32);
            }
        }
        if base && additional.summary_face_shear {
            let shear = self.forcing.shear_stresses(
                &shear_velocity,
                self.gravity,
                initial.then_some(self.state.stage.as_slice()),
            );
            self.output.face_shear_stress.extend(shear);
        }
        if base && additional.cell_velocity {
            self.output.append_velocities(
                mesh,
                &self.cell_velocity_input.0,
                &self.cell_velocity_input.1,
            );
            self.cell_velocity_input.0.clear();
            self.cell_velocity_input.1.clear();
        }
        let mut volume = 0.0;
        let mut maximum = (f64::NEG_INFINITY, -1);
        let mut minimum = (f64::INFINITY, -1);
        let beds = self.engine.beds();
        for (cell, &stage) in self.state.stage.iter().enumerate() {
            let geometry = &mesh.cells[cell];
            if beds.wet(cell, stage) {
                if stage > maximum.0 {
                    maximum = (stage, cell as i32);
                }
                if stage < minimum.0 {
                    minimum = (stage, cell as i32);
                }
                volume += crate::htab::cell_storage(
                    self.geometry.tables.cell_volume.curve(cell),
                    f64::from(geometry.surface_area),
                    beds.stored_stage(cell, stage),
                )
                .0;
            }
        }
        if maximum.1 < 0 {
            // A dry area reports its lowest cell invert and an absent cell index.
            let lowest_invert = self
                .state
                .stage
                .iter()
                .copied()
                .reduce(f64::min)
                .unwrap_or(0.0);
            maximum.0 = lowest_invert;
            minimum.0 = lowest_invert;
        }
        let stage_extreme = |(stage, cell): (f64, i32)| (stage as f32, cell);
        let computation = AreaComputation {
            step_seconds: self.last_step_seconds as f32,
            volume_acre_feet: mesh.reported_acre_feet(volume),
            maximum_velocity,
            maximum_stage: stage_extreme(maximum),
            minimum_stage: stage_extreme(minimum),
            courant: None,
        };
        if base {
            self.output.computations.push(computation);
            self.output.stream_row(&self.geometry.name)?;
        }
        if dss {
            self.output.hydrograph_computations.push(computation);
        }
        Ok(())
    }
}

/// A 2D area whose water balance is off by this share of its starting storage and inflow gets a
/// warning, percent.
pub const VOLUME_WARNING_PERCENT: f64 = 0.1;

#[derive(Default)]
struct VolumeTally {
    initial_storage: f64,
    flux_in: f64,
    internal_inflow: f64,
    /// Transfer from the area back to coupled 1D structures, booked as area outflow.
    internal_outflow: f64,
    flux_out: f64,
    source_volume: f64,
    /// Physical cell surface area, ft², when the area receives rainfall: native then reports
    /// the source volume as precipitation excess and books it into the inflow.
    rain_area: Option<f64>,
    /// Book flow-hydrograph withdrawals as outflow (correction ND-2; native does not).
    book_withdrawals: bool,
    /// [`crate::assumed_rules::RAIN_SUM_ORDER_ENV`]: how `book_sources` adds.
    cell_order_rain: bool,
    /// The internal boundary-condition lines' inflow of the last trial step, ft³/s.
    line_inflow: f64,
    /// Withdrawals left out of `flux_out` because native books them nowhere, ft³.
    withdrawn: f64,
}

/// Add a step's source volume to the running total. Under
/// [`crate::assumed_rules::RAIN_SUM_ORDER_ENV`] each cell's volume joins the total in cell
/// order, on a step where some cell has a source; otherwise the cells are summed first.
fn book_sources(total: &mut f64, sources: &[f64], seconds: f64, cell_order: bool) {
    if !cell_order {
        *total += sources.iter().sum::<f64>() * seconds;
    } else if sources.iter().any(|&flow| flow != 0.0) {
        for &flow in sources {
            *total += flow * seconds;
        }
    }
}

impl VolumeTally {
    const FT3_PER_ACRE_FOOT: f64 = 43560.0;

    /// Water that has entered the area less water that has left it, ft³, withdrawals included.
    fn net_in(&self) -> f64 {
        (self.flux_in + self.internal_inflow + self.source_volume)
            - (self.flux_out + self.internal_outflow + self.withdrawn)
    }

    fn accept(
        &mut self,
        forcing: &FaceForcing<'_>,
        previous: &Step,
        current: &Step,
        sources: &[f64],
        sample_time: f64,
        step: StepControls,
    ) {
        let _p = crate::prof::phase("model.volume");
        self.withdrawn += forcing.visit_boundary_volume(
            previous,
            current,
            sample_time,
            step,
            self.book_withdrawals,
            |outward| {
                if outward > 0.0 {
                    self.flux_out += outward;
                } else {
                    self.flux_in -= outward;
                }
            },
        );
        book_sources(
            &mut self.source_volume,
            sources,
            step.seconds,
            self.cell_order_rain,
        );
        self.flux_in += self.line_inflow * step.seconds;
    }

    /// Book `taken` ft³ of a withdrawing flow line as outflow, or only for the balance.
    fn book_withdrawal(&mut self, taken: f64) {
        if self.book_withdrawals {
            self.flux_out += taken;
        } else {
            self.withdrawn += taken;
        }
    }

    /// [`AreaOutput::unbalanced`] of a run that ends with `end` ft³ in the cells.
    fn unbalanced(&self, end: f64) -> Option<[f64; 2]> {
        let error = (end - self.initial_storage) - self.net_in();
        let handled =
            self.initial_storage + self.flux_in + self.internal_inflow + self.source_volume;
        let percent = 100.0 * error.abs() / handled;
        (handled > 0.0 && percent >= VOLUME_WARNING_PERCENT)
            .then_some([error / Self::FT3_PER_ACRE_FOOT, percent])
    }

    /// The HDF Volume Accounting convention, before unit conversion and rounding.
    fn reported_error(&self, end: f64) -> (f64, f64) {
        let inflow = self.flux_in + self.internal_inflow;
        let outflow = self.flux_out + self.internal_outflow;
        let error = (end - self.initial_storage) - ((inflow + self.source_volume) - outflow);
        let denominator = self.initial_storage + inflow + self.source_volume;
        let percent = if denominator > 0.0 {
            (error / denominator).abs() * 100.0
        } else {
            0.0
        };
        (error, percent)
    }

    fn finish(&self, end: f64) -> VolumeAccounting {
        let inflow = self.flux_in + self.internal_inflow;
        let outflow = self.flux_out + self.internal_outflow;
        let (error, percent) = self.reported_error(end);
        // With rainfall, native's Cum Inflow includes the precipitation excess (BaldEagle p06,
        // 7.0.2: Vol Ending - Vol Starting - (Cum Inflow - Cum Outflow) = Error).
        let reported_inflow = match self.rain_area {
            Some(_) => inflow + self.source_volume,
            None => inflow,
        };
        let precipitation_excess = self.rain_area.map(|area| {
            [
                (self.source_volume / Self::FT3_PER_ACRE_FOOT) as f32,
                if area > 0.0 {
                    (12.0 * self.source_volume / area) as f32
                } else {
                    0.0
                },
            ]
        });
        VolumeAccounting {
            error: (error / Self::FT3_PER_ACRE_FOOT) as f32,
            error_percent: percent as f32,
            precipitation_excess,
            flux_in: (reported_inflow / Self::FT3_PER_ACRE_FOOT) as f32,
            flux_out: (outflow / Self::FT3_PER_ACRE_FOOT) as f32,
            volume_start: (self.initial_storage / Self::FT3_PER_ACRE_FOOT) as f32,
            volume_end: (end / Self::FT3_PER_ACRE_FOOT) as f32,
            ..VolumeAccounting::default()
        }
    }
}

/// All areas and line types share one group on each output clock.
fn check_shared_boundary_names<'a>(
    external: impl Iterator<Item = &'a str>,
    internal: impl Iterator<Item = &'a str>,
) -> Result<(), String> {
    let mut seen = std::collections::BTreeSet::new();
    let lines = external
        .map(|name| (name, false))
        .chain(internal.map(|name| (name, true)));
    for (name, per_cell) in lines {
        for dataset in fast_unsteady_results::twod::boundary_dataset_names(name, per_cell) {
            if !seen.insert(dataset.clone()) {
                return Err(format!(
                    "duplicate dataset {dataset:?} in the shared boundary output"
                ));
            }
        }
    }
    Ok(())
}

fn boundary_series(mesh: &Mesh, line: &BoundaryLine) -> BoundarySeries {
    let face_ids: Vec<_> = line.faces.iter().map(|face| face.index as i32).collect();
    let flow_cells: Option<Vec<_>> = matches!(line.kind, BoundaryKind::Flow { .. }).then(|| {
        line.faces
            .iter()
            .map(|face| {
                let (cell, _) = mesh.boundary_cell(face.index).unwrap();
                let [a, b] = mesh.faces[face.index].cells;
                (if a == cell { b } else { a }) as i32
            })
            .collect()
    });
    BoundarySeries {
        name: line.name.clone(),
        stage_ids: flow_cells.as_ref().unwrap_or(&face_ids).clone(),
        face_ids,
        flow_cell_ids: flow_cells,
        per_cell: false,
        base: Default::default(),
        hydrograph: Default::default(),
        adaptive: Default::default(),
    }
}

/// The time of the last Base Output row. A window that is not a whole number of output intervals
/// gets no row at its end: the run steps on from the last whole interval, and the computation, DSS
/// and summary rows go through the end (HEC-RAS 7.0.2).
pub(crate) fn last_base_row(start: Instant, end: Instant, output_seconds: i64) -> Instant {
    end - (end - start) % output_seconds
}

/// The output of an internal boundary-condition line: per-cell series named by cell.
pub(crate) fn internal_series(line: &InternalLine) -> BoundarySeries {
    let cells: Vec<i32> = line.cells.iter().map(|cell| cell.cell as i32).collect();
    BoundarySeries {
        name: line.name.clone(),
        face_ids: cells.clone(),
        stage_ids: cells.clone(),
        flow_cell_ids: Some(cells),
        per_cell: true,
        base: Default::default(),
        hydrograph: Default::default(),
        adaptive: Default::default(),
    }
}

struct AreaControlReader<'a> {
    parameters: &'a BTreeMap<String, Value>,
    len: usize,
}

impl AreaControlReader<'_> {
    fn texts(&self, name: &str) -> Result<&[String], String> {
        match self.parameters.get(name) {
            Some(Value::Texts(values)) if values.len() == self.len => Ok(values),
            _ => Err(format!("{PLAN}: invalid {name}")),
        }
    }

    fn ints(&self, name: &str) -> Result<&[i64], String> {
        match self.parameters.get(name) {
            Some(Value::Ints(values)) if values.len() == self.len => Ok(values),
            _ => Err(format!("{PLAN}: invalid {name}")),
        }
    }

    fn floats(&self, name: &str) -> Result<&[f64], String> {
        match self.parameters.get(name) {
            Some(Value::Floats(values)) if values.len() == self.len => Ok(values),
            _ => Err(format!("{PLAN}: invalid {name}")),
        }
    }
}

/// Whether the first output row reports an imposed-flow line at its boundary cells' stages, not
/// floored at the face inverts: the area has taken no step and its boundary flows are not set by
/// a warm-up, and it is a same-mesh area or starts with no warm-up steps and no ramp.
fn first_row_at_cell_stages(
    initial: bool,
    boundary_flows_at_start: bool,
    stepped: bool,
    same_mesh: bool,
    unramped_start: bool,
) -> bool {
    initial && !boundary_flows_at_start && !stepped && (same_mesh || unramped_start)
}

/// The 1D-2D warm-up step, in hours, that a same-mesh plan runs: the stored setting to five
/// decimals of an hour. A plan that stores 0.008333 h (30 s to six decimals) warms up in steps of
/// 0.00833 h = 29.988 s: a reference plan of that kind (fixed 30 s step, two connections, 100
/// warm-up steps) holds 29.988 s as its first row's step and a cumulative warm-up rain of 100 such
/// steps. A setting with at most five decimals is unchanged: the float32 value is kept as stored,
/// because its error (about 1e-10 h) is not a sixth decimal, and an area warm-up that counts its
/// steps from it keeps its count. The rule rests on that one comparison and is not established
/// for other plan families (assumption). A setting that rounds to zero is kept as stored.
fn same_mesh_warm_step_hours(hours: f64) -> f64 {
    let rounded = (hours * 1.0e5).round() / 1.0e5;
    if rounded > 0.0 && (hours - rounded).abs() > 1.0e-7 {
        rounded
    } else {
        hours
    }
}

/// Whether the plan stores a zero `1D-2D Warmup Time Step (hours)` (the plan text's `UNET DtIC= 0`,
/// left blank in the editor). The 2D initial-conditions ramp then runs at the computation interval,
/// as a plan without a ramp or with connections does. Graded against HEC-RAS 7.0.2 one-core
/// recompiles of the published Kalamazoo River plans (a 6 h ramp at a 10 s step): p44 diffusion
/// wave within one float32 step of every water surface, p52 SWE-ELM within 0.01 ft on 99.996% of
/// cells (docs/known-gaps.md). A missing attribute or a negative or non-finite value still refuses.
fn stored_zero_warm_step(parameters: &BTreeMap<String, Value>) -> bool {
    parameters
        .get("1D-2D Warmup Time Step (hours)")
        .and_then(Value::as_f64)
        == Some(0.0)
}

/// A specified warm-up step cannot exceed the computation interval.
fn warm_step_setting(setting_seconds: f64, base_seconds: f64) -> f64 {
    setting_seconds.min(base_seconds)
}

/// The theta an area's steps use. A diffusion-wave theta above 0.9999 is treated as 1 (fully
/// implicit, which also allows the local re-solve grid). Assumption, ungraded: no HEC-RAS
/// 7.0.2 result has been compared with the rule. No stored plan file of a plan compared with HEC-RAS has a theta in (0.9999, 1).
/// SWE-ELM keeps the plan value.
fn step_theta(equation: &str, theta: f64) -> f64 {
    if equation == "Diffusion Wave" && theta > 0.9999 && theta < 1.0 {
        1.0
    } else {
        theta
    }
}

/// Whether a warm-up theta other than the run's is admitted. HEC-RAS 7.0.2 takes every warm-up step
/// with it: on the 138,005-cell plan the state after 100 steps at warm-up theta 1 is the same
/// bit for bit with run theta 0.6 and 1. A missing count and a warm-up beside a 1D reach
/// (`coupled`) are not compared.
fn accepts_warmup_theta(
    theta: f64,
    warm_theta: f64,
    hours: f64,
    steps: Option<usize>,
    coupled: bool,
) -> bool {
    let no_warmup = hours == 0.0 && steps == Some(0);
    theta == warm_theta
        || ((0.5..=1.0).contains(&warm_theta) && (no_warmup || (steps.is_some() && !coupled)))
}

/// The plan's combined warm-up steps. HEC-RAS 7.0.2 takes them from `Number Warmup Steps` of the
/// boundary file, whatever `1D-2D Number of Warmup Steps` of the plan HDF says (two Chippewa_2D
/// derivatives with 20 in one of the files and 0 in the other); the attribute stands in for a file
/// without that line. `None` when neither gives a count.
pub(crate) fn combined_warmup_count(bundle: &Bundle) -> Result<Option<usize>, String> {
    let path = &bundle.summary.boundary_sidecar.path;
    let text = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let count = |value: i64| usize::try_from(value).ok();
    if let Some(line) = warmup_count_line(&String::from_utf8_lossy(&text)) {
        return Ok(line.parse().ok().and_then(count));
    }
    Ok(bundle
        .summary
        .plan_parameters
        .get("1D-2D Number of Warmup Steps")
        .and_then(Value::as_i64)
        .and_then(count))
}

/// The value of the boundary file's `Number Warmup Steps` line.
fn warmup_count_line(text: &str) -> Option<&str> {
    text.lines()
        .filter_map(|line| line.split_once('='))
        .find_map(|(name, value)| (name.trim() == "Number Warmup Steps").then_some(value.trim()))
}

/// The time over which an area's warm-up brings its boundaries in, hours: the plan's `2D Initial
/// Conditions Ramp Up Time (hrs)` times its `2D Boundary Condition Ramp Up Fraction`.
///
/// HEC-RAS multiplies the two float32 values in double precision and does not round the product.
/// See [`ramp_weight`].
pub(crate) fn ramp_hours(warm_seconds: i64, fraction: f64) -> f64 {
    f64::from((warm_seconds as f64 / 3600.0) as f32) * f64::from(fraction as f32)
}

/// The boundary ramp weight at the end of warm-up step `step` (counted from 1), on the diffusion
/// wave and SWE-ELM alike.
///
/// HEC-RAS 7.0.2 divides the elapsed time by the ramp time ([`ramp_hours`]) in double precision
/// and rounds once, to float32. After ramps of 60 to 800 steps with fractions from 0.1 to 1, on
/// both equation sets, this gives the native end of the ramp in every cell and face of 13 derived
/// BaldEagle p03 and Weise plans. A ramp time rounded to float32 misses up to 1,858 faces there,
/// and a float32 step product up to 3,928. The error is one float32 step of the imposed flow, but
/// the gate's tail-water cell on p03 and the Weise flume make it grow (docs/known-gaps.md).
pub(crate) fn ramp_weight(step: usize, step_seconds: f64, ramp_hours: f64) -> f32 {
    if ramp_hours > 0.0 {
        ((step as f64 * step_seconds / 3600.0 / ramp_hours) as f32).min(1.0)
    } else {
        1.0
    }
}

/// Count 2D area warmup steps with a double-precision elapsed-time loop.
///
/// Assumption, checked against native warmup step counts: the warmup step is capped at the
/// starting computation step (`f64` hours), and `t += dt_sec` advances in double precision
/// until `t + dt_sec >= total`, where `total = f64::from((warm_seconds / 3600.0) as f32) * 3600.0`.
/// The standalone SWE-ELM area takes the same count (Kalamazoo River p52: a 6 h ramp at 10 s is
/// 2,159 steps, one fewer than the quotient).
pub(crate) fn area_warmup_steps(warm_seconds: i64, warm_step_seconds: f64) -> usize {
    if warm_seconds <= 0 || !warm_step_seconds.is_finite() || warm_step_seconds <= 0.0 {
        return 0;
    }
    let dt_sec = (warm_step_seconds / 3600.0) * 3600.0;
    let total = f64::from((warm_seconds as f64 / 3600.0) as f32) * 3600.0;
    let mut elapsed = 0.0;
    let mut steps = 0usize;
    loop {
        steps += 1;
        elapsed += dt_sec;
        if elapsed + dt_sec >= total {
            return steps;
        }
    }
}

/// The DW face workers for `threads` threads: the caller plus `threads - 1` pool threads
/// (`FaceForcing` runs one partition on the calling thread), or `None` for one thread.
pub(crate) fn worker_pool(threads: usize) -> Result<Option<Arc<rayon::ThreadPool>>, String> {
    match threads {
        0 => Err("DW worker count must be positive".into()),
        1 => Ok(None),
        n => rayon::ThreadPoolBuilder::new()
            .num_threads(n - 1)
            .build()
            .map(|pool| Some(Arc::new(pool)))
            .map_err(|e| format!("DW worker pool: {e}")),
    }
}

/// The direct reach-end reader, the opt-in breach route and the 2D bridge trial are qualified
/// separately; no caller requests two of them, and such a request is refused before the bundle is
/// read.
fn reader_options_admitted(
    direct: bool,
    allow_breach: bool,
    bridge_trial: bool,
) -> Result<(), String> {
    if direct && allow_breach {
        return Err("direct reach-end reading does not admit breach routing".into());
    }
    if bridge_trial && (direct || allow_breach) {
        return Err(
            "the 2D bridge trial does not admit direct reach-end reading or breach routing".into(),
        );
    }
    Ok(())
}

/// Why a restart file does not fit the plan's loss layer, if it does not: a file saved with a
/// curve-number layer carries its loss state, and one saved without carries none.
fn restart_loss_mismatch(saved_loss: bool, infiltration: bool) -> Option<&'static str> {
    match (saved_loss, infiltration) {
        (true, false) => Some(
            "the restart carries curve-number loss state but the plan has no infiltration layer",
        ),
        (false, true) => {
            Some("the plan has an infiltration layer but the restart carries no loss state")
        }
        _ => None,
    }
}

/// Why a 2D restart start is refused for this plan's controls, if it is. The reader decodes cell
/// stages, face velocities, the next step and a curve-number loss state; a run restores the
/// stages, the loss state and, for Courant stepping, the step ladder at the saved next step.
/// Fixed and Courant stepping, with or without precipitation, and a fixed-step curve-number
/// storm were graded against native restarts (`docs/restart-write.md`). `unqualified_loss` is
/// any other infiltration layer or clock.
fn restart_refusal(
    fully_implicit: bool,
    unqualified_loss: bool,
    additional_outputs: bool,
) -> Option<&'static str> {
    if !fully_implicit {
        Some("restart requires theta = 1")
    } else if unqualified_loss {
        Some(
            "restart with 2D infiltration other than curve number without percent impervious \
             on a fixed step",
        )
    } else if additional_outputs {
        Some("restart with additional output variables is unqualified")
    } else {
        None
    }
}

/// Why a 2D restart write is refused for this plan's controls, if it is. The writer encodes the
/// stages, face velocities and clock of a standalone area under fixed or Courant stepping, with
/// or without precipitation, and the curve-number loss records of a fixed-step plan without
/// percent impervious. `unqualified_loss` is any other infiltration layer or clock.
fn restart_write_refusal(
    fully_implicit: bool,
    unqualified_loss: bool,
    additional_outputs: bool,
) -> Option<&'static str> {
    if !fully_implicit {
        Some("2D restart output requires theta = 1")
    } else if unqualified_loss {
        Some(
            "2D restart output with an infiltration layer other than curve number without \
             percent impervious on a fixed step",
        )
    } else if additional_outputs {
        Some("2D restart output with additional output variables is unqualified")
    } else {
        None
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::forcing::tests::two_cell_area;
    use fast_unsteady_linalg::skyline::SkylineSolver;

    #[test]
    fn a_distinct_warmup_theta_needs_a_known_count_and_no_reach() {
        for coupled in [false, true] {
            let accepts = |theta, warm, hours, steps| {
                accepts_warmup_theta(theta, warm, hours, steps, coupled)
            };
            assert!(accepts(0.6, 1.0, 0.0, Some(0)));
            assert!(accepts(0.6, 0.6, 1.0, Some(5)));
            // Warm-up steps of their own theta, in the ramp and in the combined steps.
            assert_eq!(accepts(0.6, 1.0, 1.0, Some(0)), !coupled);
            assert_eq!(accepts(0.6, 1.0, 0.0, Some(1)), !coupled);
            assert!(!accepts(0.6, 1.0, 0.0, None));
            assert!(!accepts(0.6, f64::NAN, 0.0, Some(0)));
            assert!(!accepts(0.6, 1.1, 0.0, Some(0)));
        }
    }

    /// A restart file holds more than this reader restores: each of these refuses by name.
    #[test]
    fn a_restart_start_refuses_state_and_controls_it_does_not_restore() {
        assert_eq!(restart_refusal(true, false, false), None);
        let reason = restart_refusal(false, false, false).unwrap();
        assert!(reason.contains("theta"), "{reason}");
        let reason = restart_refusal(true, true, false).unwrap();
        assert!(reason.contains("infiltration"), "{reason}");
        let reason = restart_refusal(true, false, true).unwrap();
        assert!(reason.contains("additional output"), "{reason}");
    }

    /// The writer refuses what it cannot encode exactly, each by name.
    #[test]
    fn a_restart_write_refuses_state_it_cannot_encode() {
        assert_eq!(restart_write_refusal(true, false, false), None);
        for (args, word) in [
            ((false, false, false), "theta"),
            ((true, true, false), "infiltration"),
            ((true, false, true), "additional output"),
        ] {
            let reason = restart_write_refusal(args.0, args.1, args.2).unwrap();
            assert!(reason.contains(word), "{reason}");
        }
    }

    /// A file's loss state must match the plan's loss layer, both ways.
    #[test]
    fn a_restart_loss_state_must_match_the_plans_infiltration_layer() {
        assert_eq!(restart_loss_mismatch(false, false), None);
        assert_eq!(restart_loss_mismatch(true, true), None);
        assert!(
            restart_loss_mismatch(true, false)
                .unwrap()
                .contains("no infiltration")
        );
        assert!(
            restart_loss_mismatch(false, true)
                .unwrap()
                .contains("no loss state")
        );
    }

    #[test]
    fn ic_point_levels_raise_cells_and_refuse_a_level_below_the_start() {
        let area = two_cell_area();
        let mesh = &area.mesh;
        let bed = f64::from(mesh.cells[0].minimum_elevation);
        let mut stage = vec![bed; 2];
        let above = (bed + 2.0) as f32;
        apply_point_levels(mesh, &mut stage, &[above, f32::NAN]).unwrap();
        assert_eq!(stage, [f64::from(above), bed]);
        // A level under the bed leaves a dry cell dry.
        let mut dry = vec![bed; 2];
        apply_point_levels(mesh, &mut dry, &[(bed - 5.0) as f32, f32::NAN]).unwrap();
        assert_eq!(dry, [bed, bed]);
        let mut pooled = vec![bed + 3.0; 2];
        let reason = apply_point_levels(mesh, &mut pooled, &[above, f32::NAN]).unwrap_err();
        assert!(reason.starts_with(INITIAL_CONDITIONS_KEY), "{reason}");
        assert!(reason.contains("below"), "{reason}");
    }

    #[test]
    fn no_bridge_plan_skips_the_profile_stride_check() {
        // Chippewa p02: 10 min profiles are not a multiple of the 30 min base output.
        let dss = DssIntervals {
            hydrograph_seconds: 600,
            profile_seconds: 600,
        };
        assert!(bridge_profile_stride(&dss, 1800).is_err());
        let mut tree = ResultsTree::default();
        add_area_bridges(&mut tree, &[], &dss, 1800).unwrap();
        assert!(tree.groups.is_empty() && tree.datasets.is_empty());
    }

    #[test]
    fn river_exchange_never_selects_the_independent_area_summary() {
        let mut model = flow_model(0, 0);
        assert_eq!(model.independent_acres(true), None);
        model.geometry.areas.push(two_cell_area());
        assert!(model.independent_acres(true).unwrap() > 0.0);
        assert_eq!(model.independent_acres(false), None);
    }

    #[test]
    fn shared_boundary_names_include_derived_datasets_and_internal_lines() {
        let check = |external: &[&str], internal: &[&str]| {
            check_shared_boundary_names(external.iter().copied(), internal.iter().copied())
        };
        assert!(check(&["Out", "Out"], &[]).is_err());
        assert!(check(&["Out", "Out - Stage per Face"], &[]).is_err());
        assert!(check(&["Out"], &["Out - Flow per Face"]).is_err());
        assert!(check(&["Out"], &["Out"]).is_err());
        assert!(check(&["Mid - Flow per Cell"], &["Mid"]).is_err());
        assert!(check(&[], &["Mid - Stage per Face", "Mid"]).is_err());
        assert!(
            check(
                &["Out", "Mid - Flow per Face"],
                &["Mid", "Out - Flow per Cell"]
            )
            .is_ok()
        );
    }

    #[test]
    fn area_warmup_prescribes_fd_stage_only_if_supplied() {
        let model = Model {
            geometry: Geometry {
                areas: vec![two_cell_area()],
            },
            additional: Default::default(),
            cell_velocity_omitted: None,
            gravity: 32.174,
            precipitation: None,
            area_records: Vec::new(),
            precipitation_group: false,
            unramped_area_flow: false,
            infiltration: vec![None],
            evapotranspiration: None,
            pool_connection: None,
            mesh_links: Vec::new(),
            same_mesh_links: Vec::new(),
            bridges: Vec::new(),
            bridge_trial: false,
            #[cfg(feature = "gpu-amg")]
            device_areas: Default::default(),
            bridge_structure_cells: Vec::new(),
            initial_elevations: vec![None],
            point_levels: Vec::new(),
            restart: None,
            prior: None,
            restart_targets: Vec::new(),
            reference_locations: Vec::new(),
            connection_warmup_steps: 0,
            plan_warmup_count: 0,
            write_warmup: false,
            unverified_first_row: false,
            strict_volume: false,
            substep: None,
            hydraulic_threads: 1,
            native_courant: None,
            calibration: None,
            ruleset: RuleSet::Hecras70,
            corrections: Default::default(),
            rules: Default::default(),
            gate_flow_tolerance: None,
            redo_halvings: 0,
            boundaries: vec![Vec::new()],
            internal_lines: Vec::new(),
            areas: vec![AreaControls {
                step: StepControls {
                    seconds: 1.0,
                    theta: 1.0,
                    stage_tolerance: 0.01,
                    volume_tolerance: 0.01,
                    max_iterations: 20,
                    native_iteration_cap: false,
                    native_partial_structure_seeds: false,
                },
                warm_theta: 1.0,
                warm_seconds: 4,
                warm_step_seconds: 1.0,
                ramp_fraction: 0.5,
            }],
            start: 0,
            end: 0,
            output_seconds: 1,
            base_step: 1.into(),
        };
        let cold = model
            .start_area(0, 1, Box::new(SkylineSolver::new()), true, None, None)
            .unwrap();
        assert_eq!(cold.state.stage, [100.0, 100.5]);
        assert_eq!(cold.state.discharge, [0.0; 3]);
        let mapped = model
            .start_area_with_initial_fd_stage(
                0,
                1,
                Box::new(SkylineSolver::new()),
                true,
                None,
                None,
                1.0,
                Some(MappedStage {
                    faces: &[0],
                    elevation_ft: 101.5,
                }),
            )
            .unwrap();
        assert!(mapped.state.stage[0] > cold.state.stage[0]);
        assert_eq!(
            mapped.forcing.ghost_stage_at_face(0, mapped.state.stage[0]),
            101.5
        );
        assert!(mapped.output.boundaries.is_empty());
        assert_eq!(mapped.volume.flux_in, 0.0);
        assert_eq!(mapped.volume.flux_out, 0.0);
    }

    fn inflow_line(energy_slope: f64) -> BoundaryLine {
        let faces = [0, 1].map(|index| crate::boundary::BoundaryFace {
            index,
            fraction: 1.0,
        });
        BoundaryLine {
            name: "Inflow".into(),
            kind: BoundaryKind::Flow {
                series: crate::boundary::Hydrograph::from_points(vec![0.0, 1.0], vec![50.0, 80.0]),
                energy_slope,
            },
            faces: faces.to_vec(),
        }
    }

    /// A one-area plan without a connection, with one inflow line.
    pub(crate) fn flow_model(warm_seconds: i64, plan_warmup_count: usize) -> Model {
        Model {
            geometry: Geometry {
                areas: vec![two_cell_area()],
            },
            precipitation: None,
            area_records: Vec::new(),
            precipitation_group: false,
            unramped_area_flow: false,
            infiltration: vec![None],
            evapotranspiration: None,
            pool_connection: None,
            mesh_links: Vec::new(),
            same_mesh_links: Vec::new(),
            bridges: Vec::new(),
            bridge_trial: false,
            #[cfg(feature = "gpu-amg")]
            device_areas: Default::default(),
            bridge_structure_cells: Vec::new(),
            initial_elevations: vec![None],
            point_levels: Vec::new(),
            restart: None,
            prior: None,
            restart_targets: Vec::new(),
            reference_locations: Vec::new(),
            connection_warmup_steps: 0,
            plan_warmup_count,
            write_warmup: false,
            unverified_first_row: false,
            strict_volume: false,
            substep: None,
            hydraulic_threads: 1,
            native_courant: None,
            calibration: None,
            ruleset: RuleSet::Hecras70,
            additional: Default::default(),
            cell_velocity_omitted: None,
            gravity: 32.174,
            corrections: Default::default(),
            rules: Default::default(),
            gate_flow_tolerance: None,
            redo_halvings: 0,
            boundaries: vec![vec![inflow_line(0.001)]],
            internal_lines: Vec::new(),
            areas: vec![AreaControls {
                step: StepControls {
                    seconds: 1.0,
                    theta: 1.0,
                    stage_tolerance: 0.01,
                    volume_tolerance: 0.01,
                    max_iterations: 20,
                    native_iteration_cap: false,
                    native_partial_structure_seeds: false,
                },
                warm_theta: 1.0,
                warm_seconds,
                warm_step_seconds: 1.0,
                ramp_fraction: 0.5,
            }],
            start: 0,
            end: 0,
            output_seconds: 1,
            base_step: 1.into(),
        }
    }

    pub(crate) fn area_rain_and_curve_number_model() -> Model {
        let mut model = flow_model(0, 0);
        let start_date = "01Jan2000 00:00:00";
        model.start = parse_datetime(start_date).unwrap();
        model.end = model.start + 6 * 3600;
        model.output_seconds = 1800;
        model.base_step = 1800.into();
        model.areas[0].step.seconds = 1800.0;
        model.boundaries[0].clear();
        model.precipitation = Some(
            GriddedRain::read_area_hydrograph(
                precipitation_hydrograph::AreaPrecipitation {
                    area: model.geometry.areas[0].name.clone(),
                    start_date: start_date.into(),
                    ordinates: vec![[0.0, 0.0], [0.125, 2.0]],
                },
                &model.geometry,
                model.start,
            )
            .unwrap(),
        );
        // Two inches stay below the CN 50 cell's five-inch initial abstraction. The CN
        // 100 cell has zero retention, so all of its rainfall reaches the surface.
        model.infiltration[0] = Some(Arc::new(InfiltrationLoss::fully_pervious_curve_numbers(&[
            50.0, 100.0,
        ])));
        model
    }

    #[test]
    fn a_later_area_record_date_does_not_shift_compiled_ordinates() {
        let model = area_rain_and_curve_number_model();
        for read in [
            GriddedRain::read_area_hydrograph,
            GriddedRain::read_area_hydrograph_constant_rate,
        ] {
            let record = precipitation_hydrograph::AreaPrecipitation {
                area: model.geometry.areas[0].name.clone(),
                start_date: "01Jan2000 00:30:00".into(),
                ordinates: vec![[0.0, 0.0], [1.0 / 24.0, 0.5]],
            };
            let rain = read(record, &model.geometry, model.start).unwrap();
            let mut state = rain.state(0);
            let mut rates = [0.0; 2];
            rain.step_rates(0, &mut state, 0.0, 0.5, 1800.0, &mut rates)
                .unwrap();
            assert!((rates[0] * 43_200.0 - 0.5).abs() < 1e-6);
            rain.step_rates(0, &mut state, 1.0, 1.5, 1800.0, &mut rates)
                .unwrap();
            assert_eq!(rates, [0.0; 2]);
        }
    }

    #[test]
    fn fixed_step_area_rain_and_curve_number_preserve_depth_accounting() {
        // Exercise the shared fixed-step kernel without changing bundle admission for this form.
        let model = area_rain_and_curve_number_model();
        let result = model
            .run_fixed_step_outputs(|| Box::new(SkylineSolver::new()), model.output_seconds)
            .unwrap();
        let area = &result.areas[0];
        let gross = area
            .cumulative_precipitation_inches
            .chunks_exact(area.cell_count);
        let losses = area
            .cumulative_infiltration_inches
            .chunks_exact(area.cell_count);
        let excess = area.cumulative_excess_inches.chunks_exact(area.cell_count);
        assert_eq!([gross.len(), losses.len(), excess.len()], [13; 3]);
        for (row, ((gross, losses), excess)) in gross.zip(losses).zip(excess).enumerate() {
            let expected = row.min(6) as f32 / 3.0;
            for cell in 0..2 {
                assert!((gross[cell] - expected).abs() < 1e-6);
                assert!((gross[cell] - losses[cell] - excess[cell]).abs() < 1e-6);
            }
            assert!(excess[0].abs() < 1e-6);
            assert!(losses[1].abs() < 1e-6);
        }
        let [_, excess_inches] = area.volume_accounting.precipitation_excess.unwrap();
        assert!((excess_inches - 1.0).abs() < 1e-6);
    }

    /// Evapotranspiration empties a shallow cell and no more, draws the rest of its potential
    /// from the soil only while no rain falls, and books the water it took as a loss of storage.
    #[test]
    fn evapotranspiration_takes_standing_water_then_soil_water() {
        let mut model = area_rain_and_curve_number_model();
        // No rain infiltrates (zero initial deficit, zero rate); the soil can dry by 5 in.
        model.infiltration[0] = Some(Arc::new(InfiltrationLoss::fully_pervious_deficit_constant(
            &[[0.0, 5.0, 0.0], [0.0, 5.0, 0.0]],
        )));
        model.evapotranspiration = Some(Evapotranspiration::from_inches_per_hour(0.5));
        let rain = model.precipitation.as_ref().unwrap();
        let mut area = model
            .start_area(0, 1, Box::new(SkylineSolver::new()), true, None, None)
            .unwrap();
        // Both cells dry: the rain's excess is whole and nothing evaporates under it.
        for (z, cell) in area
            .state
            .stage
            .iter_mut()
            .zip(&model.geometry.areas[0].mesh.cells)
        {
            *z = f64::from(cell.minimum_elevation);
        }
        area.rain_sources(rain, 0, 0.0, 0.5, 1800.0).unwrap();
        assert!(area.sources.iter().all(|&rate| rate > 0.0));
        let drying = area.evapotranspiration.as_ref().unwrap();
        assert_eq!([&drying.step[..], &drying.soil[..]], [&[0.0; 2][..]; 2]);
        area.loss.as_mut().unwrap().accept_trial();
        // After the storm the potential, 0.25 in per half hour, is the soil's where the cell is
        // dry and the water's where it is deep.
        area.state.stage[1] += 1.0;
        area.rain_sources(rain, 0, 4.0, 4.5, 1800.0).unwrap();
        let drying = area.evapotranspiration.as_ref().unwrap();
        let potential = 0.25 / 12.0;
        assert_eq!(drying.step[0], 0.0);
        assert!((drying.soil[0] * 1800.0 - potential).abs() < 1e-15);
        assert!((drying.step[1] - potential).abs() < 1e-15);
        assert_eq!(drying.soil[1], 0.0);
        assert_eq!(area.sources[0], 0.0);
        assert!((area.sources[1] * 1800.0 + potential).abs() < 1e-15);

        // The whole run keeps its volume balance, and the reported depth never falls.
        let result = model
            .run_fixed_step_outputs(|| Box::new(SkylineSolver::new()), model.output_seconds)
            .unwrap();
        let output = &result.areas[0];
        let rows: Vec<_> = output
            .cumulative_evapotranspiration_inches
            .chunks_exact(output.cell_count)
            .collect();
        assert_eq!(rows.len(), 13);
        assert!(
            rows.windows(2)
                .all(|w| w[0][0] <= w[1][0] && w[0][1] <= w[1][1])
        );
        assert!(rows[12][..2].iter().any(|&depth| depth > 0.0));
        assert!(output.volume_accounting.error_percent < 0.1);
    }

    /// Two slabs handed a state file, and a full run with the mid-run state injected, end on
    /// the same bits as the sequential Courant run (a byte-exact restart).
    #[test]
    fn slab_checkpoints_restart_the_courant_run_bitwise() {
        use super::slab::{Checkpoints, Slab, Snapshot};
        let mut model = area_rain_and_curve_number_model();
        model.base_step = 60.into();
        model.output_seconds = 3600;
        model.areas[0].step.seconds = 60.0;
        model.native_courant = Some(NativeCourantControls {
            minimum: 0.45,
            maximum: 1.5,
            count_to_double: 5,
            max_doublings: 2,
            max_halvings: 2,
        });
        let directory =
            std::env::temp_dir().join(format!("fast-unsteady-slab-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let run = |checkpoints: &Checkpoints| {
            model
                .run_native_courant_with(
                    || Box::new(SkylineSolver::new()),
                    3600,
                    3600,
                    false,
                    checkpoints,
                )
                .unwrap()
        };

        let full = run(&Checkpoints {
            dump: Some((directory.clone(), vec![3.0, 6.0])),
            ..Checkpoints::default()
        });
        assert!(full.is_some());
        // Ticks of the dumps: 60 s steps with two halvings give 15 s ticks.
        let dump = |hour: i64| std::fs::read(directory.join(format!("state-{}.bin", hour * 240)));
        let (middle, end) = (dump(3).unwrap(), dump(6).unwrap());

        let slab = |state_in: Option<&str>, out: &str, end_hours: Option<f64>| Checkpoints {
            slab: Some(Slab {
                state_in: state_in.map(|name| directory.join(name)),
                state_out: directory.join(out),
                start_hours: state_in.map(|_| 3.0),
                end_hours,
            }),
            ..Checkpoints::default()
        };
        assert!(run(&slab(None, "a.bin", Some(3.0))).is_none());
        assert!(run(&slab(Some("a.bin"), "b.bin", None)).is_none());
        assert_eq!(std::fs::read(directory.join("a.bin")).unwrap(), middle);
        assert_eq!(std::fs::read(directory.join("b.bin")).unwrap(), end);
        let decoded = Snapshot::decode(&end).unwrap();
        assert_eq!(decoded.encode(), end);

        // A full run that replaces its 3 h state with the slab's reaches the same 6 h bits.
        let injected = directory.join("injected");
        let restarted = run(&Checkpoints {
            dump: Some((injected.clone(), vec![6.0])),
            inject: vec![(3.0, directory.join("a.bin"))],
            ..Checkpoints::default()
        });
        assert!(restarted.is_some());
        assert_eq!(
            std::fs::read(injected.join(format!("state-{}.bin", 6 * 240))).unwrap(),
            end
        );
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn warm_up_rain_is_stored_in_the_cells() {
        let mut model = area_rain_and_curve_number_model();
        model.infiltration[0] = None;
        let mut area = model
            .start_area(0, 1, Box::new(SkylineSolver::new()), true, None, None)
            .unwrap();
        let (before, rate, seconds) = (area.storage(), 0.01, 30.0);
        area.warm_rain(rate, seconds).unwrap();
        let rained: f64 = area
            .geometry
            .mesh
            .cells
            .iter()
            .take(area.sources.len())
            .map(|cell| rate * seconds * f64::from(cell.surface_area))
            .sum();
        area.state = area.advance(0.0, seconds, Some(1.0), &[]).unwrap();
        let stored = area.storage() - before;
        assert!((stored / rained - 1.0).abs() < 0.01, "{stored} of {rained}");
        let total = &area.rain.as_ref().unwrap().total;
        assert!(
            total
                .iter()
                .all(|&depth| (depth - rate * seconds).abs() < 1e-12)
        );
    }

    /// Rain of the combined warm-up reaches the loss layer first (HEC-RAS 7.0.2 on a 138k-cell
    /// derivative with curve number 70).
    #[test]
    fn a_loss_layer_takes_its_part_of_the_warm_up_rain() {
        let mut model = area_rain_and_curve_number_model();
        model.boundaries[0].clear();
        let mut area = model
            .start_area(0, 1, Box::new(SkylineSolver::new()), true, None, None)
            .unwrap();
        let (rate, seconds) = (0.001, 30.0);
        area.warm_rain(rate, seconds).unwrap();
        // Curve number 50 holds the 0.36 in; curve number 100 lets all of it through.
        assert_eq!(area.sources[0], 0.0);
        let through = rate * f64::from(area.geometry.mesh.cells[1].surface_area);
        assert!((area.sources[1] / through - 1.0).abs() < 1e-6);
        let taken: Vec<f64> = area.loss.as_ref().unwrap().cumulative_depth_ft().collect();
        assert!((taken[0] - rate * seconds).abs() < 1e-9, "{taken:?}");
        assert!(taken[1].abs() < 1e-9, "{taken:?}");
        let total = &area.rain.as_ref().unwrap().total;
        assert!(
            total
                .iter()
                .all(|&depth| (depth - rate * seconds).abs() < 1e-12)
        );
    }

    /// The boundary file's fields are nine columns wide after `=`.
    #[test]
    fn the_warm_up_count_is_read_from_the_boundary_file() {
        let text = "Theta Warmup=     1.0\r\nNumber Warmup Steps=      100\r\nDtIC=0\r\n";
        assert_eq!(warmup_count_line(text), Some("100"));
        assert_eq!(warmup_count_line("Theta Warmup=1\n"), None);
    }

    #[test]
    fn retried_area_rain_step_preserves_accepted_curve_number_state() {
        let model = area_rain_and_curve_number_model();
        let rain = model.precipitation.as_ref().unwrap();
        let mut area = model
            .start_area(0, 1, Box::new(SkylineSolver::new()), true, None, None)
            .unwrap();
        let snapshot = area.rain.as_ref().unwrap().state.clone();
        area.rain_sources(rain, 0, 0.0, 3.0, 10800.0).unwrap();
        assert!(area.volume.source_volume == 0.0);
        assert!(
            area.loss
                .as_ref()
                .unwrap()
                .cumulative_depth_ft()
                .all(|d| d == 0.0)
        );

        area.rain.as_mut().unwrap().state = snapshot;
        area.rain_sources(rain, 0, 0.0, 0.5, 1800.0).unwrap();
        let loss = area.loss.as_mut().unwrap();
        loss.accept_trial();
        let depth: Vec<_> = loss.cumulative_infiltration_inches().collect();
        let runoff: Vec<_> = loss.cumulative_excess_ft().map(|d| d * 12.0).collect();
        assert!((depth[0] - 1.0 / 3.0).abs() < 1e-6);
        assert!(depth[1].abs() < 1e-6);
        assert!(runoff[0].abs() < 1e-6);
        assert!((runoff[1] - 1.0 / 3.0).abs() < 1e-6);
    }

    /// Steps of unequal length, as Courant control takes them, through an area record under the
    /// constant-rate evaluation and the curve-number loss: the gross depth books the record's
    /// depth, and each cell's gross depth splits into infiltration and excess without a gap.
    #[test]
    fn courant_steps_with_area_rain_and_curve_number_conserve_depth() {
        let mut model = area_rain_and_curve_number_model();
        // Two three-hour periods of 1.5 and 0.5 in, below the CN 50 cell's initial abstraction.
        model.precipitation = Some(
            GriddedRain::read_area_hydrograph_constant_rate(
                precipitation_hydrograph::AreaPrecipitation {
                    area: model.geometry.areas[0].name.clone(),
                    start_date: "01Jan2000 00:00:00".into(),
                    ordinates: vec![[0.0, 0.0], [0.125, 1.5], [0.25, 0.5]],
                },
                &model.geometry,
                model.start,
            )
            .unwrap(),
        );
        let rain = model.precipitation.as_ref().unwrap();
        let mut area = model
            .start_area(0, 1, Box::new(SkylineSolver::new()), true, None, None)
            .unwrap();
        let (mut begin, mut gross_ft) = (0.0_f64, 0.0_f64);
        for seconds in [4800.0_f64, 6000.0, 7200.0, 3600.0] {
            let end = begin + seconds / 3600.0;
            area.rain_sources(rain, 0, begin, end, seconds).unwrap();
            gross_ft += area.rain.as_ref().unwrap().step[0];
            area.loss.as_mut().unwrap().accept_trial();
            begin = end;
        }
        assert!((gross_ft * 12.0 - 2.0).abs() < 1e-5, "{gross_ft}");
        let loss = area.loss.as_mut().unwrap();
        let infiltrated: Vec<_> = loss.cumulative_infiltration_inches().collect();
        let excess: Vec<_> = loss.cumulative_excess_ft().map(|d| d * 12.0).collect();
        for (&infiltration, &runoff) in infiltrated.iter().zip(&excess) {
            assert!((f64::from(infiltration) + runoff - 2.0).abs() < 1e-5);
        }
        assert!((infiltrated[0] - 2.0).abs() < 1e-5 && excess[0].abs() < 1e-5);
        assert!(infiltrated[1].abs() < 1e-5 && (excess[1] - 2.0).abs() < 1e-5);
    }

    /// Total and per-face flows of the inflow line on the first output row.
    fn first_row(warm_seconds: i64, count: usize, unverified: bool) -> (f32, Vec<f32>) {
        let mut model = flow_model(warm_seconds, count);
        model.unverified_first_row = unverified;
        let solver = Box::new(SkylineSolver::new());
        let mut run = model.start_area(0, 1, solver, true, None, None).unwrap();
        run.record(true, false).unwrap();
        let line = &run.output.boundaries[0];
        (line.base.total[0][1], line.base.flows.clone())
    }

    #[test]
    fn the_first_row_reports_the_start_value_or_zero_as_the_plan_inputs_set() {
        // 0 on the line and +0.0 on every face: with no warmup steps and a ramp that takes no
        // solve, and, unless asked, with warmup steps (no retained result covers them).
        for (ramp, count, unverified) in
            [(1, 0, false), (1, 0, true), (0, 20, false), (1, 20, false)]
        {
            let (total, flows) = first_row(ramp, count, unverified);
            assert_eq!(total.to_bits(), 0, "ramp {ramp} count {count}");
            assert!(flows.iter().all(|flow| flow.to_bits() == 0));
        }
        // No warmup steps and a zero ramp report the unramped start value (HEC-RAS 7.0.2 on the
        // m012k benchmark mesh); asked for, so do warmup steps.
        for (ramp, count, unverified) in [(0, 0, false), (0, 0, true), (0, 20, true), (1, 20, true)]
        {
            let (total, _) = first_row(ramp, count, unverified);
            assert!(
                (total - 50.0).abs() < 1e-3,
                "ramp {ramp} count {count}: {total}"
            );
        }
    }

    /// Stages per face, line stage and mesh water surface of the first row of a dry area with one
    /// boundary line, no warm-up steps and no ramp.
    fn dry_first_row(kind: BoundaryKind) -> (Vec<f32>, f32, Vec<f32>) {
        let mut model = flow_model(0, 0);
        let area = &mut model.geometry.areas[0];
        // Face 0 stands 0.5 ft above the bed of its cell.
        area.edit().0.faces[0].minimum_elevation = 100.5;
        model.boundaries[0][0].kind = kind;
        let solver = Box::new(SkylineSolver::new());
        let mut run = model.start_area(0, 1, solver, true, None, None).unwrap();
        run.record(true, false).unwrap();
        let line = &run.output.boundaries[0].base;
        let water = run.output.water_surface.clone();
        (line.stages.clone(), line.total[0][0], water)
    }

    /// HEC-RAS 7.0.2 on a dry start (Chippewa_2D with flow and stage lines, and two rain plans of
    /// 292,000 and 820,000 cells): a flow line reports its cells' beds, also below the face
    /// inverts; a stage line that does not use its initial stage is not applied yet and reports
    /// the face inverts, however far the hydrograph is from them.
    #[test]
    fn a_dry_start_reports_beds_on_a_flow_line_and_inverts_on_a_stage_line() {
        let series =
            |value| crate::boundary::Hydrograph::from_points(vec![0.0, 1.0], vec![value, value]);
        let (stages, line, _) = dry_first_row(BoundaryKind::Flow {
            series: series(0.0),
            energy_slope: 0.001,
        });
        assert_eq!((stages, line), (vec![100.0, 100.5], 100.0));
        for level in [60.0, 148.0] {
            let (stages, line, water) = dry_first_row(BoundaryKind::Stage {
                series: series(level),
                use_initial_stage: false,
            });
            assert_eq!((stages, line), (vec![100.5, 100.5], 100.5), "{level}");
            assert_eq!(water, [100.0, 100.5, 100.5, 100.5], "{level}");
        }
    }

    #[test]
    fn the_first_day_follows_the_plan_count() {
        let day = |count, unverified| {
            let mut model = flow_model(0, count);
            model.unverified_first_row = unverified;
            model.start_day().to_bits()
        };
        let minus = (-0.0_f64).to_bits();
        assert_eq!(day(0, false), minus);
        assert_eq!(day(0, true), minus);
        // No connection: +0 only when asked for.
        assert_eq!(day(20, false), minus);
        assert_eq!(day(20, true), 0.0_f64.to_bits());
    }

    #[test]
    fn a_line_the_first_row_cannot_split_stops_the_run() {
        // A negative energy slope has no Manning stage. The reader refuses it, so it is put in
        // after the start of the run, which splits the line with the good slope.
        let bad = [inflow_line(-0.001)];
        let mut model = flow_model(0, 20);
        model.unverified_first_row = true;
        let solver = Box::new(SkylineSolver::new());
        let mut run = model.start_area(0, 1, solver, true, None, None).unwrap();
        run.forcing = FaceForcing::new(&model.geometry.areas[0], &bad).unwrap();
        let err = run.record(true, false).unwrap_err();
        assert!(err.starts_with("first output row: "), "{err}");
        assert!(err.contains("no Manning stage"), "{err}");
    }

    #[test]
    fn reader_admits_at_most_one_separately_qualified_option() {
        for code in 0..8u8 {
            let (direct, allow_breach, bridge_trial) =
                (code & 1 != 0, code & 2 != 0, code & 4 != 0);
            let requested = u8::from(direct) + u8::from(allow_breach) + u8::from(bridge_trial);
            let result = reader_options_admitted(direct, allow_breach, bridge_trial);
            if requested <= 1 {
                assert!(result.is_ok(), "{direct} {allow_breach} {bridge_trial}");
                continue;
            }
            let refused = result.unwrap_err();
            let expected = if direct && allow_breach {
                "direct reach-end reading does not admit breach routing"
            } else {
                "the 2D bridge trial does not admit"
            };
            assert!(refused.contains(expected), "{refused}");
        }
    }

    /// BaldEagle p03 (20 h, fraction 0.1, 30 s) and Weise (0.03 h, fraction 0.5, 1 s), HEC-RAS
    /// 7.0.2: the product of time and fraction stays in double precision. Rounded to float32 it is
    /// 2.0 h on p03, and steps such as 1, 9 and 32 get the next float32 up.
    #[test]
    fn the_ramp_weight_rounds_once() {
        let fraction = f64::from(0.1_f32);
        let hours = ramp_hours(20 * 3600, fraction);
        assert_eq!(hours, 20.0 * fraction);
        assert_ne!(hours, f64::from(hours as f32));
        for (step, bits) in [(1, 0x3b88_8888), (9, 0x3d19_9999), (32, 0x3e08_8888)] {
            assert_eq!(
                ramp_weight(step, 30.0, hours).to_bits(),
                bits,
                "step {step}"
            );
        }
        let rounded_product =
            |step: usize| (step as f64 * 30.0 / 3600.0 / f64::from(hours as f32)) as f32;
        let rounded_steps = |step: usize| step as f32 * (30.0_f64 / 3600.0) as f32 / hours as f32;
        let differs = |other: &dyn Fn(usize) -> f32| {
            (1..240)
                .filter(|&k| other(k) != ramp_weight(k, 30.0, hours))
                .count()
        };
        assert!(differs(&rounded_product) > 0);
        assert!(differs(&rounded_steps) > 0);
        assert_eq!(ramp_weight(240, 30.0, hours), 1.0);
        assert_eq!(ramp_weight(2400, 30.0, hours), 1.0);
        assert_eq!(ramp_weight(1, 30.0, 0.0), 1.0);

        // 108 s of ramp-up is 0.03_f32 h, not 0.03.
        assert_eq!(ramp_hours(108, 0.5), f64::from(0.03_f32) * 0.5);
        // BaldEagle p18, alone, 20 s: step 65 of a 1 h ramp at fraction 0.5 gives 722.22223 cfs of
        // its 1,000.
        assert_eq!(
            1000.0 * ramp_weight(65, 20.0, ramp_hours(3600, 0.5)),
            f32::from_bits(0x4434_8e39)
        );
    }

    #[test]
    fn area_warmup_steps_matches_native_q2d_icond_loop() {
        assert_eq!(area_warmup_steps(0, 20.0), 0);
        // BaldEagle 20 s fixed step: 1 h -> 179, 2 h -> 359.
        assert_eq!(area_warmup_steps(3600, 20.0), 179);
        assert_eq!(area_warmup_steps(7200, 20.0), 359);
        // Chippewa 0.01_f32 h warmup (~36 s) -> 100 steps.
        assert_eq!(area_warmup_steps(3600, f64::from(0.01_f32) * 3600.0), 100);
        // Chippewa Courant starting steps: 225/22 s -> 352, 225/7 s -> 111.
        assert_eq!(area_warmup_steps(3600, 225.0 / 22.0), 352);
        assert_eq!(area_warmup_steps(3600, 225.0 / 7.0), 111);
        // Kalamazoo River p52 (SWE-ELM): a 6 h ramp at the 10 s computation interval is one
        // step short of the quotient, as on diffusion wave.
        assert_eq!(area_warmup_steps(6 * 3600, 10.0), 2159);
    }

    /// A stored zero warm-up step (`UNET DtIC= 0`) ramps a standalone area at the computation
    /// interval. A missing, nonzero or non-numeric setting is not the zero form.
    #[test]
    fn a_stored_zero_warm_step_ramps_at_the_computation_interval() {
        let key = "1D-2D Warmup Time Step (hours)";
        let with = |value: Value| BTreeMap::from([(key.to_owned(), value)]);
        assert!(stored_zero_warm_step(&with(Value::Float(0.0))));
        assert!(stored_zero_warm_step(&with(Value::Int(0))));
        assert!(!stored_zero_warm_step(&BTreeMap::new()));
        assert!(!stored_zero_warm_step(&with(Value::Float(0.01))));
        assert!(!stored_zero_warm_step(&with(Value::Float(f64::NAN))));
        assert!(!stored_zero_warm_step(&with(Value::Text("0".into()))));
    }

    #[test]
    fn a_capped_warmup_setting_is_at_most_the_computation_interval() {
        assert_eq!(warm_step_setting(120.0, 20.0), 20.0);
        assert_eq!(warm_step_setting(15.0, 20.0), 15.0);
        // Capped, the area warms up as with the computation interval as its step.
        let capped = warm_step_setting(120.0, 20.0);
        assert_eq!(
            area_warmup_steps(7200, capped),
            area_warmup_steps(7200, 20.0)
        );
    }

    #[test]
    fn the_first_row_reports_cell_stages_for_an_unstepped_same_mesh_or_unramped_area() {
        // initial, flows at start, stepped, same-mesh, unramped start
        assert!(first_row_at_cell_stages(true, false, false, true, false));
        assert!(first_row_at_cell_stages(true, false, false, false, true));
        // An unconnected area with a ramp or warm-up steps keeps the stored stage.
        assert!(!first_row_at_cell_stages(true, false, false, false, false));
        // Later rows, a stepped area and a warm-up that sets the boundary flows keep it too.
        assert!(!first_row_at_cell_stages(false, false, false, true, true));
        assert!(!first_row_at_cell_stages(true, false, true, true, true));
        assert!(!first_row_at_cell_stages(true, true, false, true, true));
    }

    #[test]
    fn a_same_mesh_warm_step_is_taken_to_five_decimals_of_an_hour() {
        // 30 s stored to six decimals runs as 0.00833 h = 29.988 s (float32 widened, as read).
        let stored = f64::from(0.008333_f32);
        let hours = same_mesh_warm_step_hours(stored);
        assert_eq!(hours, 0.00833);
        assert_eq!((hours * 3600.0) as f32, 29.988_f32);
        // A setting of at most five decimals is kept as stored (float32 widened), so the 36 s
        // value keeps its 100 area warm-up steps.
        let stored_short = f64::from(0.01_f32);
        let short = same_mesh_warm_step_hours(stored_short);
        assert_eq!(short, stored_short);
        assert_eq!(area_warmup_steps(3600, short * 3600.0), 100);
        assert_eq!(
            same_mesh_warm_step_hours(f64::from(0.00556_f32)),
            f64::from(0.00556_f32)
        );
        // A setting that rounds to zero is kept as stored; negative and zero never reach here.
        assert_eq!(same_mesh_warm_step_hours(4.0e-6), 4.0e-6);
    }

    #[test]
    fn rain_volume_order_follows_its_switch() {
        // Two cells of half an ulp each: summed first they move the total by one ulp; added
        // one at a time each rounds away.
        let half_ulp = f64::EPSILON / 2.0;
        let sources = [half_ulp, half_ulp];
        let (mut summed, mut ordered) = (1.0, 1.0);
        book_sources(&mut summed, &sources, 1.0, false);
        book_sources(&mut ordered, &sources, 1.0, true);
        assert_eq!(summed, 1.0 + f64::EPSILON);
        assert_eq!(ordered, 1.0);
        // A step without rain books nothing.
        let mut dry = 1.0;
        book_sources(&mut dry, &[0.0, 0.0], 30.0, true);
        assert_eq!(dry, 1.0);
    }

    #[test]
    fn cell_water_surface_error_and_face_courant_match_dw_step() {
        let mut model = flow_model(0, 0);
        model.end = 4;
        model.additional.cell_water_surface_error = true;
        model.additional.face_courant = true;
        let output = model
            .run_fixed_step_outputs(|| Box::new(SkylineSolver::new()), 1)
            .unwrap();
        let area = &output.areas[0];
        let mesh = &model.geometry.areas[0].mesh;
        let rows = output.times.len();
        assert_eq!(rows, 5);
        assert_eq!(area.cell_water_surface_error.len(), rows * area.cell_count);
        assert_eq!(area.face_courant.len(), rows * area.face_count);
        // Row 0 is zero everywhere.
        assert!(
            area.cell_water_surface_error[..area.cell_count]
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(
            area.face_courant[..area.face_count]
                .iter()
                .all(|&v| v == 0.0)
        );
        // Later rows have ghost cells zero, finite signed errors, and exact |V|*dt*inv_dist.
        let gradients = model.geometry.areas[0].gradients().unwrap();
        let dt = model.base_step.seconds();
        let mut any_nonzero_courant = false;
        for r in 1..rows {
            let err_row =
                &area.cell_water_surface_error[r * area.cell_count..(r + 1) * area.cell_count];
            assert!(err_row.iter().all(|v| v.is_finite()));
            for &ghost_err in &err_row[mesh.physical_cell_count..] {
                assert_eq!(ghost_err, 0.0, "ghost cell error must be zero");
            }
            let cfl_row = &area.face_courant[r * area.face_count..(r + 1) * area.face_count];
            let vel_row = &area.face_velocity[r * area.face_count..(r + 1) * area.face_count];
            for (face, (&cfl, &vel)) in cfl_row.iter().zip(vel_row).enumerate() {
                assert!(cfl.is_finite() && cfl >= 0.0);
                let expected =
                    (f64::from(vel).abs() * dt * gradients[face].inverse_distance) as f32;
                assert!(
                    (cfl - expected).abs() <= 1e-6 * (1.0 + expected),
                    "row {r} face {face}: got {cfl}, expected {expected}"
                );
                if cfl > 0.0 {
                    any_nonzero_courant = true;
                }
            }
        }
        assert!(
            any_nonzero_courant,
            "expected positive Face Courant after flow starts"
        );
    }
}
