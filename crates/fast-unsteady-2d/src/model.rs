//! Standalone DW prototype. The production capability gate still refuses 2D solves.

mod adaptive_run;
mod lateral;
pub use adaptive_run::{CourantOutput, StepCourant};
pub use lateral::{LateralCoupledModel, LateralCoupledOutput};

use crate::adaptive::NativeCourantControls;
use crate::boundary::{self, BoundaryKind, BoundaryLine};
pub use crate::coupling::ConnectionSample;
use crate::coupling::{PoolConnection, PoolRun, Series, warmup_outflow_fraction};
use crate::dw::{DiffusionWave, Step, StepControls};
use crate::forcing::FaceForcing;
use crate::geometry::{FlowArea, Geometry};
use crate::infiltration::{CurveNumberLoss, LossState};
use crate::mesh::Mesh;
use crate::mesh_connection::{CrestPiece, MeshConnection, MeshExchange};
use crate::precipitation::{GriddedRain, RainState};
use fast_unsteady_bundle::{Bundle, hdf::Value, ruleset::RuleSet};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::time::{Instant, axis, parse_datetime, parse_interval};
use fast_unsteady_results::twod::{
    AreaComputation, AreaIteration, AreaIterations, AreaSeries, AreaSummary, BoundarySeries,
    DssIntervals, Extremum, PoolResult, PoolVolume, add_area_summary, add_area_volume_attributes,
    add_base_computations, add_boundary_lines, add_coupled_run_summary,
    add_dss_hydrograph_computations, add_iterations, add_mesh_link, add_pool_connection,
    fixed_step_series,
};
use fast_unsteady_results::{ResultsTree, VolumeAccounting};
use std::collections::BTreeMap;
use std::sync::Arc;

const PLAN: &str = "Plan Data/Plan Parameters";
const INITIAL: &str = "Event Conditions/Unsteady/Initial Conditions";

#[derive(Debug)]
pub struct AreaControls {
    pub step: StepControls,
    pub warm_seconds: i64,
    pub warm_step_seconds: f64,
    pub ramp_fraction: f64,
}

#[derive(Debug)]
pub struct Model {
    pub geometry: Geometry,
    pub precipitation: Option<GriddedRain>,
    infiltration: Vec<Option<CurveNumberLoss>>,
    pub(crate) pool_connection: Option<PoolConnection>,
    mesh_links: Vec<MeshLink>,
    /// Authored initial water surface of each area (`Initial Storage Elev`), if any.
    initial_elevations: Vec<Option<f32>>,
    pub(crate) connection_warmup_steps: usize,
    pub native_courant: Option<NativeCourantControls>,
    /// The HEC-RAS release whose rules the run follows (docs/rulesets.md).
    pub ruleset: RuleSet,
    /// Opt-in corrections of native defects (docs/native-defects.md); none by default.
    pub corrections: crate::corrections::Corrections,
    pub boundaries: Vec<Vec<BoundaryLine>>,
    pub areas: Vec<AreaControls>,
    pub start: Instant,
    pub end: Instant,
    pub output_seconds: i64,
    pub base_step_seconds: i64,
}

/// A gated ogee connection between two 2D areas, evaluated explicitly each step.
#[derive(Debug)]
struct MeshLink {
    connection: MeshConnection,
    pieces: Vec<CrestPiece>,
    schedule: Series,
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
        let culverts = h.compound_number(attributes, "Culvert Groups")?;
        let sidecar =
            std::fs::read(&bundle.summary.boundary_sidecar.path).map_err(|e| e.to_string())?;
        let sidecar = String::from_utf8_lossy(&sidecar);
        links
            .into_iter()
            .map(|connection| {
                let id = names
                    .iter()
                    .position(|row| row[0] == connection.name)
                    .ok_or("two-mesh connection is missing from the structure table")?;
                if connection.weir_shape != "Ogee"
                    || (approach[id] / connection.design_head - 0.6).abs() > 1e-6
                    || culverts[id] != 0.0
                    || connection.gates.len() != 1
                {
                    return Err(format!(
                        "{}: two-mesh routing requires an ogee crest with approach ratio 0.6 \
                         and one sluice gate group",
                        connection.name
                    ));
                }
                let schedule = Series::gate(
                    &sidecar,
                    usize::try_from(connection.node_pointer)
                        .map_err(|_| "invalid connection node pointer")?,
                    &connection.gates[0].name,
                    connection.ruleset,
                )?;
                Ok(Self {
                    pieces: connection.crest_pieces()?,
                    connection,
                    schedule,
                })
            })
            .collect()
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
        // 171); crest faces keep theirs.
        let headwater = &self.connection.headwater;
        let gate_faces = self.connection.gates.iter().flat_map(|group| {
            group
                .openings
                .iter()
                .map(|opening| headwater.faces[headwater.interval(opening.station)])
        });
        runs[headwater.area]
            .forcing
            .zero_connection_velocities(gate_faces);
    }

    /// `previous` holds each area's stages at the start of the previous step: native reads
    /// the face water surfaces before this step updates them.
    fn exchange(
        &self,
        runs: &[AreaRun<'_>],
        previous: &[Vec<f64>],
        hour: f32,
    ) -> Result<MeshExchange, String> {
        let [hw, tw] = [&self.connection.headwater, &self.connection.tailwater].map(|s| s.area);
        self.connection.exchange(
            &self.pieces,
            self.schedule.at(hour),
            &runs[hw].state.stage,
            &runs[tw].state.stage,
            [&previous[hw], &previous[tw]],
        )
    }
}

/// Signed face transfers for each area.
type AreaFlows = Vec<Vec<(usize, f64)>>;

/// Per-area face transfers of every mesh link, scaled by the combined warmup fraction.
fn link_flows(
    links: &[MeshLink],
    runs: &[AreaRun<'_>],
    previous: &[Vec<f64>],
    hour: f32,
    fraction: f32,
) -> Result<(AreaFlows, Vec<MeshExchange>), String> {
    let mut flows = vec![Vec::new(); runs.len()];
    let mut exchanges = Vec::with_capacity(links.len());
    for link in links {
        let exchange = link.exchange(runs, previous, hour)?;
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
    pub water_surface: Vec<f32>,
    pub face_velocity: Vec<f32>,
    pub cell_count: usize,
    pub face_count: usize,
    pub computations: Vec<AreaComputation>,
    pub hydrograph_computations: Vec<AreaComputation>,
    /// DSS Adaptive Hydrograph Output rows (Courant stepping only).
    pub adaptive_computations: Vec<AreaComputation>,
    pub iterations: Vec<AreaIteration>,
    pub boundaries: Vec<BoundarySeries>,
    pub summary: Option<AreaSummary>,
    pub volume_accounting: VolumeAccounting,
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
    /// Gross cumulative rainfall per base-output row and cell, inches (empty without rain).
    pub cumulative_precipitation_inches: Vec<f32>,
}

impl AreaOutput {
    pub(crate) fn new(
        mesh: &Mesh,
        boundaries: &[BoundaryLine],
        rows: usize,
        summaries: bool,
    ) -> Self {
        Self {
            water_surface: Vec::with_capacity(rows * mesh.cells.len()),
            face_velocity: Vec::with_capacity(rows * mesh.faces.len()),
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
            summary: summaries.then(|| AreaSummary::new(mesh.cells.len(), mesh.faces.len())),
            volume_accounting: VolumeAccounting::default(),
            split_volume: [0.0; 4],
            external_volume: [0.0; 4],
            cumulative_infiltration_inches: Vec::new(),
            cumulative_excess_inches: Vec::new(),
            cumulative_precipitation_inches: Vec::new(),
        }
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
    pub pool_results: Option<PoolResult>,
    pub areas: Vec<AreaOutput>,
}

impl Model {
    /// Assemble the native-layout result tree from a fixed-step development run.
    pub fn fixed_step_result_tree(
        &self,
        bundle: &Bundle,
        output: &Output,
    ) -> Result<ResultsTree, String> {
        let dss = DssIntervals::read(bundle, self.base_step_seconds)?;
        let areas: Vec<_> = self
            .geometry
            .areas
            .iter()
            .zip(&output.areas)
            .map(|(area, result)| AreaSeries {
                name: &area.name,
                cell_count: result.cell_count,
                face_count: result.face_count,
                water_surface: &result.water_surface,
                face_velocity: &result.face_velocity,
            })
            .collect();
        // Warmup steps on the global clock (a storage pool, or the joint warmup of linked
        // meshes) carry the clock through negative times, so native's first day is +0.
        let initial_day = if output.pool_results.is_some()
            || (!self.mesh_links.is_empty() && self.connection_warmup_steps > 0)
        {
            0.0
        } else {
            -0.0
        };
        let mut tree = fixed_step_series(
            bundle,
            &output.times,
            &output.step_seconds,
            &areas,
            initial_day,
        )?;
        for (area, values) in areas.iter().zip(&output.areas) {
            add_base_computations(&mut tree, area.name, &values.computations);
            add_boundary_lines(&mut tree, area.name, &values.boundaries)?;
            let summary = values
                .summary
                .as_ref()
                .ok_or("fixed-step result tree requires recorded summaries")?;
            add_area_summary(&mut tree, area.name, summary)?;
            add_dss_hydrograph_computations(&mut tree, area.name, &values.hydrograph_computations);
            if !values.cumulative_precipitation_inches.is_empty() {
                fast_unsteady_results::twod::add_cumulative_precipitation(
                    &mut tree,
                    area.name,
                    output.times.len(),
                    values.cell_count,
                    &values.cumulative_precipitation_inches,
                )?;
            }
            fast_unsteady_results::twod::add_cumulative_losses(
                &mut tree,
                area.name,
                output.times.len(),
                values.cell_count,
                &values.cumulative_infiltration_inches,
                &values.cumulative_excess_inches,
            )?;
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
        add_coupled_run_summary(
            &mut tree,
            cores,
            &volume,
            output.pool_results.as_ref().map(|r| &r.volume),
            max_wsel_error,
        );
        let iterations: Vec<_> = areas
            .iter()
            .zip(&output.areas)
            .map(|(a, v)| AreaIterations {
                name: a.name,
                steps: &v.iterations,
            })
            .collect();
        let base = (self.output_seconds / self.base_step_seconds) as usize;
        let hydro = (dss.hydrograph_seconds / self.base_step_seconds) as usize;
        let profile = (dss.profile_seconds / self.base_step_seconds) as usize;
        add_iterations(&mut tree, &iterations, base, hydro)?;
        if let Some(pool) = &output.pool_results {
            add_pool_connection(&mut tree, pool, [base, hydro, profile])?;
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
        for (k, link) in self.mesh_links.iter().enumerate() {
            let samples: Vec<_> = output
                .mesh_link_steps
                .iter()
                .map(|step| link.connection.result_sample(&step[k]))
                .collect();
            add_mesh_link(
                &mut tree,
                &link.connection.output_geometry()?,
                &samples,
                [base, hydro, profile],
            )?;
        }
        Ok(tree)
    }

    /// Number of admitted two-mesh connections (qualified Dam form).
    pub fn mesh_link_count(&self) -> usize {
        self.mesh_links.len()
    }

    /// Read a 2D-only DW plan. Two 2D areas joined by an SA/2D connection are admitted only in
    /// the qualified Dam form (an ogee crest with approach ratio 0.6 and one sluice gate group,
    /// whole-file L1 on BaldEagle p18); [`MeshLink`] refuses every other connection.
    pub fn read(bundle: &Bundle) -> Result<Self, String> {
        Self::read_with_reach(bundle, false, "Diffusion Wave")
    }

    pub(crate) fn read_equation(bundle: &Bundle, equation: &str) -> Result<Self, String> {
        Self::read_with_reach(bundle, false, equation)
    }

    fn read_with_reach(bundle: &Bundle, coupled: bool, equation: &str) -> Result<Self, String> {
        let h = &bundle.h5;
        let parameters = &bundle.summary.plan_parameters;
        let only = if coupled { "False" } else { "True" };
        if bundle.summary.units_system != "US Customary"
            || parameters.get("2D Only").and_then(Value::as_text) != Some(only)
            || coupled != (bundle.summary.cross_sections != 0)
        {
            return Err(format!(
                "DW solver requires US Customary units and 2D Only = {only}"
            ));
        }
        // The per-area equation check below admits DW only. HEC-RAS applies the
        // plan-wide Coriolis option to shallow-water momentum equations.
        if h.exists("Plan Data/Breach Data")? {
            return Err("DW breach routing is unsupported".into());
        }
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
        let geometry = Geometry::from_bundle(bundle)?;
        let pool_connection = if coupled {
            None
        } else {
            PoolConnection::read(bundle, &geometry)?
        };
        // Two-mesh links and authored area elevations are DW features; SWE-ELM plans keep
        // the reader they were qualified with.
        let dw_only = !coupled && pool_connection.is_none() && equation == "Diffusion Wave";
        let mesh_links = if dw_only {
            MeshLink::read_all(bundle, &geometry)?
        } else {
            Vec::new()
        };
        let initial_elevations = if !dw_only {
            vec![None; geometry.areas.len()]
        } else {
            area_initial_elevations(bundle, geometry.areas.len())?
        };
        let (initial_groups, initial_sets) = h.members(INITIAL)?;
        if !initial_groups.is_empty()
            || initial_sets.iter().any(|name| {
                pool_connection.is_none()
                    || !matches!(
                        name.as_str(),
                        "Storage Area Elevations" | "Storage Area Fixed" | "Storage Area Names"
                    )
            })
            || h.attrs(INITIAL)?
                .get("Startup Mode")
                .and_then(Value::as_text)
                != Some("Computed")
        {
            return Err(
                "prototype requires computed initial conditions without point or restart data"
                    .into(),
            );
        }

        let boundaries = boundary::read_with_reach(bundle, &geometry, coupled)?;
        if let Some(connection) = &pool_connection {
            connection.check_boundaries(&boundaries[connection.area])?;
        }
        let n = geometry.areas.len();
        let areas = AreaControlReader { parameters, len: n };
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
        let ramp = areas.floats("2D Boundary Condition Ramp Up Fraction")?;
        let warm = areas.floats("2D Initial Conditions Ramp Up Time (hrs)")?;
        let warm_step_seconds = parameters
            .get("1D-2D Warmup Time Step (hours)")
            .and_then(Value::as_f64)
            .filter(|dt| dt.is_finite() && *dt > 0.0)
            .map(|dt| dt * 3600.0);
        let connection_warmup_steps = if pool_connection.is_some() || !mesh_links.is_empty() {
            parameters
                .get("1D-2D Number of Warmup Steps")
                .and_then(Value::as_i64)
                .and_then(|steps| usize::try_from(steps).ok())
                .ok_or_else(|| format!("{PLAN}: invalid combined warmup step count"))?
        } else {
            0
        };
        let start = parse_datetime(&bundle.summary.plan.simulation_start)?;
        let precipitation = GriddedRain::read(h, &geometry, start)?;
        let infiltration = geometry
            .areas
            .iter()
            .map(|area| {
                if precipitation.is_some() {
                    CurveNumberLoss::read(h, &area.name, area.mesh.physical_cell_count)
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let end = parse_datetime(&bundle.summary.plan.simulation_end)?;
        let output_seconds = parse_interval(&bundle.summary.plan.output_interval)?;
        let base_step_seconds = parse_interval(&bundle.summary.plan.computation_interval)?;
        let mut controls = Vec::with_capacity(n);
        for area in &geometry.areas {
            let i = names
                .iter()
                .position(|name| name == &area.name)
                .ok_or_else(|| format!("{PLAN}: missing controls for {:?}", area.name))?;
            let turbulence_inactive = match turbulence[i].as_str() {
                "None" => true,
                "Non-Conservative" if equation == "SWE-ELM" => {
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
                // DW admits zero time slices (BaldEagle p18); SWE-ELM keeps its qualified one.
                || !if equation == "SWE-ELM" {
                    slices[i] == 1
                } else {
                    (0..=1).contains(&slices[i])
                }
                || warm_theta[i] != theta[i]
                || (pool_connection
                    .as_ref()
                    .is_some_and(|conn| geometry.areas[conn.area].name == area.name)
                    && theta[i] != 1.0)
                || !(0.0..=1.0).contains(&ramp[i])
                || !warm[i].is_finite()
                || warm[i] < 0.0
                || iterations[i] <= 0
            {
                return Err(format!(
                    "unsupported controls for {:?}: method {:?}, solver {:?}, turbulence {:?}, slices {}",
                    area.name, methods[i], solvers[i], turbulence[i], slices[i]
                ));
            }
            controls.push(AreaControls {
                step: StepControls {
                    seconds: base_step_seconds as f64,
                    theta: theta[i],
                    stage_tolerance: stage_tol[i],
                    volume_tolerance: volume_tol[i],
                    max_iterations: iterations[i] as usize,
                },
                warm_seconds: (warm[i] * 3600.0).round() as i64,
                warm_step_seconds: match warm_step_seconds {
                    Some(dt) => dt,
                    None if warm[i] == 0.0
                        || pool_connection.is_some()
                        || !mesh_links.is_empty() =>
                    {
                        base_step_seconds as f64
                    }
                    None => return Err(format!("{PLAN}: invalid warmup time step")),
                },
                ramp_fraction: ramp[i],
            });
        }
        if output_seconds % base_step_seconds != 0 {
            return Err("base step must divide the output interval".into());
        }
        Ok(Self {
            geometry,
            precipitation,
            infiltration,
            pool_connection,
            mesh_links,
            initial_elevations,
            connection_warmup_steps,
            native_courant: NativeCourantControls::read(h)?,
            ruleset: bundle.summary.ruleset.unwrap_or(RuleSet::Hecras70),
            corrections: Default::default(),
            boundaries,
            areas: controls,
            start,
            end,
            output_seconds,
            base_step_seconds,
        })
    }

    pub fn run(&self, make_solver: fn() -> Box<dyn LinearSolver>) -> Result<Output, String> {
        self.run_with(make_solver, RunOptions::default())
    }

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
        if self.base_step_seconds <= 0
            || hydrograph_seconds <= 0
            || hydrograph_seconds % self.base_step_seconds != 0
        {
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
        let hydrograph_due = |time| hydrograph_seconds.is_some_and(|interval| time % interval == 0);
        // Native Courant stepping runs on its own clock (`run_native_courant`).
        if self.native_courant.is_some() && options.courant.is_none() {
            return Err("native Courant stepping requires the adaptive run".into());
        }
        let times = axis(self.start, self.end, self.output_seconds)?;
        let base = self.base_step_seconds;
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
        let mut initial_exchanges: Vec<(MeshExchange, f32)> = Vec::new();
        let mut previous_stages: Vec<Vec<f64>> = if self.mesh_links.is_empty() {
            Vec::new()
        } else {
            runs.iter().map(|run| run.state.stage.clone()).collect()
        };
        if !self.mesh_links.is_empty() {
            if options.courant.is_some() || self.precipitation.is_some() {
                return Err("two-mesh routing requires a fixed clock without precipitation".into());
            }
            let steps = self.connection_warmup_steps;
            for step in 1..=steps {
                let fraction = warmup_outflow_fraction(steps - step, steps);
                let (flows, exchanges) =
                    link_flows(&self.mesh_links, &runs, &previous_stages, 0.0, fraction)?;
                for (stage, run) in previous_stages.iter_mut().zip(&runs) {
                    stage.clone_from(&run.state.stage);
                }
                initial_exchanges = self
                    .mesh_links
                    .iter()
                    .zip(&exchanges)
                    .map(|(link, e)| (e.clone(), link.schedule.at(0.0)))
                    .collect();
                let mut states = Vec::with_capacity(runs.len());
                for (i, run) in runs.iter_mut().enumerate() {
                    let seconds = self.areas[i].warm_step_seconds;
                    run.last_step_seconds = seconds;
                    states.push(run.advance(0.0, seconds, Some(1.0), &flows[i])?);
                }
                let discharge: Vec<_> = states.iter().map(|s| s.discharge.as_slice()).collect();
                for (link, exchange) in self.mesh_links.iter().zip(&exchanges) {
                    link.record_velocities(&mut runs, &discharge, exchange);
                }
                for (run, state) in runs.iter_mut().zip(states) {
                    run.state = state;
                    run.forcing.accept_flow_stages();
                    if step == 1 {
                        run.record_starting_state(1, true);
                    }
                }
            }
            for run in &mut runs {
                run.finish_start(hydrograph_seconds.is_some());
            }
        }
        let mut time = 0;
        // Native's fixed-step clock in hours (the rain interpolation time).
        let mut rain_hours = 0.0_f64;
        let mut proposed = base;
        let mut accepted_step = base;
        let mut step_seconds = Vec::with_capacity(times.len());
        let mut computation_times = vec![self.start];
        let mut storage_connection = Vec::new();
        let mut link_samples = Vec::with_capacity(times.len());
        let mut link_steps: Vec<Vec<MeshExchange>> = Vec::new();
        if !initial_exchanges.is_empty() {
            link_steps.push(initial_exchanges.iter().map(|(e, _)| e.clone()).collect());
        }
        let mut last_exchanges = initial_exchanges;
        let mut pool_results = self
            .pool_connection
            .as_ref()
            .zip(connection.as_ref())
            .filter(|_| hydrograph_seconds.is_some())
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
        for &output_time in &times {
            let target = output_time - self.start;
            while time < target {
                let mut step = proposed.min(target - time);
                loop {
                    let next = time + step;
                    let mut maximum_courant: f64 = 0.0;
                    let p_trial = crate::prof::phase("model.pool_trial");
                    let trial = connection
                        .as_ref()
                        .zip(connection_area)
                        .map(|(pool, i)| {
                            pool.trial(next as f64, step as f64, &runs[i].state.stage, 1.0)
                        })
                        .transpose()?;
                    drop(p_trial);
                    let (linked, exchanges) = if self.mesh_links.is_empty() {
                        (Vec::new(), Vec::new())
                    } else {
                        link_flows(
                            &self.mesh_links,
                            &runs,
                            &previous_stages,
                            (next as f64 / 3600.0) as f32,
                            1.0,
                        )?
                    };
                    let mut accepted_states = Vec::with_capacity(runs.len());
                    for (i, area) in runs.iter_mut().enumerate() {
                        if let Some(rainfall) = options.rainfall {
                            area.sources.fill(0.0);
                            rainfall(i, time as f64 + step as f64 * 0.5, &mut area.sources)?;
                        } else if let Some(rain) = &self.precipitation {
                            area.rain_sources(
                                rain,
                                i,
                                rain_hours,
                                rain_hours + step as f64 / 3600.0,
                                step as f64,
                            )?;
                        }
                        if options.rainfall.is_some() || self.precipitation.is_some() {
                            for (rate, cell) in
                                area.sources.iter_mut().zip(&area.geometry.mesh.cells)
                            {
                                if !rate.is_finite() || *rate < 0.0 {
                                    return Err(
                                        "rainfall requires finite nonnegative rates in ft/s".into(),
                                    );
                                }
                                *rate *= f64::from(cell.surface_area);
                            }
                        }
                        let flows = match linked.get(i) {
                            Some(flows) => flows.as_slice(),
                            None => trial
                                .as_ref()
                                .filter(|_| connection_area == Some(i))
                                .map_or(&[][..], |step| step.face_flows.as_slice()),
                        };
                        let state = area.advance(next as f64, step as f64, None, flows)?;
                        if options.courant.is_some() {
                            maximum_courant = maximum_courant
                                .max(area.forcing.maximum_courant(step as f64, &state.discharge));
                        }
                        accepted_states.push(state);
                    }
                    if let Some(courant) = options.courant {
                        if maximum_courant > courant.maximum && step > minimum {
                            step /= 2;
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
                    if !exchanges.is_empty() {
                        let hour = (next as f64 / 3600.0) as f32;
                        last_exchanges = self
                            .mesh_links
                            .iter()
                            .zip(&exchanges)
                            .map(|(link, e)| (e.clone(), link.schedule.at(hour)))
                            .collect();
                        let discharge: Vec<_> = accepted_states
                            .iter()
                            .map(|s| s.discharge.as_slice())
                            .collect();
                        for (link, exchange) in self.mesh_links.iter().zip(&exchanges) {
                            link.record_velocities(&mut runs, &discharge, exchange);
                            let transfer =
                                f64::from(exchange.gate_cfs + exchange.weir_cfs) * step as f64;
                            runs[link.connection.tailwater.area].volume.internal_inflow += transfer;
                            // The headwater side books its own float32 total (crest faces, then
                            // the gate), which can differ from the tailwater's by one ulp.
                            runs[link.connection.headwater.area].volume.internal_outflow +=
                                f64::from(exchange.headwater_cfs) * step as f64;
                        }
                        link_steps.push(exchanges.clone());
                    }
                    if let Some((pool, trial)) = connection.as_mut().zip(trial) {
                        let index = connection_area.unwrap();
                        let area = &mut runs[index];
                        area.forcing.record_connection_velocities(
                            pool.all_connection_faces().iter().copied(),
                            &accepted_states[index].discharge,
                            &trial.connection_areas,
                        );
                        if let Some(result) = &mut pool_results {
                            let volume = &mut area.volume;
                            let transfer = trial.sample.gate_cfs + trial.sample.weir_cfs;
                            volume.internal_inflow += f64::from(transfer) * step as f64;
                            result.volume.external_inflow +=
                                f64::from(trial.sample.inflow_cfs) * step as f64;
                        }
                        pool.accepted = trial;
                        if let Some(result) = &mut pool_results {
                            let sample = pool.result_sample();
                            let level = sample.accepted_stage;
                            let days = (next as f64 / 3600.0) as f32 / 24.0;
                            if level > result.extremes[0][0] {
                                result.extremes[0] = [level, days];
                            }
                            if level < result.extremes[1][0] {
                                result.extremes[1] = [level, days];
                            }
                            result.samples.push(sample);
                        }
                    }
                    for (stage, run) in previous_stages.iter_mut().zip(&runs) {
                        stage.clone_from(&run.state.stage);
                    }
                    let p_accept = crate::prof::phase("model.accept");
                    for (run, state) in runs.iter_mut().zip(accepted_states) {
                        if run.output.summary.is_some() {
                            run.volume.accept(
                                &run.forcing,
                                &run.state,
                                &state,
                                &run.sources,
                                next as f64,
                                StepControls {
                                    seconds: step as f64,
                                    ..run.controls
                                },
                            );
                        }
                        run.state = state;
                        run.last_step_seconds = step as f64;
                        if let Some(depths) = &mut run.rain {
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
                        run.output.iterations.push(run.engine.diagnostics());
                        run.record_summary(next);
                    }
                    drop(p_accept);
                    time = next;
                    rain_hours += step as f64 / 3600.0;
                    computation_times.push(self.start + time);
                    accepted_step = step;
                    if time < target && hydrograph_due(time) {
                        for run in &mut runs {
                            run.record(false, true);
                        }
                    }
                    break;
                }
            }
            let _p = crate::prof::phase("model.record");
            for run in &mut runs {
                run.record(true, hydrograph_due(time));
            }
            step_seconds.push(accepted_step as f32);
            if let Some(pool) = &connection {
                storage_connection.push(pool.accepted.sample);
            }
            if !self.mesh_links.is_empty() {
                link_samples.push(last_exchanges.clone());
            }
        }
        if let Some((result, pool)) = pool_results.as_mut().zip(connection.as_ref()) {
            result.volume.storage_end = pool.storage_cubic_feet();
            result.volume.boundary_inflow = runs.iter().map(|r| r.volume.flux_in).sum();
            result.volume.boundary_outflow = runs.iter().map(|r| r.volume.flux_out).sum();
            result.volume.mesh_start = runs.iter().map(|r| r.volume.initial_storage).sum();
            result.volume.mesh_end = runs.iter().map(AreaRun::storage).sum();
        }
        Ok(Output {
            areas: runs
                .into_iter()
                .map(|mut a| {
                    if a.output.summary.is_some() {
                        a.output.volume_accounting = a.volume.finish(a.storage());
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
            storage_connection,
            mesh_links: link_samples,
            mesh_link_steps: link_steps,
            pool_results,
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
        mut pool: Option<&mut PoolRun<'_>>,
        warm_step_seconds: f64,
    ) -> Result<AreaRun<'_>, String> {
        let area = &self.geometry.areas[i];
        let mesh = &area.mesh;
        let setup = &self.areas[i];
        let bc = &self.boundaries[i];
        let mut stage = boundary::initial_stage(mesh, bc);
        if let Some(elevation) = self.initial_elevations[i] {
            // Cells below the authored pool level start at that level.
            for z in &mut stage {
                *z = z.max(f64::from(elevation));
            }
        }
        let mut run = AreaRun {
            geometry: area,
            last_step_seconds: setup.step.seconds,
            controls: setup.step,
            engine: DiffusionWave::new(area, solver)?,
            forcing: FaceForcing::new(area, bc)?,
            state: Step {
                stage,
                discharge: vec![0.0; mesh.faces.len()],
                iterations: 0,
                maximum_volume_residual: 0.0,
            },
            output: AreaOutput::new(mesh, bc, rows, summaries),
            loss: self.infiltration[i].as_ref().map(CurveNumberLoss::state),
            rain: self.precipitation.as_ref().map(|rain| RainDepths {
                step: vec![0.0; mesh.physical_cell_count],
                total: vec![0.0; mesh.physical_cell_count],
                state: rain.state(i),
            }),
            velocity_envelope_started: vec![false; if summaries { mesh.faces.len() } else { 0 }],
            volume: VolumeTally {
                rain_area: self.precipitation.as_ref().map(|_| {
                    mesh.cells[..mesh.physical_cell_count]
                        .iter()
                        .map(|cell| f64::from(cell.surface_area))
                        .sum()
                }),
                ..VolumeTally::default()
            },
            sources: vec![0.0; mesh.physical_cell_count],
            boundary_flows_at_start: !self.mesh_links.is_empty(),
        };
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
            .filter_map(|face| mesh.boundary_cell(face).map(|(cell, _)| cell))
            .collect();
        seeds.sort_unstable();
        seeds.dedup();
        run.engine.set_active_boundary_cells(seeds);
        let area_steps = area_warmup_steps(setup.warm_seconds, warm_step_seconds);
        let connection_steps = if pool.is_some() {
            self.connection_warmup_steps
        } else {
            0
        };
        let steps = area_steps + connection_steps;
        run.forcing.set_workers(workers);
        run.forcing.update(&run.state.stage, 0.0, 1.0)?;
        if steps == 0
            && let Some(pool) = &mut pool
        {
            pool.accepted = pool.initial_conditions(&run.state.stage)?;
        }
        let ramp_hours = (setup.warm_seconds as f64 * setup.ramp_fraction / 3600.0) as f32;
        for step in 1..=steps {
            run.last_step_seconds = warm_step_seconds;
            // Native carries the elapsed warmup time in double precision and rounds the
            // ramp weight once to float32 (BaldEagle p18 solo step 65: 722.22223 cfs, not the
            // 722.22229 that a float32 step-hours product gives).
            let weight = if ramp_hours > 0.0 {
                let elapsed_hours = step as f64 * warm_step_seconds / 3600.0;
                ((elapsed_hours / f64::from(ramp_hours)) as f32).min(1.0)
            } else {
                1.0
            };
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
            run.state = run.advance(0.0, warm_step_seconds, Some(weight), flows)?;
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
            if area_steps > 0
                && connection_steps > 0
                && (area_steps..=area_steps + 1).contains(&step)
            {
                run.record_starting_state(step - area_steps, true);
            }
            if !self.mesh_links.is_empty() && step == area_steps && self.connection_warmup_steps > 0
            {
                run.record_starting_state(0, true);
            }
        }
        if self.mesh_links.is_empty() {
            run.finish_start(summaries);
        }
        Ok(run)
    }
}

/// Per-area initial water surfaces from the execution sidecar. After the steady boundary cards
/// of the placeholder reach, native writes one value per storage or 2D area in geometry order;
/// 3.1E+38 means unset.
fn area_initial_elevations(bundle: &Bundle, areas: usize) -> Result<Vec<Option<f32>>, String> {
    if bundle.h5.exists("Geometry/Storage Areas/Attributes")? {
        return Ok(vec![None; areas]);
    }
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
struct RainDepths {
    step: Vec<f64>,
    total: Vec<f64>,
    state: RainState,
}

struct AreaRun<'a> {
    geometry: &'a FlowArea,
    last_step_seconds: f64,
    controls: StepControls,
    engine: DiffusionWave<'a>,
    forcing: FaceForcing<'a>,
    state: Step,
    sources: Vec<f64>,
    output: AreaOutput,
    loss: Option<LossState<'a>>,
    /// Gross rainfall of the trial step and its accepted running total per physical cell, ft
    /// (`None` without rainfall).
    rain: Option<RainDepths>,
    velocity_envelope_started: Vec<bool>,
    volume: VolumeTally,
    /// Report flow-boundary discharges on the first output row as on later rows. Native does
    /// this after the joint warmup of linked meshes (BaldEagle p18 Upstream Q row 0).
    boundary_flows_at_start: bool,
}

impl AreaRun<'_> {
    /// Close the start-up phase: diagnostics, initial storage and the time-zero summary.
    fn finish_start(&mut self, summaries: bool) {
        self.output.iterations.push(self.engine.diagnostics());
        if summaries {
            self.volume.initial_storage = self.storage();
        }
        self.record_summary(0);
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
        let depths = self.rain.as_mut().ok_or("rain state missing")?;
        rain.step_rates(
            area,
            &mut depths.state,
            begin_hours,
            end_hours,
            step_seconds,
            &mut self.sources,
        )?;
        let span = (end_hours - begin_hours) * 3600.0;
        for (depth, &rate) in depths.step.iter_mut().zip(&self.sources) {
            *depth = rate * span;
        }
        if let Some(loss) = &mut self.loss {
            // Native routes the step's gross rate through the loss model and discharges the
            // excess rate (rain rate less infiltration rate, floored at +0) over the same step.
            loss.route_trial(step_seconds, &mut self.sources)?;
        }
        Ok(())
    }

    fn storage(&self) -> f64 {
        self.state
            .stage
            .iter()
            .enumerate()
            .map(|(cell, &stage)| {
                crate::htab::cell_storage(
                    self.geometry.tables.cell_volume.curve(cell),
                    f64::from(self.geometry.mesh.cells[cell].surface_area),
                    stage,
                )
                .0
            })
            .sum()
    }

    fn advance(
        &mut self,
        sample_time: f64,
        seconds: f64,
        warmup_ramp: Option<f32>,
        connection_flows: &[(usize, f64)],
    ) -> Result<Step, String> {
        let step = StepControls {
            seconds,
            ..self.controls
        };
        self.forcing.update_with_ramp(
            &self.state.stage,
            sample_time,
            1.0,
            warmup_ramp,
            step.theta * seconds,
        )?;
        for &(face, discharge) in connection_flows {
            self.forcing.add_connection_flow(face, discharge);
        }
        self.forcing
            .limit_withdrawals(&self.state.discharge, seconds);
        let (terms, prepared) = self.forcing.prepared_terms();
        self.engine
            .step_weighted(
                &self.state.stage,
                terms,
                &self.sources,
                step,
                Some(prepared),
            )
            .map_err(|e| format!("{:?} at t={sample_time} s: {e}", self.geometry.name))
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
                stages[ghost] = self
                    .forcing
                    .ghost_stage_at_face(face, self.state.stage[cell])
                    as f32;
            }
        }
    }

    /// Count a main-step solve that a 1D-2D coupling retry discards. Native counts every
    /// sweep's correction cell in `Cell Last Iteration`.
    pub(super) fn count_discarded_solve(&mut self) {
        let diagnostic = self.engine.diagnostics();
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
        self.record_summary_seconds(elapsed_seconds as f64);
    }

    fn record_summary_seconds(&mut self, elapsed_seconds: f64) {
        let initial = elapsed_seconds == 0.0;
        let starting = usize::from(!initial);
        if self
            .output
            .summary
            .as_ref()
            .is_some_and(|summary| summary.starting_stage[starting].is_empty())
        {
            self.record_starting_state(starting, initial);
        }
        let Some(summary) = &mut self.output.summary else {
            return;
        };
        let mesh = &self.geometry.mesh;
        let first_main_step = self.output.iterations.len() == 2;
        let diagnostic = self.engine.diagnostics();
        let days = ((elapsed_seconds / 3600.0) as f32) / 24.0;
        if initial {
            summary.minimum_velocity.fill(Extremum {
                value: f64::from(3.4e38_f32),
                days,
            });
        }
        for (cell, &stage) in self.state.stage.iter().enumerate() {
            let value = f64::from(stage as f32);
            if initial || value > summary.maximum_stage[cell].value {
                summary.maximum_stage[cell] = Extremum { value, days };
            }
            if !initial && (first_main_step || value < summary.minimum_stage[cell].value) {
                summary.minimum_stage[cell] = Extremum { value, days };
            }
            if !initial && stage > f64::from(mesh.cells[cell].minimum_elevation) {
                let error = f64::from((stage - self.engine.outer_reference()[cell]).abs() as f32);
                if error > summary.maximum_error[cell].value {
                    summary.maximum_error[cell] = Extremum { value: error, days };
                }
            }
        }

        for face in 0..mesh.faces.len() {
            let velocity = self.forcing.output_velocity(
                face,
                self.state.discharge[face],
                &self.state.stage,
                initial,
            );
            let value = f64::from(velocity);
            if !initial && value != 0.0 {
                // The first nonzero sample initializes the native maximum to zero.
                if self.velocity_envelope_started[face] {
                    if value.abs() > summary.maximum_velocity[face].value.abs() {
                        summary.maximum_velocity[face] = Extremum { value, days };
                    }
                } else {
                    self.velocity_envelope_started[face] = true;
                }
            }
            // A dry area retains the native uninitialized minimum until its first solve with a wet cell.
            if !initial
                && diagnostic.correction.1 >= 0
                && value.abs() < summary.minimum_velocity[face].value.abs()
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

    fn record(&mut self, base: bool, dss: bool) {
        let mesh = &self.geometry.mesh;
        let start = self.output.water_surface.len();
        let initial = start == 0;
        for (index, line) in self.output.boundaries.iter_mut().enumerate() {
            let (stage, samples) = self.forcing.boundary_output(
                index,
                &self.state.stage,
                &self.state.discharge,
                initial && !self.boundary_flows_at_start,
            );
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
        if base {
            self.output
                .water_surface
                .extend(self.state.stage.iter().map(|&z| z as f32));
            self.output
                .water_surface
                .resize(start + mesh.cells.len(), 0.0);
            if let Some(depths) = &self.rain {
                self.output
                    .cumulative_precipitation_inches
                    .extend(depths.total.iter().map(|&depth| depth as f32 * 12.0));
                self.output
                    .cumulative_precipitation_inches
                    .resize(start + mesh.cells.len(), 0.0);
            }
            if let Some(loss) = &self.loss {
                // As the rainfall: binary32 of the depth in feet, times 12 in binary32.
                self.output.cumulative_infiltration_inches.extend(
                    loss.cumulative_depth_ft()
                        .map(|depth| (12.0 * depth) as f32),
                );
                self.output
                    .cumulative_infiltration_inches
                    .resize(start + mesh.cells.len(), 0.0);
                self.output.cumulative_excess_inches.extend(
                    loss.cumulative_excess_ft()
                        .map(|depth| (12.0 * depth) as f32),
                );
                self.output
                    .cumulative_excess_inches
                    .resize(start + mesh.cells.len(), 0.0);
            }
        }

        let mut maximum_velocity = (0.0_f32, -1);
        for (face, f) in mesh.faces.iter().enumerate() {
            if base && let Some((cell, _)) = mesh.boundary_cell(face) {
                let ghost = if f.cells[0] == cell {
                    f.cells[1]
                } else {
                    f.cells[0]
                };
                self.output.water_surface[start + ghost] = self
                    .forcing
                    .ghost_stage_at_face(face, self.state.stage[cell])
                    as f32;
            }
            let velocity = self.forcing.output_velocity(
                face,
                self.state.discharge[face],
                &self.state.stage,
                initial,
            );
            if base {
                self.output.face_velocity.push(velocity);
            }
            if maximum_velocity.1 < 0 || velocity.abs() > maximum_velocity.0 {
                maximum_velocity = (velocity.abs(), face as i32);
            }
        }
        let mut volume = 0.0;
        let mut maximum = (f64::NEG_INFINITY, -1);
        let mut minimum = (f64::INFINITY, -1);
        for (cell, &stage) in self.state.stage.iter().enumerate() {
            let geometry = &mesh.cells[cell];
            if stage > f64::from(geometry.minimum_elevation) {
                if stage > maximum.0 {
                    maximum = (stage, cell as i32);
                }
                if stage < minimum.0 {
                    minimum = (stage, cell as i32);
                }
                volume += crate::htab::cell_storage(
                    self.geometry.tables.cell_volume.curve(cell),
                    f64::from(geometry.surface_area),
                    stage,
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
        }
        if dss {
            self.output.hydrograph_computations.push(computation);
        }
    }
}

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
}

impl VolumeTally {
    const FT3_PER_ACRE_FOOT: f64 = 43560.0;

    fn accept(
        &mut self,
        forcing: &FaceForcing<'_>,
        previous: &Step,
        current: &Step,
        sources: &[f64],
        sample_time: f64,
        step: StepControls,
    ) {
        forcing.visit_boundary_volume(
            previous,
            current,
            sample_time,
            step.seconds,
            step.theta,
            |outward| {
                if outward > 0.0 {
                    self.flux_out += outward;
                } else {
                    self.flux_in -= outward;
                }
            },
        );
        self.source_volume += sources.iter().sum::<f64>() * step.seconds;
    }

    fn finish(&self, end: f64) -> VolumeAccounting {
        let inflow = self.flux_in + self.internal_inflow;
        let outflow = self.flux_out + self.internal_outflow;
        let error = (end - self.initial_storage) - ((inflow + self.source_volume) - outflow);
        let denominator = self.initial_storage + inflow + self.source_volume;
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
            error_percent: if denominator > 0.0 {
                ((error / denominator).abs() * 100.0) as f32
            } else {
                0.0
            },
            precipitation_excess,
            flux_in: (reported_inflow / Self::FT3_PER_ACRE_FOOT) as f32,
            flux_out: (outflow / Self::FT3_PER_ACRE_FOOT) as f32,
            volume_start: (self.initial_storage / Self::FT3_PER_ACRE_FOOT) as f32,
            volume_end: (end / Self::FT3_PER_ACRE_FOOT) as f32,
            ..VolumeAccounting::default()
        }
    }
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

/// Count 2D area warmup steps as native's double-precision elapsed-time loop does.
///
/// The warmup step is capped at the starting computation step (`f64` hours), and the elapsed
/// time advances `t += dt_sec` in double precision until `t + dt_sec >= total`
/// where `total = f64::from((warm_seconds / 3600.0) as f32) * 3600.0`.
fn area_warmup_steps(warm_seconds: i64, warm_step_seconds: f64) -> usize {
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

#[cfg(test)]
mod tests {
    use super::area_warmup_steps;

    #[test]
    fn area_warmup_steps_match_native_loop() {
        assert_eq!(area_warmup_steps(0, 20.0), 0);
        // BaldEagle 20 s fixed step: 1 h -> 179, 2 h -> 359.
        assert_eq!(area_warmup_steps(3600, 20.0), 179);
        assert_eq!(area_warmup_steps(7200, 20.0), 359);
        // Chippewa 0.01_f32 h warmup (~36 s) -> 100 steps.
        assert_eq!(area_warmup_steps(3600, f64::from(0.01_f32) * 3600.0), 100);
        // Chippewa Courant starting steps: 225/22 s -> 352, 225/7 s -> 111.
        assert_eq!(area_warmup_steps(3600, 225.0 / 22.0), 352);
        assert_eq!(area_warmup_steps(3600, 225.0 / 7.0), 111);
    }
}
