//! Time loop, Newton iteration, relaxation and convergence (spec P1-01).
//!
//! Per step (P1-01 section 2.2): for `k = 0..=MxIter`: zero and assemble, solve, update, measure,
//! test. Iteration 0 replaces the change arrays with the solution; later iterations add
//! `0.7 x` (single-precision constant 0x3F333333). The convergence measures are the raw
//! increments `max|x_Z|`, `max|x_Q|`; convergence is `ZErr < ZTol && QErr < QTol` (strict) with
//! no table-extension warning in the iteration. The reported iteration count is the index of
//! the last iteration. Warm-up: `W` steps of the warm-up step size before the simulation start,
//! boundaries held at their start values, theta warm-up; not written to the output
//! (`HDF Write Warmup = False`), except that the first computed step feeds
//! `Starting Differences` row 1.
//!
//! Confirmed by the native computational log of JH p04 (iteration traces per step) and the
//! PARDISO-captured systems: the 0.7 relaxation, the replace-then-accumulate update, and the
//! warm-up holding the t = 0 inflow.

use crate::Refusal;
use crate::assemble::{Assembler, Iterate};
use crate::model::Model;
use crate::network::EndKind;
use crate::structure_pump::Source;
use fast_unsteady_linalg::hec_skyline::SkylineSystem;
use serde::Serialize;

pub use crate::structure_bridge::RatingCounts;

/// One rated river crossing whose HTAB limits were exceeded during a solve.
#[derive(Debug, Clone, Serialize)]
pub struct RatingExtrapolation {
    pub structure: String,
    pub kind: fast_unsteady_results::CrossingKind,
    pub counts: RatingCounts,
}

/// Relaxation factor for iterations >= 1 (P1-01 section 2.3).
pub const RELAX: f32 = 0.7;

/// Everything the results writer needs.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Output {
    /// Extrapolations in Newton trials and accepted states, including initialization.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub htab_extrapolations: Vec<RatingExtrapolation>,
    #[serde(skip)]
    pub(crate) lateral_weirs: Vec<[fast_unsteady_results::LateralWeirSeries; 3]>,
    /// Elapsed seconds at which each lateral weir's breach started.
    pub(crate) lateral_breach_starts: Vec<Option<f64>>,
    pub(crate) lateral_rule_samples: Vec<f32>,
    #[serde(skip)]
    pub(crate) pump: [Vec<[f32; 5]>; 3],
    #[serde(skip)]
    pub(crate) pump_rule_samples: Vec<f32>,
    /// Output rows (one per output interval, starting at the simulation start), node-major
    /// within a row.
    #[serde(skip)]
    pub wse: Vec<f32>,
    #[serde(skip)]
    pub flow: Vec<f32>,
    /// Cumulative flow volume through each node (ft^3, float64), trapezoidal over the
    /// computation steps from the simulation start, sampled at the output rows.
    #[serde(skip)]
    pub flow_volume: Vec<f64>,
    #[serde(skip)]
    pub flow_lateral: Vec<f32>,
    pub lateral_report_ft3: f64,
    pub diversion_af: f64,
    pub(crate) sa_hydro_ft3: f64,
    pub(crate) sa_start: f64,
    pub(crate) sa_released_volume: f64,
    pub(crate) pool_last_iteration: Vec<i32>,
    pub(crate) pool_max_iteration: Vec<i32>,
    pub(crate) sa_end: f64,
    #[serde(skip)]
    pub(crate) pools: Vec<crate::storage::PoolOutput>,
    pub(crate) storage_connections: Vec<crate::storage::ConnectionSeries>,
    pub output_rows: usize,
    #[serde(skip)]
    /// Flow, upstream stage and downstream stage for the base and DSS blocks, per crossing.
    pub crossings: Vec<[Vec<f32>; 3]>,
    #[serde(skip)]
    pub(crate) inline_output: Vec<crate::structure_output::InlineOutput>,
    /// Per computation step (row 0 = the state at the simulation start, from the last warm-up
    /// step): iterations (index of the last iteration), XS ordinal of the largest stage change,
    /// ZErr, QErr.
    #[serde(skip)]
    pub iterations: Vec<[i32; 2]>,
    #[serde(skip)]
    pub iteration_error: Vec<[f32; 2]>,
    /// Elapsed double-precision hours of each computation row (row 0 = simulation start).
    /// Critical-boundary time slicing adds rows inside a base step.
    #[serde(skip)]
    pub row_hours: Vec<f64>,
    /// Computation row that ends each base step (index 0 = simulation start).
    #[serde(skip)]
    pub base_rows: Vec<usize>,
    /// Step length (seconds) of each computation row; row 0 holds the base interval.
    #[serde(skip)]
    pub row_step_s: Vec<f32>,
    /// Starting differences: initial backwater, first computed step.
    #[serde(skip)]
    pub start_wse: [Vec<f32>; 2],
    #[serde(skip)]
    pub start_q: [Vec<f32>; 2],
    /// Envelopes over the computation steps from the simulation start: per node (value,
    /// companion, computation row).
    #[serde(skip)]
    pub max_ws: Vec<(f32, f32, usize)>,
    #[serde(skip)]
    pub min_ws: Vec<(f32, f32, usize)>,
    #[serde(skip)]
    pub max_q: Vec<(f32, f32, usize)>,
    #[serde(skip)]
    pub min_q: Vec<(f32, f32, usize)>,
    /// Channel and total velocity per output row (node-major), from the last assembly of the
    /// step.
    #[serde(skip)]
    pub vch: Vec<f32>,
    #[serde(skip)]
    pub vtot: Vec<f32>,
    /// Channel-velocity envelopes per node: (velocity, stage, flow, step index).
    #[serde(skip)]
    pub max_vel: Vec<(f32, f32, f32, usize)>,
    #[serde(skip)]
    pub min_vel: Vec<(f32, f32, f32, usize)>,
    /// Velocity flow-distribution envelopes, nodes x slices (empty without tables).
    #[serde(skip)]
    pub fd_max: Vec<f32>,
    #[serde(skip)]
    pub fd_min: Vec<f32>,
    /// Per node: number of main steps whose largest stage change was at the node, and of those
    /// that ended at the maximum iteration count.
    #[serde(skip)]
    pub last_iteration: Vec<i32>,
    #[serde(skip)]
    pub max_iteration: Vec<i32>,
    /// DSS hydrograph block rows (hydrograph nodes only) and DSS profile block rows (all nodes).
    #[serde(skip)]
    pub hydro_wse: Vec<f32>,
    #[serde(skip)]
    pub hydro_flow: Vec<f32>,
    #[serde(skip)]
    pub hydro_volume: Vec<f64>,
    #[serde(skip)]
    pub profile_wse: Vec<f32>,
    #[serde(skip)]
    pub profile_flow: Vec<f32>,
    /// Volume accounting (acre-ft): reach volume at the simulation start and end (sums of the
    /// per-reach float values in double), boundary inflow and outflow (double accumulators).
    pub volume_start: f64,
    pub volume_end: f64,
    pub flux_in: f64,
    pub flux_out: f64,
    /// The boundary-volume accumulators the volume error is built from (acre-ft): per main step
    /// and external boundary node the float32 volume `((dQ theta + (Q - dQ)) dt) / 43560`,
    /// added in double. After the step-end update the change array `dQ` is zero, so the term is
    /// exactly
    /// `(Q dt) / 43560` of the step-end flow. A single time-zero solve is counted.
    pub bc_in_af: f64,
    pub bc_out_af: f64,
    /// Totals for reports.
    pub steps: usize,
    pub warmup_steps: usize,
    pub solves: usize,
    pub nonconverged_steps: usize,
    pub max_zerr: f32,
    /// Accepted state at each requested restart write ([`crate::restart_write`]).
    #[serde(skip)]
    pub(crate) restart_checkpoints: Vec<crate::restart_write::Checkpoint>,
    /// First main step solved as several slices, and the requested restart steps it withheld.
    #[serde(skip)]
    pub(crate) restart_lateral_af: f64,
    /// Set once a step's lateral volume depends on the order of the float32 operations.
    #[serde(skip)]
    pub(crate) restart_lateral_indeterminate: bool,
    #[serde(skip)]
    pub(crate) restart_sliced: Option<usize>,
    /// Requested restart steps that were not captured, with the refusal key of the reason.
    #[serde(skip)]
    pub(crate) restart_withheld: Vec<(usize, &'static str)>,
}

/// Mutable state of a run; allocated once.
pub struct Engine<'m> {
    mesh_breaches: crate::lateral_mesh::BreachRuns,
    pub m: &'m Model,
    pub zold: Vec<f32>,
    /// Stage state kept in double precision across time steps (the native step-end update
    /// accumulates `Zd += dZc` in double and stores `Z_old = (float) Zd`).
    pub zd: Vec<f64>,
    pub qold: Vec<f32>,
    pub dzc: Vec<f32>,
    pub dqc: Vec<f32>,
    /// Change arrays of the minimum-error iteration of the current step.
    best_dzc: Vec<f32>,
    best_dqc: Vec<f32>,
    /// Velocities of the saved iteration's assembly, and the velocities written for the step
    /// (the envelopes use the last assembly's, `asm.vch`).
    best_vch: Vec<f32>,
    best_vtot: Vec<f32>,
    out_vch: Vec<f32>,
    out_vtot: Vec<f32>,
    /// Stages and flows of the assembly whose lateral structure rows the step writes: the saved
    /// iteration's after a restore, like the velocities, otherwise the last one's.
    lateral_state: [Vec<f32>; 2],
    best_lateral_state: [Vec<f32>; 2],
    crossing_stages: Vec<[f32; 2]>,
    /// Bridge flow and stage pair of the step's minimum-error iteration, which native reports
    /// in its outputs. It differs from the step-end
    /// state when a converged step's earlier iteration had the smaller stage error.
    crossing_best: Vec<[f32; 3]>,
    pub(crate) inline_stages: Vec<[f32; 2]>,
    pub x: Vec<f32>,
    pub sys: SkylineSystem,
    sparse: Option<crate::sparse::SparseSolver>,
    /// Overwrite one row (from one) of the solution of one linear solve (from zero).
    #[cfg(test)]
    inject: Option<(usize, usize, f32)>,
    pub asm: Assembler,
    /// Number of linear solves so far.
    pub solves: usize,
    /// Optional diagnostic trace (`FAST_UNSTEADY_TRACE` directory): per solve the packed matrix
    /// and right-hand side before elimination and the solution; per step the end state.
    trace: Option<Trace>,
    /// Steady module state carried by the energy-junction steps (native module storage).
    steady: crate::steady::SteadyState,
    pools: crate::storage::PoolRun<'m>,
    pump_state: Option<crate::structure_pump::State>,
    pump_flow: Option<crate::structure_pump::Flow>,
    /// The pump station's rule state.
    pump_rule_state: crate::structure_rules::RuleState,
    /// The inlet pool stage accepted one step before the last one, which pump rules read.
    pump_pool_stage: f32,
    laterals: Vec<LateralRun>,
    lateral_initial_ratio: f32,
    rule_flow_history: Vec<Vec<(f64, f32)>>,
    /// Accepted finite-difference-to-mesh lateral transfers per node (cfs, negative leaves the
    /// reach), reported with the lateral flow output.
    mesh_lateral: Vec<f32>,
    /// Solves of the current main step that a 1D-2D coupling retry discarded. Native counts
    /// every sweep in the `Last Iteration` summary.
    discarded_sweeps: Vec<StepReport>,
}

struct LateralRun {
    flow: Vec<f32>,
    spill: crate::lateral_weir::Spill,
    /// Segment flows and spill of the saved iteration's assembly.
    best: (Vec<f32>, crate::lateral_weir::Spill),
    gate_work: Option<crate::lateral_weir::GateWork>,
    breach: crate::lateral_weir::BreachRun,
}

struct Trace {
    gauss_in: std::io::BufWriter<std::fs::File>,
    gauss_out: std::io::BufWriter<std::fs::File>,
    update: std::io::BufWriter<std::fs::File>,
    /// `FAST_UNSTEADY_TRACE_MAX`: stop recording after this many solves.
    max_solves: usize,
}

impl Trace {
    fn open(m: &Model) -> Option<Self> {
        let dir = std::path::PathBuf::from(std::env::var_os("FAST_UNSTEADY_TRACE")?);
        std::fs::create_dir_all(&dir).ok()?;
        let _ = std::fs::write(
            dir.join("network.json"),
            serde_json::to_vec_pretty(&m.net).ok()?,
        );
        let f = |n: &str| {
            std::fs::File::create(dir.join(n))
                .ok()
                .map(std::io::BufWriter::new)
        };
        Some(Self {
            gauss_in: f("gauss_in.bin")?,
            gauss_out: f("gauss_out.bin")?,
            update: f("update.bin")?,
            max_solves: std::env::var("FAST_UNSTEADY_TRACE_MAX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX),
        })
    }
}

fn put_f32(w: &mut impl std::io::Write, v: &[f32]) {
    for x in v {
        let _ = w.write_all(&x.to_le_bytes());
    }
}

/// The detail of a run-time stop with the step and simulation hour the run reached it at.
pub(crate) fn at_step(detail: &str, step: usize, steps: usize, hour: f64) -> String {
    format!("{detail} (step {step} of {steps}, simulation hour {hour:.4})")
}

/// The refusal for a structure assembly that left the implemented regime. A recorded stop is a
/// broad-crested sluice state that failed a free-flow test (see `SluiceBroad`): it ends the
/// solve under `structure.gate_regime_unqualified` and its detail names the structure, the gate
/// and the failed test. Any other structure that cannot be assembled keeps
/// `engine.structure_flow`.
pub(crate) fn structure_flow_refusal(stop: Option<String>) -> Refusal {
    match stop {
        Some(detail) => Refusal::unsupported("structure.gate_regime_unqualified", detail, "P2"),
        None => Refusal::unsupported(
            "engine.structure_flow",
            "structure flow is outside the implemented hydraulic regime",
            "P2",
        ),
    }
}

/// A run-time stop dated with the step and simulation hour the run reached it at. An abort, a
/// step without a finite solution and the two structure stops are run-time stops; any other
/// refusal passes through unchanged.
pub(crate) fn date_stop(mut refusal: Refusal, step: usize, steps: usize, hour: f64) -> Refusal {
    if refusal.feature == "engine.abort"
        || refusal.feature == "engine.structure_flow"
        || refusal.feature == "engine.nonfinite_solution"
        || refusal.feature == "structure.gate_regime_unqualified"
    {
        refusal.detail = at_step(&refusal.detail, step, steps, hour);
    }
    refusal
}

/// The stop of a step whose iteration `k` (from zero) has no finite solution.
fn nonfinite_solution(k: u32) -> Refusal {
    let which = match k {
        0 => "the first iteration".to_owned(),
        k => format!("iteration {}", k + 1),
    };
    Refusal::unsupported(
        "engine.nonfinite_solution",
        format!("{which} of a step has no finite solution"),
        "P1",
    )
}

/// Count an iteration for the plan's `Max Iter WO Improvement` and say whether the loop ends on
/// it: after `limit` iterations in a row that did not bring the error below its best (`0` sets no
/// limit). The best iteration is then restored as at the iteration limit.
fn stalled_out(stalled: &mut u32, improved: bool, limit: u32) -> bool {
    *stalled = if improved { 0 } else { *stalled + 1 };
    limit > 0 && *stalled >= limit
}

/// Time-weighted discharge before this time step, with the first accepted
/// discharge retained for the portion of the window before simulation start.
fn average_rule_flow(samples: &[(f64, f32)], hours: f32) -> f32 {
    let Some(&(end, _)) = samples.last() else {
        return 0.0;
    };
    let start = end - f64::from(hours);
    let mut volume = 0.0;
    for pair in samples.windows(2).rev() {
        let [(lo, q_lo), (hi, q_hi)] = [pair[0], pair[1]];
        let left = lo.max(start);
        let q_left = if left > lo {
            let numerator = (hi as f32 - left as f32) * (q_hi - q_lo);
            q_hi + numerator / (lo as f32 - hi as f32)
        } else {
            q_lo
        };
        volume += (f64::from(q_left) + f64::from(q_hi)) * (hi - left) * 0.5;
        if left == start {
            return (volume / f64::from(hours)) as f32;
        }
    }
    let (first, flow) = samples[0];
    volume += (first - start) * f64::from(flow);
    (volume / f64::from(hours)) as f32
}

/// Result of one time step.
#[derive(Debug, Clone, Copy)]
pub struct StepReport {
    pub iterations: u32,
    pub zerr: f32,
    pub qerr: f32,
    pub zerr_node: usize,
    pub(crate) last_pool: Option<usize>,
    pub converged: bool,
}

/// Native finite-difference clock for a warmup or main step of a coupled model.
#[derive(Debug, Clone, Copy)]
pub struct CoupledStep {
    pub main_step: Option<usize>,
    pub seconds: f32,
    pub theta: f32,
    pub boundary_hour: f32,
}

/// Accepted finite-difference state at the start of a coupled step.
///
/// Nonlinear iteration buffers are recomputed on each trial. Iteration counts include discarded
/// trials, so the linear solve count and the retry diagnostics are outside this checkpoint.
pub struct CoupledStepCheckpoint<'m> {
    model: &'m Model,
    stage: Vec<f32>,
    precise_stage: Vec<f64>,
    discharge: Vec<f32>,
    steady: crate::steady::SteadyState,
    pools: crate::storage::PoolRun<'m>,
    crossing_stages: Vec<[f32; 2]>,
    crossing_best: Vec<[f32; 3]>,
    lateral_flows: Vec<Vec<f32>>,
    lateral_spills: Vec<crate::lateral_weir::Spill>,
    mesh_lateral: Vec<f32>,
    channel_velocity: Vec<f32>,
    total_velocity: Vec<f32>,
}

struct MeshExchange<'a> {
    tailwater: &'a [Vec<Option<f32>>],
    transfers: &'a mut [Vec<f32>],
    culverts: &'a mut [crate::lateral_mesh::MeshCulvert],
    gates: &'a mut [crate::lateral_mesh::MeshGate],
}

impl<'m> Engine<'m> {
    pub fn new(m: &'m Model) -> Self {
        let n = m.net.nodes;
        Self {
            m,
            zold: m.ic.z.clone(),
            zd: m.restart.as_ref().map_or_else(
                || m.ic.z.iter().map(|&z| f64::from(z)).collect(),
                |saved| saved.sections.clone(),
            ),
            qold: m.ic.q.clone(),
            dzc: vec![0.0; n],
            dqc: vec![0.0; n],
            best_dzc: vec![0.0; n],
            best_dqc: vec![0.0; n],
            best_vch: vec![0.0; n],
            best_vtot: vec![0.0; n],
            out_vch: vec![0.0; n],
            out_vtot: vec![0.0; n],
            lateral_state: [vec![0.0; n], vec![0.0; n]],
            best_lateral_state: [vec![0.0; n], vec![0.0; n]],
            inline_stages: m
                .inline_overflows
                .iter()
                .map(|b| [m.ic.z[b.upstream], m.ic.z[b.downstream]])
                .collect(),
            crossing_stages: m.restart.as_ref().map_or_else(
                || {
                    m.bridges
                        .values()
                        .map(|b| [m.ic.z[b.upstream], m.ic.z[b.downstream]])
                        .collect()
                },
                |saved| saved.crossings.clone(),
            ),
            crossing_best: Vec::new(),
            x: vec![0.0; m.net.nrow],
            sys: m.system.clone(),
            sparse: None,
            #[cfg(test)]
            inject: None,
            asm: Assembler::for_model(m),
            solves: 0,
            trace: Trace::open(m),
            steady: m.steady_state,
            pools: {
                let mut pools = crate::storage::PoolRun::new_with_network(
                    &m.storage,
                    &m.storage_weirs,
                    &m.net,
                    m.lateral_weirs().filter_map(|weir| weir.pool_index()),
                );
                pools.seed_reach_heads(&m.net, &m.ic.q);
                pools
            },
            pump_state: m.pump.as_ref().map(|pump| pump.station.state()),
            pump_flow: None,
            pump_rule_state: {
                let mut state = crate::structure_rules::RuleState::default();
                if let Some(rules) = &m.pump_rules {
                    rules.reset(&mut state);
                }
                state
            },
            pump_pool_stage: match m.pump.as_ref().map(|pump| pump.source) {
                Some(Source::Pool { pool, .. }) => m.storage[pool].initial,
                _ => 0.0,
            },
            laterals: m
                .lateral_weirs()
                .map(|weir| LateralRun {
                    flow: vec![0.0; n],
                    spill: Default::default(),
                    best: (vec![0.0; n], Default::default()),
                    gate_work: weir.gate_work(),
                    breach: Default::default(),
                })
                .collect(),
            lateral_initial_ratio: 0.0,
            rule_flow_history: vec![Vec::new(); m.inline_overflows.len()],
            discarded_sweeps: Vec::new(),
            mesh_breaches: crate::lateral_mesh::BreachRuns::new(&m.mesh_laterals),
            mesh_lateral: if m.mesh_laterals.is_empty() {
                Vec::new()
            } else {
                vec![0.0; n]
            },
        }
    }

    /// Once per step, before the iterations: run the pump rules on the accepted state, then,
    /// when the pumps are switched once per step, choose them from the accepted headwater.
    fn prepare_pump(&mut self, pump: &crate::structure_pump::Connection, dt: f32, hour: f32) {
        use crate::structure_rules::ConnectionSource::{
            GateOpening, GateTarget, PoolInflow, PoolStage,
        };
        let m = self.m;
        let headwater = match pump.source {
            Source::Pool { pool, .. } => self.pools.accepted_stage(pool),
            Source::Section(s) => self.zold[s],
        };
        if let Some(rules) = &m.pump_rules {
            // Rules read the pool one step further back than the sections.
            let pool_stage = self.pump_pool_stage;
            let inline = &self.asm.inline;
            let connection_sample = |node: usize, source| match source {
                PoolStage => pool_stage,
                GateTarget => m
                    .inline_overflows
                    .iter()
                    .position(|s| s.schematic_node + 1 == node)
                    .and_then(|i| inline[i].rules.gate_target())
                    .expect("rule source validated in model"),
                GateOpening | PoolInflow => unreachable!("refused in model"),
            };
            rules.advance(
                &mut self.pump_rule_state,
                &mut [],
                crate::structure_rules::RuleStep {
                    start: m.sim_start,
                    hour,
                    dt,
                    stages: &self.zold,
                    flows: &self.qold,
                    connection_sample: &connection_sample,
                    structure_discharge: &|_, _| unreachable!("refused in model"),
                    desired_opening: &|_, _, _, _| unreachable!("pump rules drive no gate"),
                },
            );
            self.pump_pool_stage = headwater;
        }
        if m.pump_switch_once {
            let state = self.pump_state.as_mut().expect("initialized pump state");
            pump.station
                .switch(state, &self.pump_rule_state.pumps, headwater);
            pump.station.ramp(state, dt / 60.0);
        }
    }

    /// Energy-option junction offsets for the coming assembly (one standard step per junction and
    /// solve; P1-02 section 7).
    fn energy_offsets(&mut self, theta: f32) -> Result<(), Refusal> {
        let Some(st) = self.m.steady.as_ref() else {
            return Ok(());
        };
        if !st.energy.is_empty() && self.asm.junction_offset.len() != self.m.net.nodes {
            self.asm.junction_offset = vec![0.0; self.m.net.nodes];
        }
        for j in &st.energy {
            let off = j.offset(
                &st.ctx,
                &mut self.steady,
                &st.xs,
                &self.zold,
                &self.dzc,
                &self.qold,
                &self.dqc,
                theta,
            )?;
            for &(f, _) in &j.branches {
                self.asm.junction_offset[f] = off;
            }
        }
        if !st.confluences.is_empty() {
            self.asm.junction_stage.resize(self.m.net.nodes, None);
            let it = Iterate {
                zold: &self.zold,
                qold: &self.qold,
                dzc: &self.dzc,
                dqc: &self.dqc,
                theta,
                dt: 0.0,
                t_bc: 0.0,
            };
            for j in &st.confluences {
                j.fill_stages(
                    &st.ctx,
                    &mut self.steady,
                    &st.xs,
                    &it,
                    &mut self.asm.junction_stage,
                )?;
            }
        }
        Ok(())
    }

    /// Advances one time step of size `dt` with boundary values at the float32 hour clock `t_bc`.
    pub fn step(&mut self, dt: f32, theta: f32, t_bc: f32) -> Result<StepReport, Refusal> {
        if self.m.net.mesh_end() {
            return Err(Refusal::invalid("direct mesh flow is required"));
        }
        if !self.m.mesh_laterals.is_empty() {
            return Err(Refusal::invalid("coupled mesh tailwaters are required"));
        }
        self.step_inner(dt, theta, t_bc, None, None)
    }

    /// Advance a 1D trial with the discharge supplied by the upstream mesh, in cfs.
    pub fn step_with_direct_mesh_inflow(
        &mut self,
        clock: CoupledStep,
        discharge: f32,
    ) -> Result<StepReport, Refusal> {
        if !self.m.net.upstream_mesh || !discharge.is_finite() {
            return Err(Refusal::invalid("invalid direct mesh inflow or model"));
        }
        self.step_inner(
            clock.seconds,
            clock.theta,
            clock.boundary_hour,
            None,
            Some(discharge),
        )
    }

    /// Advance a 1D trial with the water surface of the downstream mesh at the reach end, in ft.
    pub fn step_with_direct_mesh_stage(
        &mut self,
        clock: CoupledStep,
        stage: f32,
    ) -> Result<StepReport, Refusal> {
        if !self.m.net.downstream_mesh || !stage.is_finite() {
            return Err(Refusal::invalid("invalid direct mesh stage or model"));
        }
        self.step_inner(
            clock.seconds,
            clock.theta,
            clock.boundary_hour,
            None,
            Some(stage),
        )
    }

    /// Advance with one held receiving-cell stage per lateral crest piece. Dry cells use `None`.
    /// Transfers are in cfs, positive from the finite-difference reach into the mesh.
    pub fn step_with_mesh_tailwater(
        &mut self,
        clock: CoupledStep,
        tailwater: &[Vec<Option<f32>>],
        transfers: &mut [Vec<f32>],
    ) -> Result<StepReport, Refusal> {
        self.step_with_mesh_exchange(clock, tailwater, transfers, &mut [], &mut [])
    }

    /// The laterals into 2D areas as they stand, with every breach opened so far.
    pub fn mesh_laterals(&self) -> &[crate::lateral_mesh::LateralMesh] {
        &self.mesh_breaches.weirs
    }

    /// One state per lateral into a 2D area for the flow through a breach that is still a pipe.
    /// The caller sets each tailwater before the step.
    pub fn mesh_pipes_mut(&mut self) -> &mut [crate::lateral_mesh::MeshPipe] {
        &mut self.mesh_breaches.pipes
    }

    pub fn mesh_pipes(&self) -> &[crate::lateral_mesh::MeshPipe] {
        &self.mesh_breaches.pipes
    }

    /// Elapsed seconds at which the breach of a lateral into a 2D area started.
    pub fn mesh_breach_started_at(&self, lateral: usize) -> Option<f64> {
        self.mesh_breaches.started_at(lateral)
    }

    /// Advance the breaches of the laterals into 2D areas for the step `clock`, before its
    /// tailwaters are sampled. Return the laterals whose opening, and so whose crest pieces,
    /// changed.
    pub fn advance_mesh_breaches(&mut self, clock: CoupledStep) -> Result<Vec<usize>, Refusal> {
        self.mesh_breaches.advance(
            &self.m.mesh_laterals,
            &self.zold,
            clock.boundary_hour,
            clock.seconds,
        )
    }

    /// [`Self::step_with_mesh_tailwater`] with one [`MeshCulvert`](crate::lateral_mesh::MeshCulvert)
    /// per lateral that carries a culvert group and one [`MeshGate`](crate::lateral_mesh::MeshGate)
    /// per lateral that carries a gate group, each in lateral order: their outlet-cell tailwater
    /// is held over the step and their flows and reported values are written back.
    pub fn step_with_mesh_exchange(
        &mut self,
        clock: CoupledStep,
        tailwater: &[Vec<Option<f32>>],
        transfers: &mut [Vec<f32>],
        culverts: &mut [crate::lateral_mesh::MeshCulvert],
        gates: &mut [crate::lateral_mesh::MeshGate],
    ) -> Result<StepReport, Refusal> {
        let weirs = &self.mesh_breaches.weirs;
        let culverted = weirs.iter().filter(|weir| weir.culvert.is_some()).count();
        if culverts.len() != culverted || culverts.iter().any(|c| !c.tailwater.is_finite()) {
            return Err(Refusal::invalid("lateral culvert tailwater shape"));
        }
        let gated: Vec<_> = weirs.iter().filter(|weir| weir.gate.is_some()).collect();
        if gates.len() != gated.len()
            || gates.iter().zip(&gated).any(|(gate, weir)| {
                let openings = weir.gate_stations().len();
                gate.tailwater.len() != openings
                    || gate.flows.len() != openings
                    || gate.tailwater.iter().any(|z| !z.is_finite())
            })
        {
            return Err(Refusal::invalid("lateral gate tailwater shape"));
        }
        if weirs.is_empty()
            || tailwater.len() != weirs.len()
            || transfers.len() != weirs.len()
            || weirs
                .iter()
                .zip(tailwater)
                .zip(transfers.iter())
                .any(|((weir, z), q)| {
                    z.len() != weir.pieces.len()
                        || q.len() != z.len()
                        || z.iter().flatten().any(|z| !z.is_finite())
                })
        {
            return Err(Refusal::invalid("lateral mesh tailwater or transfer shape"));
        }
        self.step_inner(
            clock.seconds,
            clock.theta,
            clock.boundary_hour,
            Some(MeshExchange {
                tailwater,
                transfers,
                culverts,
                gates,
            }),
            None,
        )
    }

    /// Whether the solution is finite and leaves every stage and discharge finite when it is
    /// applied. Changes nothing.
    fn update_is_finite(&self, first: bool) -> bool {
        let after =
            |old: f32, change: f32, x: f32| old + if first { x } else { change + RELAX * x };
        self.x.iter().all(|x| x.is_finite())
            && (0..self.m.net.nodes).all(|i| {
                let xz = self.x[self.m.net.col_z(i) - 1];
                let xq = self.x[self.m.net.col_q(i) - 1];
                after(self.zold[i], self.dzc[i], xz).is_finite()
                    && after(self.qold[i], self.dqc[i], xq).is_finite()
            })
            && self.pools.update_is_finite(&self.x, first)
    }

    /// Whether the changes of the step leave every accepted stage and discharge finite.
    fn changes_are_finite(&self) -> bool {
        (0..self.m.net.nodes).all(|i| {
            ((self.zd[i] + f64::from(self.dzc[i])) as f32).is_finite()
                && (self.qold[i] + self.dqc[i]).is_finite()
        }) && self.pools.changes_are_finite()
    }

    fn step_inner(
        &mut self,
        dt: f32,
        theta: f32,
        t_bc: f32,
        mut mesh: Option<MeshExchange<'_>>,
        direct_inflow: Option<f32>,
    ) -> Result<StepReport, Refusal> {
        let m = self.m;
        let p = &m.params;
        let n = m.net.nodes;
        self.dzc.iter_mut().for_each(|v| *v = 0.0);
        self.dqc.iter_mut().for_each(|v| *v = 0.0);
        if let Some(region) = &m.routing {
            let Some(crate::model::ExternalBc::Flow(k)) = m.bc_up[0] else {
                return Err(Refusal::invalid(
                    "routing region without an upstream flow boundary",
                ));
            };
            let inflow = m.bc.flow[k].at_hours(t_bc);
            region
                .advance(
                    &m.tables,
                    &m.len_ch,
                    &m.len_ob,
                    &self.qold,
                    inflow,
                    dt,
                    &mut self.asm.routed,
                )
                .map_err(|node| {
                    Refusal::unsupported(
                        "engine.stage_below_invert",
                        format!("routed section {} has no property values", node + 1),
                        "P1",
                    )
                })?;
        }
        if self.asm.inline.len() != m.inline_overflows.len() {
            self.asm.prepare(m, &self.sys);
        }
        // Before the inline rules move on, so a gate target is the previous step's.
        if let Some(pump) = &m.pump {
            self.prepare_pump(pump, dt, t_bc);
        }
        for (index, inline) in m.inline_overflows.iter().enumerate() {
            let Some(rules) = &inline.rules else {
                continue;
            };
            let start_hour =
                ((f64::from(t_bc) * 3600.0).round() as i64 - p.dt_whole_s).max(0) as f32 / 3600.0;
            let connection_sample = |node: usize, source| {
                use crate::structure_rules::ConnectionSource::{
                    GateOpening, GateTarget, PoolInflow, PoolStage,
                };
                match source {
                    GateOpening => m
                        .storage_weirs
                        .iter()
                        .filter_map(crate::storage_connection::Weir::gate)
                        .find(|gate| gate.schematic_node == node)
                        .expect("rule group validated in model")
                        .schedule
                        .opening_at(start_hour),
                    PoolInflow => m.storage[node].inflow_at(start_hour),
                    PoolStage | GateTarget => unreachable!("sources of pump rules only"),
                }
            };
            let structure_discharge = |node, lookback: Option<f32>| {
                let source = m
                    .inline_overflows
                    .iter()
                    .position(|s| s.schematic_node + 1 == node)
                    .expect("rule flow source validated in model");
                match self.rule_flow_history[source].last() {
                    None => self.qold[m.inline_overflows[source].upstream],
                    Some(&(_, flow)) => lookback.map_or(flow, |hours| {
                        average_rule_flow(&self.rule_flow_history[source], hours)
                    }),
                }
            };
            let desired_opening = |gate, discharge, previous, bounds| {
                inline.desired_opening(
                    m,
                    gate,
                    discharge,
                    [&self.zold, &self.qold],
                    previous,
                    bounds,
                )
            };
            let step = || crate::structure_rules::RuleStep {
                start: m.sim_start,
                hour: t_bc,
                dt,
                stages: &self.zold,
                flows: &self.qold,
                connection_sample: &connection_sample,
                structure_discharge: &structure_discharge,
                desired_opening: &desired_opening,
            };
            if let Some(lateral) = &m.lateral_rules {
                lateral.advance(&mut self.asm.lateral_rule_state, &mut [], step());
            }
            let state = &mut self.asm.inline[index];
            rules.advance(&mut state.rules, &mut state.openings, step());
        }
        self.pools.begin_solve();
        let mut last = StepReport {
            iterations: 0,
            zerr: 0.0,
            qerr: 0.0,
            zerr_node: 0,
            last_pool: None,
            converged: false,
        };
        // Minimum-error bookkeeping (P1-01 section 2.6): e = ZErr / ZTol (no storage areas; QErr
        // is not part of the measure); saved when k == 0 or best >= e (a tie takes the later
        // iteration); restored after the loop when best < e_last.
        let mut best = f32::INFINITY;
        let mut best_rep = last;
        let mut last_error = f32::INFINITY;
        // Iterations since the error measure last fell below its best (the plan's `Max Iter WO
        // Improvement`).
        let mut stalled = 0u32;
        let mut best_transfer = mesh.as_ref().map(|exchange| exchange.transfers.to_vec());
        for k in 0..=p.max_iter {
            self.energy_offsets(theta)?;
            let flags = self.asm.assemble_with_direct_inflow(
                m,
                &Iterate {
                    zold: &self.zold,
                    qold: &self.qold,
                    dzc: &self.dzc,
                    dqc: &self.dqc,
                    theta,
                    dt,
                    t_bc,
                },
                &mut self.sys,
                direct_inflow,
            );
            if flags.unsupported_structure_flow {
                return Err(structure_flow_refusal(self.asm.structure_stop.take()));
            }
            if let Some(node) = flags.below_invert {
                return Err(Refusal::unsupported(
                    "engine.stage_below_invert",
                    format!(
                        "stage below the invert at node {} (the extension-warning path is not \
                         specified numerically)",
                        node + 1
                    ),
                    "P1",
                ));
            }
            self.pools.prepare_iteration(theta, t_bc);
            self.pools.assemble_hydrographs(&mut self.sys);
            self.pools.assemble_connections(&mut self.sys, theta)?;
            for reach in &m.net.reaches {
                // The end section stands at the pool's level. The equation takes the row its end
                // leaves open: the first section's flow row or the last section's stage row.
                for (end, node, row) in [
                    (&reach.upstream, reach.first, m.net.col_q(reach.first)),
                    (&reach.downstream, reach.last, m.net.col_z(reach.last)),
                ] {
                    let EndKind::StorageStage {
                        pool,
                        row: pool_row,
                    } = *end
                    else {
                        continue;
                    };
                    let slot = m.profile.index(row, pool_row).ok_or_else(|| {
                        Refusal::invalid(format!(
                            "missing reach storage skyline entry ({row}, {pool_row})"
                        ))
                    })?;
                    self.sys.a[slot] = -theta;
                    self.sys.set(row, m.net.col_z(node), theta);
                    self.sys.rhs[row - 1] = self.pools.assembly_stage(pool) - self.asm.z[node];
                }
            }
            self.pools
                .assemble_reach_attachments(&m.net, &self.asm.q, &mut self.sys, theta)?;
            if let Some(pump) = &m.pump {
                let outlet = pump.station.outlet_connection;
                let headwater = match pump.source {
                    Source::Pool { pool, .. } => self.pools.assembly_stage(pool),
                    Source::Section(s) => self.asm.z[s],
                };
                let state = self.pump_state.as_mut().expect("initialized pump state");
                if !m.pump_switch_once {
                    pump.station
                        .switch(state, &self.pump_rule_state.pumps, headwater);
                }
                let flow = pump.station.flow(state, headwater, self.asm.z[outlet]);
                match pump.source {
                    Source::Pool { pool, row } => {
                        self.sys.rhs[row - 1] -= flow.discharge;
                        self.pools.add_pump_outflow(pool, flow.discharge);
                    }
                    Source::Section(s) => {
                        let dx = self.asm.segment_length(m, s);
                        self.sys.rhs[m.net.col_z(s) - 1] -= flow.discharge / dx;
                    }
                }
                let dx = self.asm.segment_length(m, outlet);
                self.sys.rhs[m.net.col_z(outlet) - 1] += flow.discharge / dx;
                self.pump_flow = Some(flow);
            }
            for (weir, run) in m.lateral_weirs().zip(&mut self.laterals) {
                run.breach.advance(weir, &self.asm.z, t_bc, dt)?;
                run.spill = run.breach.weir(weir).assemble(
                    m,
                    &self.asm,
                    &mut self.sys,
                    theta,
                    t_bc,
                    self.lateral_initial_ratio,
                    run.gate_work.as_mut(),
                    &mut run.flow,
                    &mut self.pools,
                )?;
            }
            self.pools.assemble_storage(&mut self.sys, dt);
            if let Some(exchange) = &mut mesh {
                crate::lateral_mesh::assemble(
                    m,
                    &self.mesh_breaches.weirs,
                    &mut self.mesh_breaches.pipes,
                    &self.asm,
                    &mut self.sys,
                    theta,
                    t_bc,
                    exchange.tailwater,
                    exchange.transfers,
                    exchange.culverts,
                    exchange.gates,
                )?;
            }
            // A reach that takes its inflow from a 2D area: HEC-RAS adds every nonzero
            // coefficient of the first node's stage row, and that row's right-hand side, into the
            // node's flow row in binary32, once per matrix build and before the solve.
            // Stated as an assumption and checked against HEC-RAS 7.0.2 results. The preprocessor
            // gives the flow row of a reach headed by a storage area the same extra columns, and
            // without the addition that row has no pivot. Only the direct 1D/2D interface route
            // (Gate::DirectInterface) and the pool network build such networks.
            for (r, reach) in m.net.reaches.iter().enumerate() {
                let pool_head = matches!(reach.upstream, EndKind::StorageStage { .. });
                if !(pool_head || (r == 0 && m.net.upstream_mesh)) {
                    continue;
                }
                let (flow_row, stage_row) = (m.net.col_q(reach.first), m.net.col_z(reach.first));
                if let Err((row, column)) = self.sys.add_row(flow_row, stage_row) {
                    return Err(Refusal::invalid(format!(
                        "reach {} head row add has no slot at ({row}, {column})",
                        r + 1
                    )));
                }
            }
            if self
                .trace
                .as_ref()
                .is_some_and(|t| self.solves >= t.max_solves)
            {
                self.trace = None;
            }
            if let Some(t) = self.trace.as_mut() {
                put_f32(&mut t.gauss_in, &self.sys.a);
                put_f32(&mut t.gauss_in, &self.sys.rhs);
            }
            if self.m.params.pardiso {
                let sparse = match &mut self.sparse {
                    Some(solver) => solver,
                    slot @ None => slot.insert(crate::sparse::SparseSolver::new(
                        &self.m.profile,
                        self.m.params.cores,
                    )?),
                };
                sparse.solve(&mut self.sys, &mut self.x)?;
            } else {
                self.sys.solve(&mut self.x);
            }
            if let Some(t) = self.trace.as_mut() {
                put_f32(&mut t.gauss_out, &self.x);
            }
            #[cfg(test)]
            if let Some((solve, row, value)) = self.inject
                && solve == self.solves
            {
                self.x[row - 1] = value;
            }
            self.solves += 1;
            // Reject an invalid solution or an update that would overflow before it can
            // change the state. Under 6.6 a later iteration retries halfway back to the
            // starting state, keeping the best finite iteration if the limit is reached.
            if !self.update_is_finite(k == 0) {
                if k == 0 || !p.overflow_steps_back {
                    return Err(nonfinite_solution(k));
                }
                for change in self.dzc.iter_mut().chain(&mut self.dqc) {
                    *change *= 0.5;
                }
                self.pools.halve_changes();
                last = StepReport {
                    iterations: k,
                    zerr: f32::NAN,
                    qerr: f32::NAN,
                    converged: false,
                    ..last
                };
                continue;
            }
            // Measures on the raw increments, then the update.
            let (mut zerr, mut qerr, mut zn) = (0.0f32, 0.0f32, 0usize);
            for i in 0..n {
                let xq = self.x[m.net.col_q(i) - 1];
                let xz = self.x[m.net.col_z(i) - 1];
                if xz.abs() > zerr {
                    zerr = xz.abs();
                    zn = i;
                }
                if xq.abs() > qerr {
                    qerr = xq.abs();
                }
                if k == 0 {
                    self.dzc[i] = xz;
                    self.dqc[i] = xq;
                } else {
                    self.dzc[i] += RELAX * xz;
                    self.dqc[i] += RELAX * xq;
                }
                // Bed clamp: a stage at or below ZMN (the table invert + 0.01 ft) is reset to
                // ZMN + ZTol, as dZc = (ZMN - Z_old) + ZTol; the measure adds the clamp
                // adjustment to |x| (native order).
                let inv = m.tables[i].invert();
                let znew = self.zold[i] + self.dzc[i];
                if znew <= inv {
                    let before = self.dzc[i];
                    self.dzc[i] = (inv - self.zold[i]) + p.ztol;
                    let meas = (self.dzc[i] - before).abs() + xz.abs();
                    if meas > zerr {
                        zerr = meas;
                        zn = i;
                    }
                }
            }
            let (sa_error, pool) = self.pools.update_deltas(&self.x, k == 0);
            let ratio = zerr.abs() / p.ztol;
            let sa_ratio = pool.map_or(0.0, |_| sa_error / p.zsatol);
            let last_pool = pool.filter(|_| sa_ratio > ratio);
            let e = ratio.max(sa_ratio);
            last_error = e;
            let converged = zerr.abs() < p.ztol
                && (pool.is_none() || sa_error < p.zsatol)
                && qerr.abs() < p.qtol
                && !flags.extension;
            let stop_stalled = stalled_out(
                &mut stalled,
                k == 0 || e < best,
                p.max_iter_without_improvement,
            );
            last = StepReport {
                iterations: k,
                zerr,
                qerr,
                zerr_node: zn,
                last_pool,
                converged,
            };
            if k == 0 || (best >= e && !zerr.is_nan() && !qerr.is_nan()) {
                // The written velocities of a restored step are those of the saved
                // iteration's assembly (R4_thrc, 482 restored steps, bitwise).
                self.best_vch.copy_from_slice(&self.asm.vch);
                self.best_vtot.copy_from_slice(&self.asm.vtot);
                if !self.laterals.is_empty() {
                    let [z, q] = &mut self.best_lateral_state;
                    z.copy_from_slice(&self.asm.z);
                    q.copy_from_slice(&self.asm.q);
                    for run in &mut self.laterals {
                        run.best.0.copy_from_slice(&run.flow);
                        run.best.1 = run.spill;
                    }
                }
                best = e;
                best_rep = last;
                self.best_dzc.copy_from_slice(&self.dzc);
                self.best_dqc.copy_from_slice(&self.dqc);
                self.pools.save();
                self.mesh_breaches.save();
                self.crossing_best.clear();
                for bridge in m.bridges.values() {
                    let [u, d] = [bridge.upstream, bridge.downstream];
                    self.crossing_best.push([
                        self.qold[u] + self.dqc[u],
                        self.zold[u] + self.dzc[u],
                        self.zold[d] + self.dzc[d],
                    ]);
                }
                if let Some((exchange, best)) = mesh.as_ref().zip(best_transfer.as_mut()) {
                    best.clone_from_slice(exchange.transfers);
                }
            }
            if converged || stop_stalled {
                break;
            }
        }
        // After the loop (only for an unconverged step after at least one iteration): restore the saved iteration when it
        // was strictly better than the last or an error is NaN. The recorded errors and location
        // become the restored iteration's; the recorded count stays the last iteration's.
        if !last.converged
            && last.iterations > 0
            && (best < last_error || last.zerr.is_nan() || last.qerr.is_nan())
        {
            self.dzc.copy_from_slice(&self.best_dzc);
            self.dqc.copy_from_slice(&self.best_dqc);
            self.pools.restore();
            self.mesh_breaches.restore();
            if let Some((exchange, best)) = mesh.as_mut().zip(best_transfer.as_ref()) {
                exchange.transfers.clone_from_slice(best);
            }
            last.zerr = best_rep.zerr;
            last.qerr = best_rep.qerr;
            last.zerr_node = best_rep.zerr_node;
            self.out_vch.copy_from_slice(&self.best_vch);
            self.out_vtot.copy_from_slice(&self.best_vtot);
            // The lateral structure rows are the saved iteration's too (BaldEagleDamBrk p04 step
            // 5119: the native total and tailwater are the restored pool row's, bitwise).
            self.lateral_state.clone_from(&self.best_lateral_state);
            for run in &mut self.laterals {
                run.flow.copy_from_slice(&run.best.0);
                run.spill = run.best.1;
            }
        } else {
            if !self.laterals.is_empty() {
                let [z, q] = &mut self.lateral_state;
                z.copy_from_slice(&self.asm.z);
                q.copy_from_slice(&self.asm.q);
            }
            // Without a restore the recorded errors are the last iteration's, but the recorded
            // location is still the minimum-error iteration's (MN07, 31 converged steps).
            last.zerr_node = best_rep.zerr_node;
            self.out_vch.copy_from_slice(&self.asm.vch);
            self.out_vtot.copy_from_slice(&self.asm.vtot);
        }
        if last.zerr > p.dz_abort {
            return Err(Refusal::unsupported(
                "engine.abort",
                format!(
                    "stage change {} exceeds the abort tolerance {}",
                    last.zerr, p.dz_abort
                ),
                "P1",
            ));
        }
        // Last, before the accepted state changes: what is committed is finite, restored or not.
        if !self.changes_are_finite() {
            return Err(nonfinite_solution(last.iterations));
        }
        if let Some(exchange) = mesh.as_ref() {
            self.mesh_lateral.fill(0.0);
            let mut culverts = exchange.culverts.iter();
            let mut gates = exchange.gates.iter();
            let breaches = &self.mesh_breaches;
            for ((weir, pipe), transfers) in breaches
                .weirs
                .iter()
                .zip(&breaches.pipes)
                .zip(exchange.transfers.iter())
            {
                if let Some(station) = weir.breach_station() {
                    self.mesh_lateral[weir.control_section(station)] -= pipe.flow;
                }
                for (piece, &flow) in weir.pieces.iter().zip(transfers) {
                    self.mesh_lateral[piece.headwater_ends[0]] -= flow;
                }
                // HEC-RAS 7.0.2 also books culvert and gate flow in `Flow Lateral`, at the
                // section the flow leaves from (Muncie RS 7300 at station 3000: RS 4185.719).
                if let Some(station) = weir.culvert_station()
                    && let Some(culvert) = culverts.next()
                {
                    self.mesh_lateral[weir.control_section(station)] -= culvert.values[0];
                }
                if weir.gate.is_some()
                    && let Some(gate) = gates.next()
                {
                    for (station, &flow) in weir.gate_stations().into_iter().zip(&gate.flows) {
                        self.mesh_lateral[weir.control_section(station)] -= flow;
                    }
                }
            }
        }
        // Step end: stages accumulate in double and are rounded once to
        // float; a stage at or below ZMN + 1.1 ZTol is held there. Flows add in float.
        let floor_add = p.ztol * 1.1;
        // The structure series writes the float32 sum before the section stage is updated in f64.
        for (s, stages) in m.inline_overflows.iter().zip(&mut self.inline_stages) {
            *stages = [s.upstream, s.downstream].map(|i| self.zold[i] + self.dzc[i]);
        }
        for (bridge, stages) in m.bridges.values().zip(&mut self.crossing_stages) {
            *stages = [bridge.upstream, bridge.downstream].map(|i| self.zold[i] + self.dzc[i]);
        }
        // An accepted crossing state in the gap of its rating table ends the solve; the native
        // headwater there is not reproduced (BaldEagle p01 RS 23828, 1.1 ft).
        crate::structure_bridge::check_accepted_crossings(
            &m.bridges,
            &self.crossing_stages,
            &self.asm,
            |i| self.qold[i] + self.dqc[i],
            Some(t_bc),
        )?;
        for i in 0..n {
            let zd = f64::from(self.dzc[i]) + self.zd[i];
            let mut z = zd as f32;
            self.zd[i] = zd;
            let zmn = m.tables[i].invert();
            if z <= floor_add + zmn {
                let unclamped = z;
                z = zmn + floor_add;
                self.zd[i] = f64::from(z);
                // Native output raises the error value here while retaining the solver's
                // iteration location. Net3 step 133, for example, reports node 13 even
                // though the floor assignment at node 3 supplies the larger error.
                let err = (unclamped - z).abs();
                if last.zerr < err {
                    last.zerr = err;
                }
            }
            self.zold[i] = z;
            self.qold[i] += self.dqc[i];
        }
        if m.lateral_rules.is_some()
            || m.inline_overflows.iter().any(|inline| {
                inline
                    .rules
                    .as_ref()
                    .is_some_and(|rules| rules.structure_sources().next().is_some())
            })
        {
            for (index, inline) in m.inline_overflows.iter().enumerate() {
                let hour = self.rule_flow_history[index]
                    .last()
                    .map_or(0.0, |(last, _)| last + f64::from(dt) / 3600.0);
                let accepted = self.qold[inline.upstream];
                let flow = self.asm.inline[index].flow.map_or(accepted, |value| {
                    let q = value.total.discharge;
                    if q == 0.0 { 0.0 } else { q * (accepted / q) }
                });
                self.rule_flow_history[index].push((hour, flow));
            }
        }
        self.pools.commit_coupled_stages();
        if let Some(state) = &mut self.pump_state {
            state.accept();
        }
        if let Some(t) = self.trace.as_mut() {
            use std::io::Write;
            put_f32(&mut t.update, &self.zold);
            put_f32(&mut t.update, &self.qold);
            for z in &self.zd {
                let _ = t.update.write_all(&z.to_le_bytes());
            }
            let _ = t.update.flush();
            let _ = t.gauss_in.flush();
            let _ = t.gauss_out.flush();
        }
        Ok(last)
    }

    /// Runs the warm-up and the whole simulation window.
    pub fn run(&mut self) -> Result<Output, Refusal> {
        if self.m.net.mesh_end() {
            return Err(Refusal::invalid("direct mesh flow is required"));
        }
        self.run_using(|engine, clock| engine.step(clock.seconds, clock.theta, clock.boundary_hour))
    }

    /// Drive the native FD output clock while a caller supplies the upstream 2D discharge.
    pub fn run_with_direct_mesh(
        &mut self,
        advance: impl FnMut(&mut Self, CoupledStep) -> Result<StepReport, Refusal>,
    ) -> Result<Output, Refusal> {
        if !self.m.net.mesh_end() {
            return Err(Refusal::invalid("no direct mesh connection"));
        }
        self.run_using(advance)
    }

    /// Save the accepted state before a driver tries the coupled step.
    ///
    /// Covers finite-difference cross sections, rated river crossings, storage areas, and
    /// lateral structures. Inline controls and pumps require their own retry qualification.
    pub fn checkpoint_coupled_step(&self) -> Result<CoupledStepCheckpoint<'m>, Refusal> {
        if !self.m.inline_overflows.is_empty() || self.m.pump.is_some() {
            return Err(Refusal::unsupported(
                "network.coupled_retry_state",
                "inline structures or pumps in a coupled retry",
                "P4C",
            ));
        }
        Ok(CoupledStepCheckpoint {
            model: self.m,
            stage: self.zold.clone(),
            precise_stage: self.zd.clone(),
            discharge: self.qold.clone(),
            steady: self.steady,
            pools: self.pools.clone(),
            crossing_stages: self.crossing_stages.clone(),
            crossing_best: self.crossing_best.clone(),
            lateral_flows: self.laterals.iter().map(|run| run.flow.clone()).collect(),
            lateral_spills: self.laterals.iter().map(|run| run.spill).collect(),
            mesh_lateral: self.mesh_lateral.clone(),
            channel_velocity: self.out_vch.clone(),
            total_velocity: self.out_vtot.clone(),
        })
    }

    /// Restore the pre-step state and retain the discarded trial in the iteration diagnostics.
    pub fn retry_coupled_step(
        &mut self,
        checkpoint: &CoupledStepCheckpoint<'m>,
        report: StepReport,
    ) -> Result<(), Refusal> {
        if !std::ptr::eq(checkpoint.model, self.m) {
            return Err(Refusal::invalid(
                "coupling checkpoint belongs to a different model",
            ));
        }
        self.zold.copy_from_slice(&checkpoint.stage);
        self.zd.copy_from_slice(&checkpoint.precise_stage);
        self.qold.copy_from_slice(&checkpoint.discharge);
        self.steady = checkpoint.steady;
        self.pools.clone_from(&checkpoint.pools);
        self.crossing_stages.clone_from(&checkpoint.crossing_stages);
        self.crossing_best.clone_from(&checkpoint.crossing_best);
        for ((run, flow), &spill) in self
            .laterals
            .iter_mut()
            .zip(&checkpoint.lateral_flows)
            .zip(&checkpoint.lateral_spills)
        {
            run.flow.copy_from_slice(flow);
            run.spill = spill;
        }
        self.mesh_lateral.copy_from_slice(&checkpoint.mesh_lateral);
        self.out_vch.copy_from_slice(&checkpoint.channel_velocity);
        self.out_vtot.copy_from_slice(&checkpoint.total_velocity);
        self.discard_sweep(report);
        Ok(())
    }

    /// Record a main-step solve that a 1D-2D coupling retry is about to discard.
    pub fn discard_sweep(&mut self, report: StepReport) {
        self.discarded_sweeps.push(report);
    }

    /// Runs both native FD clocks while a coupled driver coordinates the domain steps.
    pub fn run_with_mesh(
        &mut self,
        advance: impl FnMut(&mut Self, CoupledStep) -> Result<StepReport, Refusal>,
    ) -> Result<Output, Refusal> {
        if self.m.mesh_laterals.is_empty() {
            return Err(Refusal::invalid("no lateral mesh connections"));
        }
        self.run_using(advance)
    }

    fn run_using(
        &mut self,
        mut advance: impl FnMut(&mut Self, CoupledStep) -> Result<StepReport, Refusal>,
    ) -> Result<Output, Refusal> {
        let m = self.m;
        let p = &m.params;
        let n = m.net.nodes;
        let rows = m.steps / m.out_stride + 1;
        let mut out = Output {
            pools: vec![crate::storage::PoolOutput::default(); m.storage.len()],
            storage_connections: vec![Default::default(); m.storage_weirs.len()],
            lateral_weirs: vec![Default::default(); self.laterals.len()],
            start_wse: [m.ic.z.clone(), Vec::new()],
            start_q: [m.ic.q.clone(), Vec::new()],
            warmup_steps: p.warmup_steps as usize,
            crossings: vec![Default::default(); m.bridges.len()],
            inline_output: m
                .inline_overflows
                .iter()
                .map(crate::structure_output::InlineOutput::new)
                .collect(),
            wse: Vec::with_capacity(rows * n),
            flow: Vec::with_capacity(rows * n),
            flow_volume: Vec::with_capacity(rows * n),
            iterations: Vec::with_capacity(m.steps + 1),
            iteration_error: Vec::with_capacity(m.steps + 1),
            ..Default::default()
        };
        self.asm.prepare(m, &self.sys);
        // The initial condition is checked like an accepted step: a crossing that starts in the
        // gap of its rating table has no qualified headwater.
        crate::structure_bridge::check_accepted_crossings(
            &m.bridges,
            &self.crossing_stages,
            &self.asm,
            |i| self.qold[i],
            None,
        )?;
        let os = &m.outputs;
        let ns = os.slices;
        out.last_iteration = vec![0; n];
        out.max_iteration = vec![0; n];
        out.pool_last_iteration = vec![0; m.storage.len()];
        out.pool_max_iteration = vec![0; m.storage.len()];
        let mut fd_now = vec![0.0f32; ns];
        let mut fd_lo = vec![0.0f32; ns];
        if !os.fdist.is_empty() {
            // Native initial values: 0 and 3.4e38; slices beyond a section's own count keep them.
            out.fd_max = vec![0.0; n * ns];
            out.fd_min = vec![3.4e38; n * ns];
        }
        let inflow: Vec<usize> = m
            .net
            .reaches
            .iter()
            .zip(&m.bc_up)
            .filter(|(_, b)| b.is_some())
            .map(|(r, _)| r.first)
            .collect();
        let outflow: Vec<usize> = m
            .net
            .reaches
            .iter()
            .zip(&m.bc_down)
            .filter(|(_, b)| b.is_some())
            .map(|(r, _)| r.last)
            .collect();
        let dt_h = p.dt_whole_s as f64 / 3600.0;
        let warmup_dt_h = if p.river_warmup_dt_s < p.dt_s {
            f64::from(p.river_warmup_dt_s) / 3600.0
        } else {
            dt_h
        };
        let warmup_dt64 = 3600.0 * warmup_dt_h;
        // A single initialization solve is the time-zero solve and enters volume accounting.
        // For a multi-step warm-up, accounting starts after the warm-up finishes.
        let account_time_zero = p.warmup_steps == 1;
        if account_time_zero {
            out.volume_start = self.total_volume();
            out.sa_start = self.pools.starting_volume();
        }
        let mut first_done = false;
        let mut row0 = None;
        let warmup_guard =
            (p.warmup_steps > 0).then(fast_unsteady_results::bench_window::enter_warmup);
        for warmup in 0..p.warmup_steps {
            if m.inline_overflows
                .iter()
                .any(|inline| !inline.fixed_during_warmup(self.zold[inline.upstream], p.dt_s))
            {
                return Err(crate::structure_path::unsupported(
                    "elevation-controlled opening changes during warm-up",
                ));
            }
            if let Some(weir) = m.lateral_weirs().find(|weir| weir.uses_initial_ratio()) {
                self.lateral_initial_ratio = weir.initial_ratio(p.warmup_steps, warmup);
            }
            // Warm-up: computation interval and the plan theta (P1-01 section 5.2, C:
            // "Theta Warmup" and DtIC do not act on a 1D-only plan).
            let r = advance(
                self,
                CoupledStep {
                    main_step: None,
                    seconds: p.river_warmup_dt_s,
                    theta: p.theta,
                    boundary_hour: 0.0,
                },
            )?;
            let sa_in = self
                .pools
                .step(0.0, warmup_dt64, account_time_zero.then_some(0));
            if account_time_zero {
                out.sa_hydro_ft3 += warmup_dt64 * sa_in;
            }
            if !first_done {
                out.start_wse[1] = self.zold.clone();
                out.start_q[1] = self.qold.clone();
                first_done = true;
            }
            if warmup + 1 < p.warmup_steps {
                for (index, inline) in out.inline_output.iter_mut().enumerate() {
                    inline.advance_observed(self, index)?;
                }
            }
            row0 = Some(r);
            if account_time_zero {
                let step = (warmup_dt_h, p.river_warmup_dt_s);
                self.account_step(&mut out, step, 0.0, &inflow, &outflow);
            }
        }
        drop(warmup_guard);
        self.lateral_initial_ratio = 0.0;
        // Computation-block row 0: the last warm-up step (none: zero iterations, location -1).
        self.record_iter(&mut out, row0);
        self.record_output(&mut out, 0);
        for (index, ((weir, run), samples)) in m
            .lateral_weirs()
            .zip(&mut self.laterals)
            .zip(&mut out.lateral_weirs)
            .enumerate()
        {
            if p.warmup_steps == 0 {
                run.spill =
                    weir.initial_spill(m, &self.zold, &self.qold, &mut run.flow, &self.pools)?;
                if let Some(pool) = weir.pool_index() {
                    // A weir into a pool that starts above its crest books its submerged spill
                    // (Baxter p02, Southside: -81.51 cfs on the first native row). Otherwise the
                    // computed start works out the pool spill of the first weir only.
                    let spill = if weir.pool_starts_submerged(&self.pools) {
                        run.spill.total
                    } else if index == 0 {
                        m.initial_pool_spill
                    } else {
                        0.0
                    };
                    self.pools.add_lateral_flow(pool, weir.pool_slot, spill);
                }
            }
            let (report_z, report_q) = if p.warmup_steps == 0 {
                (&self.zold, &self.qold)
            } else {
                (&self.asm.z, &self.asm.q)
            };
            let levels = weir.levels(m, report_z, report_q);
            weir.record(
                samples, [true; 3], &levels, report_q, &run.flow, run.spill, 0.0,
            )?;
        }
        let mut env_init = false;
        // A loaded restart is the time-zero output. The first solve seeds its extrema.
        if m.restart.is_none() || m.steps == 0 {
            self.envelopes(&mut out, 0, &mut env_init);
        }
        // The flow distribution is evaluated at output time zero using the initial stage and flow.
        self.flow_distribution(&mut out, &mut fd_now, &mut fd_lo);
        let mut vol = vec![0.0f64; n];
        out.flow_volume.extend_from_slice(&vol);
        self.record_dss(&mut out, 0, &vol);
        self.record_pump(&mut out, [true; 3]);
        let mut carried_gate_total = (0.0, None);
        for (index, inline) in out.inline_output.iter_mut().enumerate() {
            inline.sample(self, index, 0, 0.0)?;
        }
        crate::structure_output::carry_gate_totals(&mut out.inline_output, &mut carried_gate_total);
        self.pools
            .reset_coupled_extrema(p.warmup_steps > 0 || m.steps == 0);
        self.pools
            .record(&mut out.pools, &mut out.storage_connections, [true; 3], 0.0);
        if !account_time_zero {
            out.sa_start = self.pools.starting_volume();
            out.volume_start = self.total_volume();
        }
        // Elapsed time is accumulated in double-precision hours (the step length in double
        // hours) and rounded to float32 for the boundary lookup.
        // Native: cumulative volume += Q_end * (3600.0 * dt_hours) in double.
        let mut t_h = 0.0f64;
        out.row_hours.push(0.0);
        out.base_rows.push(0);
        // Row 0 carries the step that ended there: a shorter warm-up step where one was run.
        out.row_step_s
            .push(if p.warmup_steps > 0 && p.river_warmup_dt_s < p.dt_s {
                p.river_warmup_dt_s
            } else {
                p.dt_whole_s as f32
            });
        let slicing = crate::time_slice::enabled(m);
        let restart = m.restart_write.as_ref().and_then(|w| w.active());
        let mut clock = restart.map_or(0.0, |(_, start)| start);
        let mut progress = fast_unsteady_results::bench_window::Progress::start(
            (m.steps as i64).saturating_mul(p.dt_whole_s),
        )
        .map_err(Refusal::invalid)?;
        for s in 1..=m.steps {
            let capture = restart.is_some_and(|(steps, _)| steps.binary_search(&s).is_ok());
            let before = capture.then(|| (self.zold.clone(), self.qold.clone()));
            // Native skips the slice request on the first call, which has no warm-up before it.
            let slices = if slicing && (s > 1 || p.warmup_steps > 0) {
                crate::time_slice::count(m, &self.qold, (t_h + dt_h) as f32).max(1)
            } else {
                1
            };
            let (step_h, step_s) = if slices > 1 {
                crate::time_slice::check_supported(m)?;
                out.restart_sliced.get_or_insert(s);
                let h = dt_h / f64::from(slices);
                (h, (h as f32) * 3600.0)
            } else {
                (dt_h, p.dt_s)
            };
            let step64 = 3600.0 * step_h;
            for slice in 1..=slices {
                t_h += step_h;
                if restart.is_some() {
                    clock = crate::restart_write::advance_clock(clock, step_h);
                }
                let t_bc = t_h as f32;
                let r = advance(
                    self,
                    CoupledStep {
                        main_step: Some(s),
                        seconds: step_s,
                        theta: p.theta,
                        boundary_hour: t_bc,
                    },
                )
                .map_err(|refusal| date_stop(refusal, s, m.steps, t_h))?;
                out.sa_hydro_ft3 += step64 * self.pools.step(t_bc, step64, Some(s));
                for (v, &q) in vol.iter_mut().zip(&self.qold) {
                    *v += f64::from(q) * step64;
                }
                self.account_step(&mut out, (step_h, step_s), t_bc, &inflow, &outflow);
                if !first_done {
                    out.start_wse[1] = self.zold.clone();
                    out.start_q[1] = self.qold.clone();
                    first_done = true;
                }
                self.record_iter(&mut out, Some(r));
                for sweep in self.discarded_sweeps.drain(..) {
                    match sweep.last_pool {
                        Some(i) => out.pool_last_iteration[i] += 1,
                        None => out.last_iteration[sweep.zerr_node] += 1,
                    }
                }
                let (last, maximum) = match r.last_pool {
                    Some(i) => (
                        &mut out.pool_last_iteration[i],
                        &mut out.pool_max_iteration[i],
                    ),
                    None => (
                        &mut out.last_iteration[r.zerr_node],
                        &mut out.max_iteration[r.zerr_node],
                    ),
                };
                *last += 1;
                if r.iterations >= p.max_iter && (r.last_pool.is_some() || !r.converged) {
                    *maximum += 1;
                }
                if !r.converged {
                    out.nonconverged_steps += 1;
                }
                out.row_hours.push(t_h);
                // The reported step is the double-precision step rounded once to float32.
                out.row_step_s.push(step64 as f32);
                let row = out.row_hours.len() - 1;
                if slice < slices {
                    self.envelopes(&mut out, row, &mut env_init);
                }
                progress.step(t_h, step64);
            }
            if let Some((previous_z, previous_q)) = before {
                let blocked = if out.restart_sliced.is_some() {
                    Some("restart.write_time_slicing")
                } else if out.restart_lateral_indeterminate {
                    Some("restart.write_lateral_volume")
                } else {
                    None
                };
                if let Some(key) = blocked {
                    out.restart_withheld.push((s, key));
                } else {
                    let checkpoint = crate::restart_write::Checkpoint {
                        step: s,
                        elapsed_hours: t_h,
                        following_hours: t_h + dt_h,
                        clock_hours: clock,
                        stage: self.zd.clone(),
                        flow: self.qold.clone(),
                        stage_aux: previous_z,
                        flow_aux: previous_q,
                        volumes: [
                            0.0,
                            out.bc_in_af,
                            out.restart_lateral_af,
                            0.0,
                            out.bc_out_af,
                        ],
                    };
                    out.restart_checkpoints.push(checkpoint);
                }
            }
            let t_bc = t_h as f32;
            let row = out.row_hours.len() - 1;
            out.base_rows.push(row);
            if s % m.out_stride == 0 {
                self.record_output(&mut out, s);
                out.flow_volume.extend_from_slice(&vol);
            }
            self.envelopes(&mut out, row, &mut env_init);
            // The flow-distribution envelopes are updated at output times only (their maximum
            // on JH p04 is the maximum over the hourly output states, not over all steps).
            if s % m.out_stride == 0 {
                self.flow_distribution(&mut out, &mut fd_now, &mut fd_lo);
            }
            self.record_dss(&mut out, s, &vol);
            self.record_pump(
                &mut out,
                [
                    s.is_multiple_of(m.out_stride),
                    s.is_multiple_of(os.hydro_stride),
                    s.is_multiple_of(os.profile_stride),
                ],
            );
            for (index, inline) in out.inline_output.iter_mut().enumerate() {
                inline.sample(self, index, s, t_bc)?;
            }
            crate::structure_output::carry_gate_totals(
                &mut out.inline_output,
                &mut carried_gate_total,
            );
            for ((weir, run), samples) in m
                .lateral_weirs()
                .zip(&self.laterals)
                .zip(&mut out.lateral_weirs)
            {
                let [stage, discharge] = [&self.lateral_state[0], &self.lateral_state[1]];
                let levels = weir.levels(m, stage, discharge);
                run.breach.weir(weir).record(
                    samples,
                    [
                        s % m.out_stride == 0,
                        s % os.hydro_stride == 0,
                        s % os.profile_stride == 0,
                    ],
                    &levels,
                    discharge,
                    &run.flow,
                    run.spill,
                    t_bc,
                )?;
            }
            self.pools.record(
                &mut out.pools,
                &mut out.storage_connections,
                [
                    s % m.out_stride == 0,
                    s % os.hydro_stride == 0,
                    s % os.profile_stride == 0,
                ],
                t_bc,
            );
        }
        progress.finish();
        for (index, inline) in out.inline_output.iter_mut().enumerate() {
            inline.breach_started_at = self.asm.inline[index].breach.started_at;
        }
        out.lateral_breach_starts = self
            .laterals
            .iter()
            .map(|run| run.breach.started_at())
            .collect();
        out.volume_end = self.total_volume();
        out.sa_end = self.pools.total_volume();
        out.sa_released_volume = self.pools.released_volume();
        // With the switch every model reports the step volumes (static-confirmed, ungraded).
        if m.storage.is_empty()
            || m.params.step_boundary_volumes
            || m.lateral_weir.is_some()
            || !m.bridges.is_empty()
            || !m.inline_overflows.is_empty()
        {
            out.flux_in = out.bc_in_af;
            out.flux_out = out.bc_out_af;
        }
        if m.storage.is_empty() {
            out.sa_start = 0.0;
            out.sa_end = 0.0;
        }
        self.pools.finalize(&mut out.pools);
        out.htab_extrapolations = self.htab_extrapolations();
        out.steps = m.steps;
        out.solves = self.solves;
        debug_assert_eq!(out.wse.len(), out.output_rows * n);
        Ok(out)
    }

    /// Also available on a stopped solve, when there is no completed output.
    pub fn htab_extrapolations(&self) -> Vec<RatingExtrapolation> {
        self.m
            .bridges
            .values()
            .filter_map(|bridge| {
                let counts = bridge.rating_counts(&self.asm);
                (counts.trials != 0 || counts.accepted != 0).then(|| RatingExtrapolation {
                    structure: bridge.label.clone(),
                    kind: bridge.kind,
                    counts,
                })
            })
            .collect()
    }

    fn account_step(
        &self,
        out: &mut Output,
        (dt_h, dt_s): (f64, f32),
        hour: f32,
        inflow: &[usize],
        outflow: &[usize],
    ) {
        out.lateral_report_ft3 += (3600.0 * dt_h) * self.asm.lateral_total;
        if self
            .m
            .restart_write
            .as_ref()
            .is_some_and(|w| w.active().is_some())
        {
            let flows = crate::lateral_inflow::flows(&self.m.lateral_inflow, hour);
            let (volume, determinate) = crate::restart_write::lateral_step_volume(
                &flows,
                self.asm.lateral_total,
                &self.asm.lateral,
                dt_s,
                dt_h,
            );
            out.restart_lateral_af += f64::from(volume);
            out.restart_lateral_indeterminate |= !determinate;
        }
        for (weir, run) in self.m.lateral_weirs().zip(&self.laterals) {
            if weir.is_outlet() {
                out.diversion_af += f64::from((run.spill.total * dt_s) / 43560.0);
            }
        }
        for &i in inflow {
            out.flux_in += ((3600.0 * f64::from(self.qold[i])) * dt_h) / 43560.0;
            out.bc_in_af += f64::from(self.bc_step_volume(i, dt_s));
        }
        for &i in outflow {
            out.flux_out += ((3600.0 * f64::from(self.qold[i])) * dt_h) / 43560.0;
            out.bc_out_af += f64::from(self.bc_step_volume(i, dt_s));
        }
    }

    fn record_iter(&self, out: &mut Output, r: Option<StepReport>) {
        match r {
            Some(r) => {
                out.iterations
                    .push([r.iterations as i32, r.zerr_node as i32]);
                out.iteration_error.push([r.zerr, r.qerr]);
                // The Summary maximum starts at time zero, including the final warm-up solve.
                out.max_zerr = out.max_zerr.max(r.zerr);
            }
            None => {
                out.iterations.push([0, -1]);
                out.iteration_error.push([0.0, 0.0]);
            }
        }
    }

    fn record_output(&self, out: &mut Output, _step: usize) {
        let lateral_start = out.flow_lateral.len();
        out.wse.extend_from_slice(&self.zold);
        out.flow.extend_from_slice(&self.qold);
        if let Some((first, rest)) = self.laterals.split_first() {
            for (node, &flow) in first.flow.iter().enumerate() {
                let mut spill = rest.iter().fold(flow, |total, run| total + run.flow[node]);
                // Lateral weirs into 2D areas beside the pools (BaldEagle p13): HEC-RAS 7.0.2
                // books their flow at the same sections.
                if let Some(&mesh) = self.mesh_lateral.get(node) {
                    spill += mesh;
                }
                out.flow_lateral.push(if self.m.lateral_inflow.is_empty() {
                    spill
                } else {
                    self.asm.lateral_row[node] + spill
                });
            }
        } else if !self.mesh_lateral.is_empty() {
            if self.m.lateral_inflow.is_empty() {
                out.flow_lateral.extend_from_slice(&self.mesh_lateral);
            } else {
                out.flow_lateral.extend(
                    self.asm
                        .lateral_row
                        .iter()
                        .zip(&self.mesh_lateral)
                        .map(|(inflow, spill)| inflow + spill),
                );
            }
        } else if !self.m.lateral_inflow.is_empty() {
            out.flow_lateral.extend_from_slice(&self.asm.lateral_row);
        }
        if self.m.lateral_rules.is_some() {
            out.lateral_rule_samples
                .extend(self.asm.lateral_rule_state.trace.iter().flatten().copied());
        }
        if let Some(pump) = &self.m.pump {
            if let Source::Section(inlet) = pump.source {
                // The pump may be the plan's only lateral exchange.
                if out.flow_lateral.len() == lateral_start {
                    out.flow_lateral
                        .resize(lateral_start + self.m.net.nodes, 0.0);
                }
                if let Some(flow) = self.pump_flow {
                    out.flow_lateral[lateral_start + inlet] -= flow.discharge;
                }
            }
            if let Some(flow) = self.pump_flow {
                out.flow_lateral[lateral_start + pump.station.outlet_connection] += flow.discharge;
            }
        }
        if self.m.pump_rules.is_some() {
            out.pump_rule_samples
                .extend(self.pump_rule_state.trace.iter().flatten().copied());
        }
        out.vch.extend_from_slice(&self.out_vch);
        out.vtot.extend_from_slice(&self.out_vtot);
        self.record_crossings(out, 0);
        out.output_rows += 1;
    }

    fn record_pump(&self, out: &mut Output, cadences: [bool; 3]) {
        let Some(pump) = &self.m.pump else {
            return;
        };
        let variables = self.pump_flow.map_or_else(
            || {
                let headwater = match pump.source {
                    Source::Pool { pool, .. } => self.m.storage[pool].initial,
                    Source::Section(s) => self.zold[s],
                };
                [
                    0.0,
                    headwater,
                    self.zold[pump.station.outlet_connection],
                    0.0,
                    0.0,
                ]
            },
            crate::structure_pump::Flow::variables,
        );
        for (write, samples) in cadences.into_iter().zip(&mut out.pump) {
            if write {
                samples.push(variables);
            }
        }
    }

    /// DSS hydrograph rows (selected nodes) and DSS profile rows (all nodes) at their strides.
    fn record_dss(&self, out: &mut Output, step: usize, vol: &[f64]) {
        let os = &self.m.outputs;
        if step.is_multiple_of(os.hydro_stride) {
            for &i in &os.hydro_nodes {
                out.hydro_wse.push(self.zold[i]);
                out.hydro_flow.push(self.qold[i]);
            }
            // Native writes the cumulative volume of the first `k` nodes in geometry order here,
            // not of the hydrograph nodes (observed on JH p04: pointers 1,4,5,8,9,12 carry the
            // volumes of nodes 1-6). Reproduced as observed.
            self.record_crossings(out, 1);
            out.hydro_volume
                .extend_from_slice(&vol[..os.hydro_nodes.len().min(vol.len())]);
        }
        if step.is_multiple_of(os.profile_stride) {
            out.profile_wse.extend_from_slice(&self.zold);
            out.profile_flow.extend_from_slice(&self.qold);
            self.record_crossings(out, 2);
        }
    }

    fn record_crossings(&self, out: &mut Output, block: usize) {
        for ((bridge, &[hw, tw]), series) in self
            .m
            .bridges
            .values()
            .zip(&self.crossing_stages)
            .zip(&mut out.crossings)
        {
            let q = self.qold[bridge.upstream];
            series[block].extend([q, hw, tw]);
        }
        // Every block reports the minimum-error iteration of the last step, as native does. Time zero keeps the initial pair.
        if !self.crossing_best.is_empty() {
            for (best, series) in self.crossing_best.iter().zip(&mut out.crossings) {
                let len = series[block].len();
                series[block][len - 3..].copy_from_slice(best);
            }
        }
    }

    /// Velocity flow-distribution envelopes at the step-end state.
    fn flow_distribution(&self, out: &mut Output, now: &mut [f32], lo: &mut [f32]) {
        let os = &self.m.outputs;
        let ns = os.slices;
        for (i, fd) in os.fdist.iter().enumerate() {
            fd.velocities(self.zold[i], self.qold[i], now, lo);
            let k = fd.slices.min(ns);
            let mx = &mut out.fd_max[i * ns..(i + 1) * ns];
            for j in 0..k {
                if mx[j] <= now[j] {
                    mx[j] = now[j];
                }
            }
            let mn = &mut out.fd_min[i * ns..(i + 1) * ns];
            for j in 0..k {
                if now[j] <= mn[j] {
                    mn[j] = now[j];
                }
            }
        }
    }

    /// Boundary-volume term of one boundary node for the step just taken,
    /// float32 acre-ft: `(Q dt) / 43560` (the general form's change term is zero here; see
    /// [`Output::bc_in_af`]).
    fn bc_step_volume(&self, i: usize, dt: f32) -> f32 {
        (self.qold[i] * dt) / 43560.0
    }

    /// Total reach volume (acre-ft): float per reach, summed in double.
    fn total_volume(&self) -> f64 {
        let m = self.m;
        m.net
            .reaches
            .iter()
            .map(|r| {
                f64::from(crate::outputs::reach_volume_crossings(
                    &m.tables,
                    &m.len_ch,
                    &m.len_ob,
                    r.first,
                    r.last,
                    &self.zold,
                    |i| {
                        m.bridges.contains_key(&i)
                            || m.inline_overflows.iter().any(|s| s.upstream == i)
                    },
                ))
            })
            .fold(0.0, |a, v| v + a)
    }

    fn envelopes(&self, out: &mut Output, step: usize, init: &mut bool) {
        let n = self.m.net.nodes;
        if !*init {
            for i in 0..n {
                let (z, q) = (self.zold[i], self.qold[i]);
                out.max_ws.push((z, q, step));
                out.min_ws.push((z, q, step));
                out.max_q.push((q, z, step));
                out.min_q.push((q, z, step));
                // A restart start seeds them at the first solve, from its last assembly.
                let velocity = if self.m.params.warmup_steps > 0 || self.m.restart.is_some() {
                    Some(self.asm.vch[i])
                } else {
                    // The initial conditions seed both envelopes with Q divided by the
                    // channel area. The time-series velocity still starts at zero.
                    self.m.tables[i]
                        .eval(z)
                        .filter(|p| p.a1 > 0.0)
                        .map(|p| q / p.a1)
                };
                if let Some(v) = velocity {
                    out.max_vel.push((v, z, q, step));
                    out.min_vel.push((v, z, q, step));
                } else if self.m.lateral_weir.is_some() {
                    let v = self.m.tables[i]
                        .eval(z)
                        .map_or(0.0, |p| (q * (p.k1 / (p.k1 + p.k2))) / p.a1);
                    out.max_vel.push((v, z, q, step));
                    out.min_vel.push((v, z, q, step));
                } else {
                    out.max_vel.push((f32::MIN, z, q, step));
                    out.min_vel.push((f32::MAX, z, q, step));
                }
            }
            *init = true;
            return;
        }
        for i in 0..n {
            let (z, q) = (self.zold[i], self.qold[i]);
            // Channel velocity: strict comparisons, below 1e30 and not NaN (native).
            let v = self.asm.vch[i];
            if out.max_vel[i].0 < v && v < 1e30 {
                out.max_vel[i] = (v, z, q, step);
            }
            if v < out.min_vel[i].0 && v < 1e30 {
                out.min_vel[i] = (v, z, q, step);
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
        }
    }
}

#[cfg(test)]
mod stall_tests {
    use super::stalled_out;

    /// The iteration the loop ends on for a sequence of error measures.
    fn last_iteration(errors: &[f32], limit: u32) -> usize {
        let (mut stalled, mut best) = (0, f32::INFINITY);
        for (k, &e) in errors.iter().enumerate() {
            let stop = stalled_out(&mut stalled, k == 0 || e < best, limit);
            best = best.min(e);
            if stop {
                return k;
            }
        }
        errors.len() - 1
    }

    #[test]
    fn the_loop_ends_after_the_limit_of_iterations_without_a_new_best() {
        // Best at iteration 2, then five that do not improve on it: the native count is 7.
        let errors = [9.0, 5.0, 2.0, 3.0, 2.5, 4.0, 2.1, 2.2, 1.0, 1.0];
        assert_eq!(last_iteration(&errors, 5), 7);
        // Falling from one iteration to the next (3.0 to 2.5) is not an improvement on the best.
        assert_eq!(last_iteration(&errors, 2), 4);
        // A new best starts the count again.
        assert_eq!(last_iteration(&errors, 6), 9);
        assert_eq!(last_iteration(&errors, 0), 9);
    }
}

#[cfg(test)]
mod nonfinite_tests {
    use super::*;
    use crate::boundary::{Boundaries, FlowHydrograph};
    use crate::htab::{BIG, XsScalars, XsTable, col};
    use crate::initial::{IcSource, InitialState};
    use crate::model::ExternalBc;
    use crate::network::Network;
    use crate::params::{FrictionMethod, Params};
    use crate::storage::Pool;
    use fast_unsteady_linalg::hec_skyline::SkylineProfile;

    const NODES: usize = 4;
    const ROWS: usize = 2 * NODES + 1;
    const FLOW: f32 = 500.0;
    const STAGE: f32 = 105.0;

    /// A 100 ft wide channel with its bed at `bed`.
    fn section(bed: f32) -> XsTable {
        let row = |depth: f32| {
            let mut row = [0.0; col::N];
            row[col::ELEV] = bed + depth;
            row[col::AREA_CH] = 100.0 * depth;
            row[col::CONV_CH] = 4000.0 * depth.powf(5.0 / 3.0);
            row
        };
        let rows: Vec<_> = (0..=20).map(|k| row(k as f32)).collect();
        let scalars = XsScalars {
            zstrt: bed + 1.0,
            zinc: 1.0,
            zmn: bed + 0.01,
            elv: bed + 20.0,
            z_ob_store: bed + 20.0,
            pilot_top: BIG,
            slot_elev: BIG,
        };
        XsTable::new(&rows, scalars, 0).unwrap()
    }

    /// One reach of four sections from an inflow that doubles into a storage area. Rows 1 to 8 are
    /// the discharge and the stage of each section in turn, row 9 the stage of the storage area.
    fn model(sparse: bool, hecras66: bool) -> Model {
        let nodes = NODES as i32;
        let net = Network::new_with_storage(
            NODES,
            ROWS,
            &[2, 4, 6, 8],
            &[1],
            &[nodes],
            &[0],
            &[7],
            &[0],
            &[1],
            &[0],
            &[1],
            &[0.0],
            &[0.0],
            1,
            &[ROWS as i32],
            &[1],
            &[nodes],
        )
        .unwrap();
        // The whole matrix is stored.
        let n = ROWS as i32;
        let before: Vec<i32> = (0..n).collect();
        let diagonal: Vec<i32> = (0..n).map(|i| i * i + i + 1).collect();
        let after: Vec<i32> = (0..n).rev().collect();
        let ones = vec![1; ROWS];
        let profile = SkylineProfile::from_preprocessor(
            ROWS,
            &diagonal,
            &before,
            &before,
            &after,
            &ones,
            &[1, 1],
            &[],
        )
        .unwrap();
        let mut pool = Pool::level(50.0, 95.0);
        pool.row = Some(ROWS);
        pool.start_at(STAGE);
        let start = fast_unsteady_results::time::parse_datetime("01Jan2020 00:00:00").unwrap();
        Model {
            params: Params {
                theta: 1.0,
                theta_warmup: 1.0,
                max_iter: 20,
                max_iter_without_improvement: 0,
                ztol: 1e-4,
                qtol: 3.0e38,
                zsatol: 1e-4,
                dz_abort: 100.0,
                warmup_steps: 0,
                warmup_dt_s: 60.0,
                river_warmup_dt_s: 60.0,
                overflow_steps_back: hecras66,
                dt_s: 60.0,
                dt_whole_s: 60,
                output_whole_s: 60,
                gravity: 32.174,
                friction: FrictionMethod::AverageConveyance,
                energy_junction_theta: false,
                step_boundary_volumes: false,
                write_warmup: false,
                pardiso: sparse,
                cores: 1,
            },
            lpi: None,
            net,
            tables: (0..NODES).map(|i| section(100.0 - i as f32)).collect(),
            inline_overflows: Vec::new(),
            bridges: Default::default(),
            routing: None,
            bridge_curve_memory: false,
            len_ch: vec![500.0; NODES],
            len_ob: vec![500.0; NODES],
            unsteady_losses: None,
            minor_losses: None,
            bc: Boundaries {
                flow: vec![FlowHydrograph {
                    name: "in".into(),
                    node: 0,
                    t_days: vec![0.0, 1.0 / 24.0],
                    q: vec![FLOW, 2.0 * FLOW],
                    interval_s: 60.0,
                    critical: None,
                }],
                ..Boundaries::default()
            },
            lateral_inflow: Vec::new(),
            storage: vec![pool],
            storage_weirs: Vec::new(),
            pump: None,
            pump_rules: None,
            pump_switch_once: false,
            lateral_weir: None,
            additional_lateral_weirs: Vec::new(),
            lateral_rules: None,
            initial_pool_spill: 0.0,
            inline_starts: Vec::new(),
            mesh_laterals: Vec::new(),
            mesh_lateral_stability: 0.0,
            bc_up: vec![Some(ExternalBc::Flow(0))],
            bc_down: vec![None],
            system: SkylineSystem::new(profile.clone()),
            profile,
            ic: InitialState {
                z: vec![STAGE; NODES],
                q: vec![FLOW; NODES],
                source: IcSource::Computed,
                flows_match_oracle: None,
            },
            restart: None,
            restart_write: None,
            steady: None,
            steady_state: Default::default(),
            xs: vec![Default::default(); NODES],
            sim_start: start,
            sim_end: start,
            steps: 1,
            out_stride: 1,
            outputs: Default::default(),
        }
    }

    /// The accepted state: stages, stages in binary64, discharges and the pool's stage.
    type State = (Vec<u32>, Vec<u64>, Vec<u32>, u32);

    fn state(engine: &Engine<'_>) -> State {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect();
        (
            bits(&engine.zold),
            engine.zd.iter().map(|z| z.to_bits()).collect(),
            bits(&engine.qold),
            engine.pools.accepted_stage(0).to_bits(),
        )
    }

    fn step(engine: &mut Engine<'_>) -> Result<StepReport, Refusal> {
        engine.step(60.0, 1.0, 1.0 / 60.0)
    }

    /// The solvers this build has: the skyline elimination and, when one is linked, the sparse one.
    fn solvers() -> Vec<bool> {
        let sparse = crate::sparse::sparse_backend().is_some();
        if sparse {
            vec![false, true]
        } else {
            vec![false]
        }
    }

    #[test]
    fn the_step_without_an_injection_converges_after_several_iterations() {
        for sparse in solvers() {
            for hecras66 in [false, true] {
                let model = model(sparse, hecras66);
                let mut engine = Engine::new(&model);
                let start = state(&engine);
                let report = step(&mut engine).unwrap();
                assert!(report.converged && report.iterations >= 3, "{report:?}");
                assert_ne!(state(&engine), start);
                assert_eq!(engine.qold[0], 2.0 * FLOW);
            }
        }
    }

    /// NaN and both infinities, in a discharge, a stage and the pool's stage, at the first and at a
    /// later iteration. NaN fails every comparison, so without the check it passed for convergence.
    #[test]
    fn a_solution_that_is_not_finite_never_reaches_the_state() {
        for sparse in solvers() {
            for hecras66 in [false, true] {
                let model = model(sparse, hecras66);
                for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    for row in [3, 4, ROWS] {
                        for iteration in [0, 1, 2] {
                            let case = format!(
                                "sparse {sparse}, 6.6 {hecras66}, {value} in row {row}, \
                                 iteration {iteration}"
                            );
                            let mut engine = Engine::new(&model);
                            engine.inject = Some((iteration, row, value));
                            let start = state(&engine);
                            let ended = step(&mut engine);
                            if hecras66 && iteration > 0 {
                                let report = ended.unwrap();
                                assert!(engine.solves > iteration + 1, "{case}");
                                assert!(report.converged, "{case}: {report:?}");
                                // The prescribed inflow initially doubles. The failed
                                // solve halves that change, then each later iteration
                                // applies the usual relaxation to the remaining gap.
                                let mut change = FLOW / 2.0;
                                for _ in iteration + 1..engine.solves {
                                    change += RELAX * (2.0 * FLOW - (FLOW + change));
                                }
                                assert_eq!(engine.qold[0], FLOW + change, "{case}");
                                assert!(
                                    engine
                                        .zold
                                        .iter()
                                        .chain(&engine.qold)
                                        .all(|v| v.is_finite())
                                );
                                assert!(engine.pools.accepted_stage(0).is_finite());
                                kept_the_best(&model, iteration, row, value, &case);
                                continue;
                            }
                            assert_eq!(engine.solves, iteration + 1, "{case}");
                            let refusal = ended.unwrap_err();
                            assert_eq!(refusal.feature, "engine.nonfinite_solution", "{case}");
                            assert_eq!(state(&engine), start, "{case}: a stopped step left a mark");
                        }
                    }
                }
            }
        }
    }

    /// A failed last iteration leaves no room to step back. The accepted state must
    /// match a run that stops just before the failed iteration.
    fn kept_the_best(model: &Model, iteration: usize, row: usize, value: f32, case: &str) {
        let mut capped = self::model(model.params.pardiso, true);
        capped.params.max_iter = iteration as u32;
        let mut engine = Engine::new(&capped);
        engine.inject = Some((iteration, row, value));
        let report = step(&mut engine).unwrap();
        assert_eq!(engine.solves, iteration + 1, "{case}");
        let mut fewer = self::model(model.params.pardiso, true);
        fewer.params.max_iter = iteration as u32 - 1;
        let mut limited = Engine::new(&fewer);
        let expected = step(&mut limited).unwrap();
        assert!(!report.converged && !expected.converged, "{case}");
        assert_eq!(report.iterations, capped.params.max_iter, "{case}");
        assert_eq!(report.zerr.to_bits(), expected.zerr.to_bits(), "{case}");
        assert_eq!(report.qerr.to_bits(), expected.qerr.to_bits(), "{case}");
        assert_eq!(report.zerr_node, expected.zerr_node, "{case}");
        assert_eq!(state(&engine), state(&limited), "{case}");
        assert!(
            engine
                .zold
                .iter()
                .chain(&engine.qold)
                .all(|v| v.is_finite())
        );
        assert!(engine.pools.accepted_stage(0).is_finite(), "{case}");
    }

    /// Two finite numbers can add up to an infinite discharge.
    #[test]
    fn a_finite_increment_that_overflows_the_state_is_stopped_too() {
        let model = model(false, false);
        let mut engine = Engine::new(&model);
        engine.qold[1] = f32::MAX;
        engine.dqc.fill(0.0);
        engine.x.fill(0.0);
        assert!(engine.update_is_finite(true));
        engine.x[2] = f32::MAX;
        assert!(!engine.update_is_finite(true));
        engine.dqc[1] = f32::MAX;
        assert!(!engine.changes_are_finite());
        engine.dqc[1] = 0.0;
        assert!(engine.changes_are_finite());
    }

    #[test]
    fn a_run_names_the_step_that_has_no_finite_solution() {
        let model = model(false, false);
        let mut engine = Engine::new(&model);
        engine.inject = Some((1, 4, f32::NAN));
        let refusal = engine.run().unwrap_err();
        assert_eq!(refusal.feature, "engine.nonfinite_solution");
        assert!(refusal.detail.contains("iteration 2"), "{}", refusal.detail);
    }

    #[test]
    fn run_records_loop_phases_and_honors_capped_step_count() {
        let mut full = model(false, false);
        full.steps = 6;
        full.outputs.hydro_stride = 1;
        full.outputs.profile_stride = 1;
        let _ = fast_unsteady_results::phases::take();
        let session =
            fast_unsteady_results::phases::enter(fast_unsteady_results::phases::Phase::Session);
        let full_out = Engine::new(&full).run().unwrap();
        drop(session);
        let full_phases = fast_unsteady_results::phases::take();
        assert!(full_phases.loop_timed, "{full_phases:?}");
        assert_eq!(full_phases.steps, 6);
        assert_eq!(full_out.wse.len(), 7 * NODES);

        let mut capped = full;
        capped.steps = 2;
        let session =
            fast_unsteady_results::phases::enter(fast_unsteady_results::phases::Phase::Session);
        let capped_out = Engine::new(&capped).run().unwrap();
        drop(session);
        let capped_phases = fast_unsteady_results::phases::take();
        assert!(capped_phases.loop_timed, "{capped_phases:?}");
        assert_eq!(capped_phases.steps, 2);
        assert_eq!(capped_out.wse.len(), 3 * NODES);
        assert!(capped_out.wse.len() < full_out.wse.len());
    }
}

#[cfg(test)]
mod retry_tests {
    use super::*;

    #[test]
    #[ignore = "requires the retained Diamond p01 bundle (FAST_UNSTEADY_DIAMOND_BUNDLE)"]
    fn retry_restores_river_and_pool_output_with_active_storage() {
        let path = std::path::PathBuf::from(
            std::env::var_os("FAST_UNSTEADY_DIAMOND_BUNDLE").expect("Diamond p01 bundle path"),
        );
        let bundle = fast_unsteady_bundle::Bundle::open(&path, None).unwrap();
        let model = Model::from_bundle(&bundle, None).unwrap();
        assert!(!model.bridges.is_empty());
        assert!(model.lateral_weirs().count() > 1);
        assert!(
            model
                .storage
                .iter()
                .filter(|pool| pool.row.is_some())
                .count()
                > 1
        );

        let baseline = Engine::new(&model).run().unwrap();
        let mut trials = 0;
        let mut saw_storage_change = false;
        let repeated = Engine::new(&model)
            .run_using(|river, clock| {
                let advance = |river: &mut Engine<'_>| {
                    river.step(clock.seconds, clock.theta, clock.boundary_hour)
                };
                if clock.main_step.is_none() || saw_storage_change {
                    return advance(river);
                }
                let checkpoint = river.checkpoint_coupled_step()?;
                let trial = advance(river)?;
                saw_storage_change = river.pools.total_volume().to_bits()
                    != checkpoint.pools.total_volume().to_bits();
                river.retry_coupled_step(&checkpoint, trial)?;
                trials += 1;
                advance(river)
            })
            .unwrap();
        assert!(
            saw_storage_change,
            "the discarded trial must change storage"
        );
        assert!(trials > 0);
        assert_eq!(baseline.wse, repeated.wse);
        assert_eq!(baseline.flow, repeated.flow);
        assert_eq!(baseline.vch, repeated.vch);
        assert_eq!(baseline.vtot, repeated.vtot);
        for (base, replay) in baseline.pools.iter().zip(&repeated.pools) {
            assert_eq!(base.end_stage, replay.end_stage);
            assert_eq!(base.lateral_flows, replay.lateral_flows);
        }
        assert_eq!(
            repeated.last_iteration.iter().sum::<i32>()
                + repeated.pool_last_iteration.iter().sum::<i32>(),
            baseline.last_iteration.iter().sum::<i32>()
                + baseline.pool_last_iteration.iter().sum::<i32>()
                + trials,
        );
    }
}
