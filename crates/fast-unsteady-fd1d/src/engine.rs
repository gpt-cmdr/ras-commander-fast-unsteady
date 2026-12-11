//! Time loop, Newton iteration, relaxation and convergence.
//!
//! Per step: for `k = 0..=MxIter`: zero and assemble, solve, update, measure,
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
//! reference linear systems recorded while HEC-RAS was running: the 0.7 relaxation, the replace-then-accumulate update, and the
//! warm-up holding the t = 0 inflow.

use crate::Refusal;
use crate::assemble::{Assembler, Iterate};
use crate::model::Model;
use crate::network::EndKind;
use fast_unsteady_linalg::hec_skyline::SkylineSystem;
use serde::Serialize;

/// Relaxation factor for iterations >= 1.
pub const RELAX: f32 = 0.7;

/// Everything the results writer needs.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Output {
    #[serde(skip)]
    pub(crate) lateral_weirs: Vec<[fast_unsteady_results::LateralWeirSeries; 3]>,
    pub(crate) lateral_rule_samples: Vec<f32>,
    #[serde(skip)]
    pub(crate) pump: [Vec<[f32; 5]>; 3],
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
    /// The boundary-volume accumulators the volume error is built from (native
    /// and the native routine, acre-ft): per main step and external boundary node the float32 volume
    /// `((dQ theta + (Q - dQ)) dt) / 43560`, added in double. At the call (the native routine,
    /// after the step-end update) the change array `dQ` is zero, so the term is exactly
    /// `(Q dt) / 43560` of the step-end flow. A single time-zero solve is counted.
    pub bc_in_af: f64,
    pub bc_out_af: f64,
    /// Totals for reports.
    pub steps: usize,
    pub warmup_steps: usize,
    pub solves: usize,
    pub nonconverged_steps: usize,
    pub max_zerr: f32,
    /// Observer-only counters; none of them feeds back into the solution.
    pub telemetry: EngineTelemetry,
}

/// Observer-only record of events the engine accepts without a trace in the results.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct EngineTelemetry {
    /// Assemblies (one per iteration) in which at least one stage was above its cross-section
    /// table, so the table was extended linearly. Native behaviour there is undecided, and the
    /// convergence veto stays unwired (see [`crate::assemble::AssemblyFlags::extension`]).
    pub above_table_assemblies: u64,
    /// Node evaluations above the table, summed over those assemblies.
    pub above_table_nodes: u64,
    /// Unconverged steps whose saved best iterate replaced the last one (the native behaviour).
    pub best_iterate_restores: u64,
    /// Skyline rows whose back substitution met a zero diagonal against a nonzero numerator
    /// (the specified arithmetic writes zero there). Not counted on the sparse solver path.
    pub zero_pivot_rows: u64,
}

/// An accepted step must not carry a non-finite value. The convergence measures are maxima built
/// with `>`, which a `NaN` never wins, so an all-`NaN` solve reads as zero change and converges;
/// and a non-finite stage or flow change would be added to the stored state. `what` names the
/// array, `iteration` is the last iteration of the step.
fn nonfinite_values(
    what: &str,
    values: &[f32],
    iteration: u32,
    zero_pivot_rows: u64,
) -> Option<Refusal> {
    let row = fast_unsteady_linalg::hec_skyline::first_nonfinite(values)?;
    Some(Refusal::unsupported(
        "engine.nonfinite_solution",
        format!(
            "the accepted {what} is non-finite at row {row} of {} after iteration {iteration} \
             ({zero_pivot_rows} zero-pivot row(s) so far); the step is refused instead of being \
             accepted",
            values.len()
        ),
        "P1",
    ))
}

/// Where a structure left the implemented regime: nodes, time, iteration, and the flows and
/// stages at both ends (a flow sign that differs across a bridge is the usual cause).
fn structure_flow_detail(
    asm: &Assembler,
    node: Option<usize>,
    t_bc: f32,
    iteration: u32,
) -> String {
    let base = "structure flow is outside the implemented hydraulic regime";
    let Some(i) = node.filter(|&i| i + 1 < asm.q.len()) else {
        return base.to_owned();
    };
    format!(
        "{base}: between nodes {} and {} at t = {t_bc} h, iteration {iteration} (flow {} / {} cfs, \
         stage {} / {} ft)",
        i + 1,
        i + 2,
        asm.q[i],
        asm.q[i + 1],
        asm.z[i],
        asm.z[i + 1]
    )
}

/// The restore after an unconverged step's last iteration: the saved iteration is strictly better
/// than the last one, or an error is `NaN`.
fn restores_best_iterate(last: &StepReport, best: f32, last_error: f32) -> bool {
    !last.converged
        && last.iterations > 0
        && (best < last_error || last.zerr.is_nan() || last.qerr.is_nan())
}

/// Mutable state of a run; allocated once.
pub struct Engine<'m> {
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
    crossing_stages: Vec<[f32; 2]>,
    /// Bridge flow and stage pair of the step's minimum-error iteration, which native's best
    /// buffer holds when the outputs are written. It differs from the step-end
    /// state when a converged step's earlier iteration had the smaller stage error.
    crossing_best: Vec<[f32; 3]>,
    pub(crate) inline_stages: Vec<[f32; 2]>,
    pub x: Vec<f32>,
    pub sys: SkylineSystem,
    sparse: Option<crate::sparse::SparseSolver>,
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
    laterals: Vec<LateralRun>,
    lateral_initial_ratio: f32,
    rule_flow_history: Vec<Vec<(f64, f32)>>,
    /// Accepted finite-difference-to-mesh lateral transfers per node (cfs, negative leaves the
    /// reach), reported with the lateral flow output.
    mesh_lateral: Vec<f32>,
    /// Solves of the current main step that a 1D-2D coupling retry discarded. Native counts
    /// every sweep in the `Last Iteration` summary.
    discarded_sweeps: Vec<StepReport>,
    telemetry: EngineTelemetry,
    /// Test hook: `(iteration, value)` overwrites the whole solution of that iteration.
    #[cfg(test)]
    fault: Option<(u32, f32)>,
}

struct LateralRun {
    flow: Vec<f32>,
    spill: crate::lateral_weir::Spill,
    gate_work: Option<crate::lateral_weir::GateWork>,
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

struct MeshExchange<'a> {
    tailwater: &'a [Vec<Option<f32>>],
    transfers: &'a mut [Vec<f32>],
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
            asm: Assembler::new(n),
            solves: 0,
            trace: Trace::open(m),
            steady: m.steady_state,
            pools: crate::storage::PoolRun::new_with_network(&m.storage, &m.storage_weirs, &m.net),
            pump_state: m.pump.as_ref().map(|pump| pump.station.state()),
            pump_flow: None,
            laterals: m
                .lateral_weirs()
                .map(|weir| LateralRun {
                    flow: vec![0.0; n],
                    spill: Default::default(),
                    gate_work: weir.gate_work(),
                })
                .collect(),
            lateral_initial_ratio: 0.0,
            rule_flow_history: vec![Vec::new(); m.inline_overflows.len()],
            discarded_sweeps: Vec::new(),
            telemetry: EngineTelemetry::default(),
            #[cfg(test)]
            fault: None,
            mesh_lateral: if m.mesh_laterals.is_empty() {
                Vec::new()
            } else {
                vec![0.0; n]
            },
        }
    }

    /// Energy-option junction offsets for the coming assembly (one standard step per junction and
    /// solve).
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
        if !self.m.mesh_laterals.is_empty() {
            return Err(Refusal::invalid("coupled mesh tailwaters are required"));
        }
        self.step_inner(dt, theta, t_bc, None)
    }

    /// Advance with one held receiving-cell stage per lateral crest piece. Dry cells use `None`.
    /// Transfers are in cfs, positive from the finite-difference reach into the mesh.
    pub fn step_with_mesh_tailwater(
        &mut self,
        clock: CoupledStep,
        tailwater: &[Vec<Option<f32>>],
        transfers: &mut [Vec<f32>],
    ) -> Result<StepReport, Refusal> {
        let weirs = &self.m.mesh_laterals;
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
            }),
        )
    }

    fn step_inner(
        &mut self,
        dt: f32,
        theta: f32,
        t_bc: f32,
        mut mesh: Option<MeshExchange<'_>>,
    ) -> Result<StepReport, Refusal> {
        let m = self.m;
        let p = &m.params;
        let n = m.net.nodes;
        self.dzc.iter_mut().for_each(|v| *v = 0.0);
        self.dqc.iter_mut().for_each(|v| *v = 0.0);
        if self.asm.inline.len() != m.inline_overflows.len() {
            self.asm.prepare(m, &self.sys);
        }
        for (index, inline) in m.inline_overflows.iter().enumerate() {
            let Some(rules) = &inline.rules else {
                continue;
            };
            let start_hour =
                ((f64::from(t_bc) * 3600.0).round() as i64 - p.dt_whole_s).max(0) as f32 / 3600.0;
            let connection_sample = |node: usize, source| {
                use crate::structure_rules::ConnectionSource::{GateOpening, PoolInflow};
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
        // Minimum-error bookkeeping: e = ZErr / ZTol (no storage areas; QErr
        // is not part of the measure); saved when k == 0 or best >= e (a tie takes the later
        // iteration); restored after the loop when best < e_last.
        let mut best = f32::INFINITY;
        let mut best_rep = last;
        let mut last_error = f32::INFINITY;
        let mut best_transfer = mesh.as_ref().map(|exchange| exchange.transfers.to_vec());
        for k in 0..=p.max_iter {
            self.energy_offsets(theta)?;
            let flags = self.asm.assemble(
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
            );
            if flags.above_table_nodes > 0 {
                self.telemetry.above_table_assemblies += 1;
                self.telemetry.above_table_nodes += u64::from(flags.above_table_nodes);
            }
            if flags.unsupported_structure_flow {
                return Err(Refusal::unsupported(
                    "engine.structure_flow",
                    structure_flow_detail(&self.asm, flags.structure_flow_node, t_bc, k),
                    "P2",
                ));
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
                if let EndKind::StorageStage {
                    pool,
                    row: pool_row,
                } = reach.downstream
                {
                    let row = m.net.col_z(reach.last);
                    let slot = m.profile.index(row, pool_row).ok_or_else(|| {
                        Refusal::invalid(format!(
                            "missing reach storage skyline entry ({row}, {pool_row})"
                        ))
                    })?;
                    self.sys.a[slot] = -theta;
                    self.sys.set(row, row, theta);
                    self.sys.rhs[row - 1] =
                        self.pools.assembly_stage(pool) - self.asm.z[reach.last];
                }
            }
            self.pools
                .assemble_reach_attachments(&m.net, &self.asm.q, &mut self.sys, theta)?;
            if let Some(pump) = &m.pump {
                let outlet = pump.station.outlet_connection;
                let headwater = self.pools.assembly_stage(pump.pool);
                let state = self.pump_state.as_mut().expect("initialized pump state");
                let flow = pump.station.evaluate(state, headwater, self.asm.z[outlet]);
                self.sys.rhs[pump.pool_row - 1] -= flow.discharge;
                let dx = self.asm.segment_length(m, outlet);
                self.sys.rhs[m.net.col_z(outlet) - 1] += flow.discharge / dx;
                self.pools.add_pump_outflow(pump.pool, flow.discharge);
                self.pump_flow = Some(flow);
            }
            for (weir, run) in m.lateral_weirs().zip(&mut self.laterals) {
                run.spill = weir.assemble(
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
                    &self.asm,
                    &mut self.sys,
                    theta,
                    exchange.tailwater,
                    exchange.transfers,
                );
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
            self.solves += 1;
            #[cfg(test)]
            if let Some((_, value)) = self.fault.filter(|&(at, _)| at == k) {
                // Test hook: a non-finite solve (a zero leading pivot leaves every row so).
                self.x.fill(value);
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
                best = e;
                best_rep = last;
                self.best_dzc.copy_from_slice(&self.dzc);
                self.best_dqc.copy_from_slice(&self.dqc);
                self.pools.save();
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
            if converged {
                break;
            }
        }
        // After the loop (native, which the native routine calls only for an
        // unconverged step after at least one iteration): restore the saved iteration when it
        // was strictly better than the last or an error is NaN. The recorded errors and location
        // become the restored iteration's; the recorded count stays the last iteration's.
        if restores_best_iterate(&last, best, last_error) {
            self.telemetry.best_iterate_restores += 1;
            self.dzc.copy_from_slice(&self.best_dzc);
            self.dqc.copy_from_slice(&self.best_dqc);
            self.pools.restore();
            if let Some((exchange, best)) = mesh.as_mut().zip(best_transfer.as_ref()) {
                exchange.transfers.clone_from_slice(best);
            }
            last.zerr = best_rep.zerr;
            last.qerr = best_rep.qerr;
            last.zerr_node = best_rep.zerr_node;
            self.out_vch.copy_from_slice(&self.best_vch);
            self.out_vtot.copy_from_slice(&self.best_vtot);
        } else {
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
        // Acceptance: the step is accepted here (converged, or after the best-iterate rule above
        // chose the state). A non-finite last iterate that the rule replaced with a finite saved
        // iteration never reaches this point as state, so the native rescue is unchanged; what is
        // refused is a step accepted as converged on a non-finite solve (an all-`NaN` solve
        // measures as zero change), or accepted with a non-finite change.
        let zero_pivot_rows = self.sys.zero_pivot_rows;
        let it = last.iterations;
        let refusal = (last.converged)
            .then(|| nonfinite_values("linear-solve increment", &self.x, it, zero_pivot_rows))
            .flatten()
            .or_else(|| nonfinite_values("stage change", &self.dzc, it, zero_pivot_rows))
            .or_else(|| nonfinite_values("flow change", &self.dqc, it, zero_pivot_rows))
            .or_else(|| {
                self.pools.first_nonfinite_delta().map(|pool| {
                    Refusal::unsupported(
                        "engine.nonfinite_solution",
                        format!(
                            "the accepted stage change of storage area {pool} is non-finite \
                             after iteration {it}; the step is refused instead of being accepted"
                        ),
                        "P1",
                    )
                })
            });
        if let Some(refusal) = refusal {
            return Err(refusal);
        }
        if let Some(exchange) = mesh.as_ref() {
            self.mesh_lateral.fill(0.0);
            for (weir, transfers) in m.mesh_laterals.iter().zip(exchange.transfers.iter()) {
                for (piece, &flow) in weir.pieces.iter().zip(transfers) {
                    self.mesh_lateral[piece.headwater_ends[0]] -= flow;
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
        self.run_using(|engine, clock| engine.step(clock.seconds, clock.theta, clock.boundary_hour))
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
        let dt64 = 3600.0 * dt_h;
        // A single initialization solve is the time-zero solve and enters volume accounting.
        // For a multi-step warm-up, accounting starts after the warm-up finishes.
        let account_time_zero = p.warmup_steps == 1;
        if account_time_zero {
            out.volume_start = self.total_volume();
            out.sa_start = self.pools.starting_volume();
        }
        let mut first_done = false;
        let mut row0 = None;
        for warmup in 0..p.warmup_steps {
            if m.inline_overflows
                .iter()
                .any(|inline| !inline.fixed_during_warmup(self.zold[inline.upstream], p.dt_s))
            {
                return Err(crate::structure_path::unsupported(
                    "elevation-controlled opening changes during warm-up",
                ));
            }
            if m.lateral_weirs().any(|weir| weir.uses_initial_ratio()) {
                self.lateral_initial_ratio =
                    crate::lateral_gate::warmup_initial_ratio(p.warmup_steps, warmup);
            }
            // Warm-up: computation interval and the plan theta.
            let r = advance(
                self,
                CoupledStep {
                    main_step: None,
                    seconds: p.dt_s,
                    theta: p.theta,
                    boundary_hour: 0.0,
                },
            )?;
            let sa_in = self.pools.step(0.0, dt64, account_time_zero.then_some(0));
            if account_time_zero {
                out.sa_hydro_ft3 += dt64 * sa_in;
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
                self.account_step(&mut out, (dt_h, p.dt_s), &inflow, &outflow);
            }
        }
        self.lateral_initial_ratio = 0.0;
        // Computation-block row 0: the last warm-up step (none: zero iterations, location -1).
        self.record_iter(&mut out, row0);
        self.record_output(&mut out, 0);
        for ((weir, run), samples) in m
            .lateral_weirs()
            .zip(&mut self.laterals)
            .zip(&mut out.lateral_weirs)
        {
            if p.warmup_steps == 0 {
                run.spill =
                    weir.initial_spill(m, &self.zold, &self.qold, &mut run.flow, &self.pools)?;
                if let Some(pool) = weir.pool_index() {
                    self.pools.add_lateral_flow(pool, m.initial_pool_spill);
                }
            }
            let (report_z, report_q) = if p.warmup_steps == 0 {
                (&self.zold, &self.qold)
            } else {
                (&self.asm.z, &self.asm.q)
            };
            weir.record(
                samples, [true; 3], report_z, report_q, &run.flow, run.spill, 0.0,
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
        out.row_step_s.push(p.dt_whole_s as f32);
        let slicing = crate::time_slice::enabled(m);
        for s in 1..=m.steps {
            // Native skips the slice request on the first call, which has no warm-up before it.
            let slices = if slicing && (s > 1 || p.warmup_steps > 0) {
                crate::time_slice::count(m, &self.qold, (t_h + dt_h) as f32).max(1)
            } else {
                1
            };
            let (step_h, step_s) = if slices > 1 {
                crate::time_slice::check_supported(m)?;
                let h = dt_h / f64::from(slices);
                (h, (h as f32) * 3600.0)
            } else {
                (dt_h, p.dt_s)
            };
            let step64 = 3600.0 * step_h;
            for slice in 1..=slices {
                t_h += step_h;
                let t_bc = t_h as f32;
                let r = advance(
                    self,
                    CoupledStep {
                        main_step: Some(s),
                        seconds: step_s,
                        theta: p.theta,
                        boundary_hour: t_bc,
                    },
                )?;
                out.sa_hydro_ft3 += step64 * self.pools.step(t_bc, step64, Some(s));
                for (v, &q) in vol.iter_mut().zip(&self.qold) {
                    *v += f64::from(q) * step64;
                }
                self.account_step(&mut out, (step_h, step_s), &inflow, &outflow);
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
                weir.record(
                    samples,
                    [
                        s % m.out_stride == 0,
                        s % os.hydro_stride == 0,
                        s % os.profile_stride == 0,
                    ],
                    &self.asm.z,
                    &self.asm.q,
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
        out.volume_end = self.total_volume();
        out.sa_end = self.pools.total_volume();
        out.sa_released_volume = self.pools.released_volume();
        if m.storage.is_empty()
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
        out.steps = m.steps;
        out.solves = self.solves;
        out.telemetry = EngineTelemetry {
            zero_pivot_rows: self.sys.zero_pivot_rows,
            ..self.telemetry
        };
        debug_assert_eq!(out.wse.len(), out.output_rows * n);
        Ok(out)
    }

    fn account_step(
        &self,
        out: &mut Output,
        (dt_h, dt_s): (f64, f32),
        inflow: &[usize],
        outflow: &[usize],
    ) {
        out.lateral_report_ft3 += (3600.0 * dt_h) * self.asm.lateral_total;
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
                let spill = rest.iter().fold(flow, |total, run| total + run.flow[node]);
                out.flow_lateral.push(if self.m.lateral_inflow.is_empty() {
                    spill
                } else {
                    self.asm.lateral[node] + spill
                });
            }
        } else if !self.mesh_lateral.is_empty() {
            if self.m.lateral_inflow.is_empty() {
                out.flow_lateral.extend_from_slice(&self.mesh_lateral);
            } else {
                out.flow_lateral.extend(
                    self.asm
                        .lateral
                        .iter()
                        .zip(&self.mesh_lateral)
                        .map(|(inflow, spill)| inflow + spill),
                );
            }
        } else if !self.m.lateral_inflow.is_empty() {
            out.flow_lateral.extend_from_slice(&self.asm.lateral);
        }
        if self.m.lateral_rules.is_some() {
            out.lateral_rule_samples
                .extend(self.asm.lateral_rule_state.trace.iter().flatten().copied());
        }
        if let Some((pump, flow)) = self.m.pump.as_ref().zip(self.pump_flow) {
            out.flow_lateral[lateral_start + pump.station.outlet_connection] += flow.discharge;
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
                [
                    0.0,
                    self.m.storage[pump.pool].initial,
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
        // Every block reads native's best buffer, which holds the minimum-error
        // iteration of the last step. Time zero keeps the initial pair.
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

    /// Native term of one boundary node for the step just taken,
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
                    // the native routine seeds both envelopes with Q divided by the channel area
                    // returned by CVAR. The time-series velocity still starts at zero.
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
mod tests {
    use super::*;
    use crate::test_support::trapezoid_model;
    use fast_unsteady_linalg::hec_skyline::{SkylineProfile, SkylineSystem};

    fn report(converged: bool, iterations: u32, zerr: f32) -> StepReport {
        StepReport {
            iterations,
            zerr,
            qerr: 0.0,
            zerr_node: 0,
            last_pool: None,
            converged,
        }
    }

    /// A solve with a zero leading pivot leaves non-finite increments, which the convergence
    /// measures (maxima built with `>`) read as zero change, i.e. converged. The guard refuses
    /// the step with `engine.nonfinite_solution` before they are measured.
    #[test]
    fn zero_leading_pivot_is_refused_not_converged() {
        let profile = SkylineProfile::from_preprocessor(
            2,
            &[1, 3],
            &[0, 1],
            &[0, 1],
            &[1, 0],
            &[1, 1],
            &[1, 1],
            &[],
        )
        .unwrap();
        let mut sys = SkylineSystem::new(profile);
        sys.set(1, 1, 0.0);
        sys.set(1, 2, 1.0);
        sys.set(2, 1, 1.0);
        sys.set(2, 2, 1.0);
        sys.rhs.copy_from_slice(&[1.0, 2.0]);
        let mut x = [0.0f32; 2];
        sys.solve(&mut x);
        // The legacy measure: a NaN increment never wins the `>` it is built from.
        let nan_only = [f32::NAN; 2];
        let mut legacy = 0.0f32;
        for v in nan_only {
            if v.abs() > legacy {
                legacy = v.abs();
            }
        }
        assert_eq!(legacy, 0.0, "a NaN-only solve would measure as converged");
        let refusal = nonfinite_values("linear-solve increment", &x, 0, sys.zero_pivot_rows)
            .expect("refused");
        assert_eq!(refusal.feature, "engine.nonfinite_solution");
        assert!(!refusal.invalid);
        assert!(refusal.detail.contains("non-finite"), "{}", refusal.detail);
        assert!(nonfinite_values("linear-solve increment", &nan_only, 3, 0).is_some());
        assert!(nonfinite_values("linear-solve increment", &[0.0, 1.0, -2.0], 0, 0).is_none());
    }

    /// The headline guard, through `Engine::step` and `Engine::run`: an all-`NaN` solve (what a
    /// zero leading pivot leaves) measures as zero change, so the step would be accepted as
    /// converged; it is refused instead.
    #[test]
    fn engine_refuses_a_step_accepted_as_converged_on_a_nan_solution() {
        let m = trapezoid_model(3, 1.0);
        let mut clean = Engine::new(&m);
        let ok = clean.step(60.0, 1.0, 0.0).expect("the clean step solves");
        assert!(ok.zerr.is_finite() && clean.zold.iter().all(|z| z.is_finite()));

        let mut engine = Engine::new(&m);
        engine.fault = Some((0, f32::NAN));
        let refusal = engine
            .step(60.0, 1.0, 0.0)
            .expect_err("a NaN solve is refused");
        assert_eq!(refusal.feature, "engine.nonfinite_solution");
        assert!(!refusal.invalid);
        assert!(
            refusal.detail.contains("linear-solve increment"),
            "{}",
            refusal.detail
        );

        let mut run = Engine::new(&m);
        run.fault = Some((0, f32::NAN));
        let refusal = run.run().expect_err("the run is refused");
        assert_eq!(refusal.feature, "engine.nonfinite_solution");
    }

    /// An unconverged step whose last, all-`NaN` iteration is taken as the minimum-error one
    /// (its measured error is zero) would add a `NaN` change to the stage and flow state; the
    /// accepted change is refused.
    #[test]
    fn engine_refuses_a_non_finite_accepted_change() {
        // `qtol` of zero keeps every iteration unconverged, so iteration 3 is the last.
        let m = trapezoid_model(3, 0.0);
        let mut engine = Engine::new(&m);
        engine.fault = Some((3, f32::NAN));
        let refusal = engine.step(60.0, 1.0, 0.0).expect_err("refused");
        assert_eq!(refusal.feature, "engine.nonfinite_solution");
        assert!(
            refusal.detail.contains("stage change"),
            "{}",
            refusal.detail
        );
    }

    /// The native best-iterate rule rescues a step whose last iteration is non-finite, so the
    /// guard (which tests the accepted state, not every solve) leaves that run untouched: the
    /// result is bit-identical to a step that stopped at the best iteration.
    #[test]
    fn a_non_finite_last_iterate_rescued_by_the_best_iterate_is_not_refused() {
        // `qtol` of zero keeps every iteration unconverged, so iteration 3 is reached.
        let m = trapezoid_model(3, 0.0);
        let mut rescued = Engine::new(&m);
        rescued.fault = Some((3, f32::INFINITY));
        let report = rescued.step(60.0, 1.0, 0.0).expect("rescued, not refused");
        assert!(
            rescued.x.iter().any(|v| v.is_infinite()),
            "the last iterate is non-finite"
        );
        assert!(!report.converged);
        assert_eq!(report.iterations, 3);
        assert_eq!(rescued.telemetry.best_iterate_restores, 1);
        assert!(report.zerr.is_finite() && report.qerr.is_finite());
        assert!(
            rescued
                .zold
                .iter()
                .chain(&rescued.qold)
                .all(|v| v.is_finite())
        );

        // The same step stopped at iteration 2 (no fault) holds the identical accepted state.
        let m2 = trapezoid_model(2, 0.0);
        let mut stopped = Engine::new(&m2);
        let reference = stopped.step(60.0, 1.0, 0.0).expect("clean");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&rescued.zold), bits(&stopped.zold));
        assert_eq!(bits(&rescued.qold), bits(&stopped.qold));
        assert_eq!(report.zerr.to_bits(), reference.zerr.to_bits());

        // And the run continues: the next step solves cleanly.
        let next = rescued.step(60.0, 1.0, 0.0).expect("continues");
        assert!(next.zerr.is_finite());
    }

    #[test]
    fn best_iterate_restore_decision_matches_the_native_rule() {
        // Unconverged, saved iteration strictly better: restore.
        assert!(restores_best_iterate(&report(false, 4, 1.0), 0.5, 2.0));
        // A tie keeps the last iteration.
        assert!(!restores_best_iterate(&report(false, 4, 1.0), 2.0, 2.0));
        // Converged steps and first-iteration steps never restore.
        assert!(!restores_best_iterate(&report(true, 4, 1.0), 0.5, 2.0));
        assert!(!restores_best_iterate(&report(false, 0, 1.0), 0.5, 2.0));
        // A NaN error restores whatever the comparison says.
        assert!(restores_best_iterate(&report(false, 2, f32::NAN), 3.0, 2.0));
    }

    #[test]
    fn structure_flow_refusal_names_nodes_time_and_values() {
        let mut asm = Assembler::new(3);
        asm.q = vec![10.0, -2.5, 0.0];
        asm.z = vec![101.5, 100.25, 99.0];
        let detail = structure_flow_detail(&asm, Some(0), 1.5, 2);
        assert!(detail.starts_with("structure flow is outside the implemented hydraulic regime"));
        assert!(
            detail.contains("between nodes 1 and 2 at t = 1.5 h, iteration 2"),
            "{detail}"
        );
        assert!(detail.contains("flow 10 / -2.5 cfs"), "{detail}");
        assert!(detail.contains("stage 101.5 / 100.25 ft"), "{detail}");
        // Without a node, or past the array, the message is the bare regime text.
        assert!(!structure_flow_detail(&asm, None, 1.5, 2).contains("between"));
        assert!(!structure_flow_detail(&asm, Some(2), 1.5, 2).contains("between"));
    }

    /// The engine tallies the assemblies and nodes above the table (the call in `step_inner`)
    /// and counts nothing for a step inside it.
    #[test]
    fn engine_tallies_stages_above_the_table() {
        let mut high = trapezoid_model(3, 0.0);
        high.ic.z = vec![120.0, 119.9];
        let mut engine = Engine::new(&high);
        engine.step(60.0, 1.0, 0.0).expect("steps above the table");
        let t = engine.telemetry;
        assert_eq!(t.above_table_assemblies, 4, "one per iteration, 0..=3");
        assert!(t.above_table_nodes >= 4, "{t:?}");

        let low = trapezoid_model(3, 0.0);
        let mut engine = Engine::new(&low);
        engine.step(60.0, 1.0, 0.0).expect("steps in the table");
        assert_eq!(engine.telemetry.above_table_assemblies, 0);
        assert_eq!(engine.telemetry.above_table_nodes, 0);
    }

    #[test]
    fn telemetry_serializes_its_counters() {
        let t = EngineTelemetry {
            above_table_assemblies: 2,
            above_table_nodes: 5,
            best_iterate_restores: 7,
            zero_pivot_rows: 1,
        };
        let v = serde_json::to_value(t).unwrap();
        assert_eq!(v["above_table_nodes"], 5);
        assert_eq!(v["best_iterate_restores"], 7);
    }
}
