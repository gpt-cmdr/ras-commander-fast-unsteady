//! Per-iteration assembly of the linearised Saint-Venant system into the skyline matrix
//!.
//!
//! Every entry is evaluated in single precision in the order that reproduces HEC-RAS 7.0.2, so that
//! the matrix and right-hand side are bitwise equal to native for the supported options:
//! - continuity row: coefficients `-theta w`, `B*_i/(2 dt)`, `+theta w`, `B*_j/(2 dt)` with
//!   `B* = (Bst L_ob + B_ch L_ch) w`; rhs `(Q_i - Q_j) w - ((B*_j dZc_j + B*_i dZc_i) 0.5)/dt`;
//! - momentum row: friction derivative `(1/Q) Sf theta g Abar` (average-slope form whatever the
//!   friction method), half convective derivative `V beta theta w`, local term
//!   `(f_ob L_ob + f_ch L_ch) (w 0.5)/dt`, stage derivatives with the `Abar` derivative and the
//!   conveyance slope; rhs with the selected friction slope and the local term
//!   `(dQc_i + dQc_j) 0.5 / dt`;
//! - per-node quantities (`NodeQ`): zone split `q1 = Q f1`, `q2 = Q (1 - f1)`, two-zone beta,
//!   `V = Q/A` with the total area including the 0.001 overbank floor.
//!
//! LPI scales the inertial terms. Contraction/expansion losses are outside this assembly.

use crate::htab::{Extension, XsProps};
use crate::libm::GeometricMeanPower;
use crate::model::{ExternalBc, Model};
use crate::network::EndKind;
use crate::params::FrictionMethod;
use fast_unsteady_linalg::hec_skyline::SkylineSystem;

/// The iterate the matrix is assembled at.
pub struct Iterate<'a> {
    pub zold: &'a [f32],
    pub qold: &'a [f32],
    pub dzc: &'a [f32],
    pub dqc: &'a [f32],
    pub theta: f32,
    pub dt: f32,
    /// Seconds from the simulation start at which boundary values are taken.
    pub t_bc: f32,
}

/// Result flags of one assembly.
#[derive(Debug, Clone, Copy, Default)]
pub struct AssemblyFlags {
    /// The convergence veto for a stage above the table. **Never set**: native behaviour above
    /// the table is undecided until a native 7.0.2 run settles it (this module's note says the
    /// warning does not block convergence, the engine header says it does), so blocking here
    /// would change results. [`Self::above_table_nodes`] observes the same event without effect.
    pub extension: bool,
    /// Nodes whose stage was above their cross-section table in this assembly (observer only).
    pub above_table_nodes: u32,
    /// First node whose stage was below its invert (the engine aborts).
    pub below_invert: Option<usize>,
    /// A structure went outside the supported flow regime.
    pub unsupported_structure_flow: bool,
    /// Upstream node (zero-based) of the structure segment that went outside the regime.
    pub structure_flow_node: Option<usize>,
}

impl AssemblyFlags {
    /// Records one node's table evaluation. Only the observer counter moves.
    pub(crate) fn observe(&mut self, props: &XsProps) {
        if props.extension == Extension::AboveTop {
            self.above_table_nodes += 1;
        }
    }
}

/// Scratch buffers reused across iterations (no allocation in the time loop), and the packed
/// skyline positions of every segment's eight coefficients, computed once (the profile lookup
/// was 5% of engine time on JH p04).
pub struct Assembler {
    pub z: Vec<f32>,
    pub q: Vec<f32>,
    pub props: Vec<XsProps>,
    pub node: Vec<NodeQ>,
    /// Channel and total velocity per node as the last assembly left them (native keeps them in
    /// the assembly's per-node arrays and writes those at output time; see [`Assembler::assemble`]).
    pub vch: Vec<f32>,
    pub vtot: Vec<f32>,
    /// True for the first node of a reach (its zero-flow substitute and velocity rules differ).
    first: Vec<bool>,
    /// Per segment start node: packed indices of (continuity dQi, dZi, dQj, dZj, momentum dQi,
    /// dZi, dQj, dZj); empty for a reach's last node.
    slots: Vec<[u32; 8]>,
    froude: Vec<f32>,
    /// Energy-option junction offset per node, set by the engine before each
    /// assembly; empty when the model has no energy junction.
    pub junction_offset: Vec<f32>,
    pub(crate) inline: Vec<crate::structure_path::InlineState>,
    pub(crate) lateral_rule_state: crate::structure_rules::RuleState,
    pub(crate) junction_stage: Vec<Option<f32>>,
    /// Boundary-hydrograph values at the clock `bc_t` (bits; `u32::MAX` = none yet): the
    /// hydrograph lookup runs once per time step instead of once per iteration (same values).
    bc_t: u32,
    bc_flow: Vec<f32>,
    bc_stage: Vec<f32>,
    geometric_mean_power: GeometricMeanPower,
    pub(crate) lateral: Vec<f32>,
    pub(crate) lateral_total: f64,
}

impl Assembler {
    pub fn new(nodes: usize) -> Self {
        Self {
            z: vec![0.0; nodes],
            q: vec![0.0; nodes],
            props: vec![XsProps::default(); nodes],
            node: vec![NodeQ::default(); nodes],
            vch: vec![0.0; nodes],
            vtot: vec![0.0; nodes],
            first: Vec::new(),
            slots: Vec::new(),
            froude: Vec::new(),
            junction_offset: Vec::new(),
            inline: Vec::new(),
            lateral_rule_state: Default::default(),
            junction_stage: Vec::new(),
            bc_t: u32::MAX,
            bc_flow: Vec::new(),
            bc_stage: Vec::new(),
            geometric_mean_power: GeometricMeanPower::default(),
            lateral: vec![0.0; nodes],
            lateral_total: 0.0,
        }
    }

    /// Precomputes the segment slots for `m` (called once per model; `assemble` does it lazily).
    pub fn prepare(&mut self, m: &Model, sys: &SkylineSystem) {
        if matches!(m.params.friction, FrictionMethod::GeometricMean) {
            self.geometric_mean_power = GeometricMeanPower::configured();
        }
        self.first = vec![false; m.net.nodes];
        for reach in &m.net.reaches {
            self.first[reach.first] = true;
        }
        self.slots = vec![[0; 8]; m.net.nodes];
        self.froude
            .resize(if m.lpi.is_some() { m.net.nodes } else { 0 }, 0.0);
        self.bc_t = u32::MAX;
        if let Some(rules) = &m.lateral_rules {
            rules.reset(&mut self.lateral_rule_state);
        }
        self.inline = m
            .inline_overflows
            .iter()
            .map(|s| {
                let mut state = crate::structure_path::InlineState::default();
                state.gates.reserve(s.gate_names.len());
                state.openings.reserve(s.gate_names.len());
                state.navigation.steady_opening = s.navigation_start_opening(m);
                if let Some(rules) = &s.rules {
                    rules.reset(&mut state.rules);
                    state.openings.extend(s.openings_at(0.0));
                }
                state
            })
            .collect();

        for reach in &m.net.reaches {
            for (i, slot) in self
                .slots
                .iter_mut()
                .enumerate()
                .take(reach.last)
                .skip(reach.first)
            {
                let rc = m.net.col_z(i);
                let rm = rc + 1;
                let c = [rc - 1, rc, rc + 1, rc + 2];
                for (k, &col) in c.iter().enumerate() {
                    slot[k] = sys.at(rc, col) as u32;
                    slot[4 + k] = sys.at(rm, col) as u32;
                }
            }
        }
    }

    pub(crate) fn continuity_stage_slots(&self, i: usize) -> [usize; 2] {
        [self.slots[i][1] as usize, self.slots[i][3] as usize]
    }

    pub(crate) fn segment_length(&self, m: &Model, i: usize) -> f32 {
        let j = i + 1;
        let (pi, pj) = (&self.props[i], &self.props[j]);
        let (ni, nj) = (&self.node[i], &self.node[j]);
        ((pi.a2 + pj.a2) * m.len_ob[i] + (pi.a1 + pj.a1) * m.len_ch[i]) / (ni.a + nj.a)
    }

    /// Zeroes `sys` and assembles every row.
    pub fn assemble(&mut self, m: &Model, it: &Iterate, sys: &mut SkylineSystem) -> AssemblyFlags {
        let mut flags = AssemblyFlags::default();
        let n = m.net.nodes;
        if self.slots.len() != n {
            self.prepare(m, sys);
        }
        if self.bc_t != it.t_bc.to_bits() || self.bc_flow.len() != m.bc.flow.len() {
            self.bc_t = it.t_bc.to_bits();
            self.bc_flow.clear();
            self.bc_flow
                .extend(m.bc.flow.iter().map(|h| h.at_hours(it.t_bc)));
            self.bc_stage.clear();
            self.bc_stage
                .extend(m.bc.stage.iter().map(|h| h.at_hours(it.t_bc)));
            for (s, state) in m.inline_overflows.iter().zip(&mut self.inline) {
                if let Some(observed) = &s.observed {
                    state.observed_flow = observed
                        .stage_at(it.t_bc)
                        .is_none()
                        .then(|| observed.flow_at(it.t_bc));
                } else if s.rules.is_none() {
                    s.update_openings(&mut state.openings, it.t_bc, it.dt, it.zold[s.upstream]);
                }
            }
            if !m.lateral_inflow.is_empty() {
                self.lateral_total = crate::lateral_inflow::evaluate(
                    &m.lateral_inflow,
                    &m.len_ob,
                    it.t_bc,
                    &mut self.lateral,
                );
            }
        }
        for i in 0..n {
            self.z[i] = it.theta * it.dzc[i] + it.zold[i];
            self.q[i] = it.dqc[i] * it.theta + it.qold[i];
            match m.tables[i].eval(self.z[i]) {
                Some(p) => {
                    let prev = if i > 0 {
                        self.node[i - 1]
                    } else {
                        NodeQ::default()
                    };
                    flags.observe(&p);
                    let q = self.q[i];
                    let nq = NodeQ::new(&p, q, &prev, self.first[i]);
                    // Velocities: channel `(Q* f1)/A1` and total `Q/A`. The
                    // first node of a reach uses the raw Q* for both; later nodes keep the
                    // previous channel velocity when A1 = 0 and divide the substituted flow.
                    if self.first[i] {
                        self.vch[i] = (q * nq.f1) / p.a1;
                        self.vtot[i] = q / nq.a;
                    } else {
                        if p.a1 != 0.0 {
                            self.vch[i] = (nq.f1 * q) / p.a1;
                        }
                        self.vtot[i] = nq.qeff / nq.a;
                    }
                    if !self.froude.is_empty() {
                        let area = p.a2 + p.a1;
                        self.froude[i] =
                            crate::lpi::Lpi::froude(self.q[i], area, p.top_width, m.params.gravity);
                    }
                    self.node[i] = nq;
                    self.props[i] = p;
                }
                None => {
                    flags.below_invert.get_or_insert(i);
                    self.props[i] = XsProps::default();
                }
            }
        }
        if flags.below_invert.is_some() {
            return flags;
        }
        sys.clear();
        let theta = it.theta;
        let mut previous_froude = f32::NAN;
        let mut sigma = 1.0;
        for (r, reach) in m.net.reaches.iter().enumerate() {
            // Upstream end: the flow row of the first node.
            let row = m.net.col_q(reach.first);
            match &reach.upstream {
                EndKind::External => match m.bc_up[r] {
                    Some(ExternalBc::Flow(k)) => {
                        sys.set(row, m.net.col_q(reach.first), 1.0);
                        // rhs uses the unweighted Q_old + dQc.
                        sys.rhs[row - 1] =
                            self.bc_flow[k] - (it.qold[reach.first] + it.dqc[reach.first]);
                    }
                    other => unreachable!("upstream external closure {other:?}"),
                },
                end => self.junction_row(m, row, reach.first, end, theta, true, sys),
            }
            // Interior segments.
            for i in reach.first..reach.last {
                let supported =
                    if let Some(k) = m.inline_overflows.iter().position(|s| s.upstream == i) {
                        m.inline_overflows[k].assemble(
                            m,
                            [&self.z, &self.q],
                            &self.props,
                            &mut self.inline[k],
                            it,
                            self.slots[i],
                            sys,
                        )
                    } else if let Some(bridge) = m.bridges.get(&i) {
                        bridge.assemble(m, self, it, self.slots[i], sys)
                    } else {
                        if let Some(lpi) = m.lpi {
                            let froude = self.froude[i].max(self.froude[i + 1]);
                            if froude != previous_froude {
                                sigma = lpi.sigma(froude);
                                previous_froude = froude;
                            }
                        }
                        self.segment(m, i, sigma, it, sys);
                        true
                    };
                if !supported {
                    flags.unsupported_structure_flow = true;
                    flags.structure_flow_node = Some(i);
                    return flags;
                }
            }
            // Downstream end: the stage row of the last node.
            let row = m.net.col_z(reach.last);
            match &reach.downstream {
                EndKind::External => match m.bc_down[r] {
                    Some(ExternalBc::NormalDepth(k)) => {
                        let nd = &m.bc.normal_depth[k];
                        let nq = &self.node[reach.last];
                        let s = nd.sqrt_slope;
                        sys.set(row, m.net.col_q(reach.last), theta);
                        // Native: -(((dK_ob + dK_ch) * theta) * sqrt(S)).
                        sys.set(row, m.net.col_z(reach.last), -((nq.kp * theta) * s));
                        sys.rhs[row - 1] = s * nq.k - self.q[reach.last];
                    }
                    Some(ExternalBc::StageHydrograph(k)) => {
                        // dZ coefficient 1.0 (not theta); rhs with the unweighted
                        // stage Z_old + dZc.
                        let b = reach.last;
                        sys.set(row, m.net.col_z(b), 1.0);
                        sys.rhs[row - 1] = self.bc_stage[k] - (it.zold[b] + it.dzc[b]);
                    }
                    Some(ExternalBc::RatingCurve(k)) => {
                        // value and slope at the step-start stage; flow weighted.
                        let rc = &m.bc.rating[k];
                        let b = reach.last;
                        let (qrc, s) = rc.xint(it.zold[b]);
                        sys.set(row, m.net.col_q(b), -theta);
                        sys.set(row, m.net.col_z(b), theta * s);
                        sys.rhs[row - 1] = self.q[b] - qrc;
                    }
                    other => unreachable!("downstream external closure {other:?}"),
                },
                EndKind::StorageStage { .. } => {} // The pool iterate is prepared by Engine.
                end => self.junction_row(m, row, reach.last, end, theta, false, sys),
            }
        }
        flags
    }

    #[allow(clippy::too_many_arguments)]
    fn junction_row(
        &self,
        m: &Model,
        row: usize,
        this: usize,
        end: &EndKind,
        theta: f32,
        upstream: bool,
        sys: &mut SkylineSystem,
    ) {
        match end {
            EndKind::StageEquality { partner } => {
                if let Some(Some(stage)) = self.junction_stage.get(this) {
                    sys.set(row, m.net.col_z(this), 1.0);
                    sys.set(row, m.net.col_z(*partner), -theta);
                    sys.rhs[row - 1] = *stage - self.z[this];
                    return;
                }
                sys.set(row, m.net.col_z(this), theta);
                sys.set(row, m.net.col_z(*partner), -theta);
                sys.rhs[row - 1] = match self.junction_offset.get(this) {
                    // Energy option: rhs = Z*_u - (Z*_a + off).
                    Some(&off) if upstream => self.z[*partner] - (self.z[this] + off),
                    _ => self.z[*partner] - self.z[this],
                };
            }
            EndKind::FlowContinuity { nodes, signs } => {
                for (&nd, &sg) in nodes.iter().zip(signs) {
                    sys.set(row, m.net.col_q(nd), sg * theta);
                }
                // rhs = -sum(sign * Q*) in the order pinned on JH p04 row 8 (a plain sum gives
                // -0.0 where native has +0.0). The last listed node is this reach's own end
                // node; the sum starts with the partner listed just before it, then the own
                // node, then the remaining partners backwards: NDCON [9, 5, 4] gives
                // (Q5 - Q4) + Q9.
                let k = nodes.len();
                if upstream {
                    // Native: start from this reach's first node Q* (listed last) and
                    // subtract each partner's sign * Q* in list order.
                    let mut s = self.q[nodes[k - 1]];
                    for idx in 0..k - 1 {
                        s -= self.q[nodes[idx]] * signs[idx];
                    }
                    sys.rhs[row - 1] = s;
                    return;
                }
                // Native: start from minus this reach's last node Q* (listed last) and
                // subtract each partner's Q* * sign in list order.
                let mut s = -self.q[nodes[k - 1]];
                for idx in 0..k - 1 {
                    s -= self.q[nodes[idx]] * signs[idx];
                }
                sys.rhs[row - 1] = s;
            }
            EndKind::External | EndKind::StorageStage { .. } => unreachable!(),
        }
    }

    #[inline]
    fn segment(&self, m: &Model, i: usize, sigma: f32, it: &Iterate, sys: &mut SkylineSystem) {
        let (g, theta, dt) = (m.params.gravity, it.theta, it.dt);
        let j = i + 1;
        let (ni, nj) = (&self.node[i], &self.node[j]);
        let (pi, pj) = (&self.props[i], &self.props[j]);
        let (zi, zj) = (self.z[i], self.z[j]);
        let (qi, qj) = (ni.qeff, nj.qeff);
        let (lch, lob) = (m.len_ch[i], m.len_ob[i]);

        // Segment geometry.
        let dx = self.segment_length(m, i);
        let w = 1.0 / dx;
        let tw = theta * w;
        let abar = (ni.a + nj.a) * 0.5;
        let half_w_dt = (w * 0.5) / dt;
        let bsi = (ni.bst * lob + pi.b1 * lch) * w;
        let bsj = (lob * nj.bst + pj.b1 * lch) * w;

        let rc = m.net.col_z(i); // continuity row p_i (one-based)
        let rm = rc + 1; // momentum row p_i + 1
        let sl = self.slots[i];

        // Continuity.
        let a = &mut sys.a;
        a[sl[0] as usize] = -tw;
        a[sl[1] as usize] = bsi / (2.0 * dt);
        a[sl[2] as usize] = tw;
        a[sl[3] as usize] = bsj / (2.0 * dt);
        sys.rhs[rc - 1] =
            ((qi - qj) + self.lateral[i]) * w - ((bsj * it.dzc[j] + bsi * it.dzc[i]) * 0.5) / dt;

        // Segment friction slope (plan option; the Jacobian always uses the average-slope
        // derivative).
        let (sfi, sfj) = (ni.sf, nj.sf);
        let sfb = match m.params.friction {
            FrictionMethod::AverageConveyance => {
                let t = (qi + qj) / (ni.k + nj.k);
                t.abs() * t
            }
            FrictionMethod::AverageFrictionSlope => (sfi + sfj) / 2.0,
            FrictionMethod::GeometricMean => {
                // Native: (Sf1/|Sf1|) * powf(|Sf1 Sf2|, 0.5), the sign from the upstream node
                // only. Intel's powf is not always the rounded sqrt (see `crate::libm`).
                let sign = sfi / sfi.abs();
                self.geometric_mean_power.half_power((sfi * sfj).abs()) * sign
            }
            FrictionMethod::HarmonicMean => (sfi * 2.0 * sfj) / (sfi + sfj),
        };
        let dzw = zj - zi;

        // Momentum Jacobian. The native code hoists g*Abar and (0.5*g)*B as common
        // subexpressions; the groupings below are the ones that make every entry bitwise on the
        // JH p04 reference systems recorded while HEC-RAS was running (54 of 54 segment-solves per entry type).
        let gab = g * abar;
        // theta*g*Abar and theta*(0.5*g) are hoisted too (pinned on the theta = 0.8 reference systems).
        let tgab = (theta * g) * abar;
        let th_half_g = theta * (0.5 * g);
        let loc_i = (ni.omf * lob + ni.f1 * lch) * half_w_dt;
        let loc_j = (lob * nj.omf + lch * nj.f1) * half_w_dt;
        // Native: the unsteady contraction/expansion loss of the node that ends
        // the segment is added to the friction slope, with its velocity derivatives.
        let (loss, dloss_i, dloss_j) = m.unsteady_losses.as_ref().map_or((0.0, 0.0, 0.0), |c| {
            contraction_expansion(c[j], ni.v, nj.v, g, dx)
        });
        let sfb = if m.unsteady_losses.is_some() {
            sfb + loss
        } else {
            sfb
        };
        let (fr_i, fr_j) = if m.unsteady_losses.is_some() {
            (
                ((1.0 / qi) * sfi + dloss_i / qi) * tgab,
                ((1.0 / qj) * sfj + dloss_j / qj) * tgab,
            )
        } else {
            (((1.0 / qi) * sfi) * tgab, ((1.0 / qj) * sfj) * tgab)
        };
        let a = &mut sys.a;
        a[sl[4] as usize] = fr_i + (loc_i - ni.v * ni.beta * tw) * sigma;
        a[sl[6] as usize] = fr_j + (nj.v * nj.beta * tw + loc_j) * sigma;
        a[sl[5] as usize] = if ni.k != 0.0 {
            sfb * (th_half_g * ni.b)
                + ((dzw * 0.5 * g * ni.b * tw - gab * tw)
                    - ((ni.kp * sfi) / ni.k + (ni.b * dloss_i) / ni.a) * tgab)
        } else {
            0.0
        };
        a[sl[7] as usize] = if nj.k != 0.0 {
            sfb * (th_half_g * nj.b)
                + ((dzw * 0.5 * g * nj.b * tw + gab * tw)
                    - ((nj.kp * sfj) / nj.k + (dloss_j * nj.b) / nj.a) * tgab)
        } else {
            0.0
        };
        // Momentum residual: T1 + (T2 + T3), local term subtracted last.
        let conv = nj.beta * nj.v * qj - ni.beta * ni.v * qi;
        let res = sfb * gab + (dzw * gab * w + conv * sigma * w);
        sys.rhs[rm - 1] = -res - ((it.dqc[i] + it.dqc[j]) * (sigma * 0.5)) / dt;
    }
}

/// Per-node quantities shared by the two segments a node belongs to (computed once per
/// iteration, in the native order of operations).
#[derive(Debug, Clone, Copy, Default)]
pub struct NodeQ {
    /// Flow used in the equations (`Q*`, or a tiny positive value when `Q*` is exactly zero:
    /// 1e-12 at the first node of a reach, 1e-10 elsewhere, as native).
    pub qeff: f32,
    /// Total conveyance `K2 + K1`, channel fraction `K1/K` and `1 - f1`.
    pub k: f32,
    pub f1: f32,
    pub omf: f32,
    /// Total flow area `A2 + A1`, conveyance slope `K'1 + K'2`, total width `B1 + B2`.
    pub a: f32,
    pub kp: f32,
    pub b: f32,
    /// Overbank plus storage width `B2 + Bstor` (continuity).
    pub bst: f32,
    /// `V = Q/A`, two-zone momentum coefficient, friction slope `|Q| Q / K^2`.
    pub v: f32,
    pub beta: f32,
    pub sf: f32,
}

impl NodeQ {
    /// `prev` carries the values the native code keeps when a quantity is undefined (zero
    /// conveyance or channel area).
    #[inline]
    pub fn new(p: &XsProps, q: f32, prev: &NodeQ, first: bool) -> Self {
        let k = p.k2 + p.k1;
        let f1 = if k != 0.0 { p.k1 / k } else { prev.f1 };
        let omf = 1.0 - f1;
        let a = p.a2 + p.a1;
        let (qeff, beta) = if q == 0.0 {
            (if first { 1e-12 } else { 1e-10 }, 1.0)
        } else {
            let (q1, q2) = (q * f1, q * omf);
            let beta = if p.a1 != 0.0 {
                ((q1 * q1) / p.a1 + (q2 * q2) / p.a2) / ((q * q) / a)
            } else {
                prev.beta
            };
            (q, beta)
        };
        let sf = if k != 0.0 {
            (qeff.abs() * qeff) / (k * k)
        } else {
            prev.sf
        };
        Self {
            qeff,
            k,
            f1,
            omf,
            a,
            kp: p.kp1 + p.kp2,
            b: p.b1 + p.b2,
            bst: p.b2 + p.bstor,
            v: qeff / a,
            beta,
            sf,
        }
    }
}

/// Native loss slope over a segment of length `length`, and its derivatives
/// scaled by the upstream and downstream velocities (`v dS/dv`). Accelerating flow uses the
/// contraction coefficient with only a downstream derivative of twice the slope.
fn contraction_expansion(
    [contraction, expansion]: [f32; 2],
    v1: f32,
    v2: f32,
    g: f32,
    length: f32,
) -> (f32, f32, f32) {
    // Unset (NaN) coefficients are read as zero, so these are the native positive tests.
    if contraction <= 0.0 && expansion <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let denominator = (g + g) * length;
    if v2 > v1 {
        let slope = (contraction * (v2 * v2 - v1 * v1)) / denominator;
        (slope, 0.0, 2.0 * slope)
    } else {
        let twice = expansion + expansion;
        (
            ((v1 * v1 - v2 * v2) * expansion) / denominator,
            (twice * (v1 * v1)) / denominator,
            (twice * -(v2 * v2)) / denominator,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::htab::{BIG, XsScalars, XsTable, col};

    fn row(z: f32, ach: f32, kch: f32) -> [f32; col::N] {
        let mut r = [0.0; col::N];
        r[col::ELEV] = z;
        r[col::AREA_CH] = ach;
        r[col::CONV_CH] = kch;
        r
    }

    /// JunctionHydraulics g03 XS 101, rows 0-7: the table tops out at 81.03 ft.
    fn jh101() -> XsTable {
        XsTable::new(
            &[
                row(74.53, 0.0, 0.0),
                row(75.03, 3.824997, 64.059105),
                row(76.03, 31.049984, 1267.4167),
                row(77.03, 65.24997, 4039.6064),
                row(78.03, 103.04997, 8065.014),
                row(79.03, 144.44997, 13287.786),
                row(80.03, 189.44998, 19703.795),
                row(81.03, 238.04999, 27331.27),
            ],
            XsScalars {
                zstrt: 75.03,
                zinc: 1.0,
                zmn: 74.54,
                elv: 82.03,
                z_ob_store: 82.53,
                pilot_top: BIG,
                slot_elev: BIG,
            },
            0,
        )
        .unwrap()
    }

    /// Stages above the table count; in-table and below-first-row stages do not, and the
    /// convergence veto `extension` stays unset (observer only).
    #[test]
    fn above_table_stages_increment_the_extension_counter() {
        let table = jh101();
        let mut flags = AssemblyFlags::default();
        for z in [79.576355, 74.78, 83.0, 90.0] {
            flags.observe(&table.eval(z).expect("above the invert"));
        }
        assert_eq!(flags.above_table_nodes, 2);
        assert!(!flags.extension, "the veto must stay unwired");
    }

    /// `Assembler::assemble` itself reports the stages above the table (deleting its
    /// `flags.observe` call leaves the count at zero) and still leaves the veto unset.
    #[test]
    fn assemble_counts_stages_above_the_table_without_vetoing_convergence() {
        use crate::test_support::trapezoid_model;
        use fast_unsteady_linalg::hec_skyline::SkylineSystem;
        let m = trapezoid_model(3, 1.0);
        let top = 100.5 + 13.0; // the last table row
        let assemble = |z: [f32; 2]| {
            let mut asm = Assembler::new(m.net.nodes);
            let mut sys = SkylineSystem::new(m.profile.clone());
            let it = Iterate {
                zold: &z,
                qold: &[200.0, 200.0],
                dzc: &[0.0, 0.0],
                dqc: &[0.0, 0.0],
                theta: 1.0,
                dt: 60.0,
                t_bc: 0.0,
            };
            asm.assemble(&m, &it, &mut sys)
        };
        let within = assemble([105.0, 104.9]);
        assert_eq!(within.above_table_nodes, 0);
        let above = assemble([top + 5.0, top + 4.0]);
        assert_eq!(above.above_table_nodes, 2);
        assert!(!above.extension, "the veto must stay unwired");
        assert_eq!(assemble([top + 5.0, 104.9]).above_table_nodes, 1);
    }
}
