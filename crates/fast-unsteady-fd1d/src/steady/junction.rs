//! Energy-option junction in the unsteady matrix (native `UPBND` -> `UN_J_BCKWTR_SPLIT`),
//! P1-02 section 7.
//!
//! For a split junction with the geometry flag `Unsteady Energy`, the stage-tie rows of the
//! outgoing reaches carry an offset: `rhs = Z*_u - (Z*_a + off)`. Once per junction and solve:
//! - `d` is the first section of the outgoing reach with the largest `Q*` (strict `>` from
//!   -1e38, so the first listed reach wins ties) and `L` its junction length;
//! - when `Q*_u >= 0` and `Q*_d >= 0`, one steady standard step ([`super::step`]) from `d`
//!   (stage `Z*_d`, flow `Q*_d`) to the upstream section `u` (flow `Q*_u`, all three lengths
//!   `L`, first trial `Z*_u`) gives `WS`;
//! - when that step does not converge, the native post-processing pulls `WS` towards the
//!   step-start stage difference (`0.95` above five tolerances, half-way above two);
//! - `off = WS - Z*_d`, and `0` when either flow is negative.

use super::hydpar::{Hyd, XsSteady};
use super::step::{SteadyCtx, SteadyState, StepOpts};
use super::xgeom::XJunction;
use crate::Refusal;
use crate::assemble::Iterate;
use crate::network::{EndKind, Network};

#[derive(Debug, Clone)]
pub struct EnergyJunction {
    /// Last section of the incoming reach.
    pub up: usize,
    /// First section and junction length of each outgoing reach, in sidecar order.
    pub branches: Vec<(usize, f32)>,
    /// The section `u` with each branch's junction length.
    pub up_xs: Vec<XsSteady>,
}

impl EnergyJunction {
    /// Offset of the stage-tie rows for the current iterate.
    #[allow(clippy::too_many_arguments)]
    pub fn offset(
        &self,
        ctx: &SteadyCtx,
        st: &mut SteadyState,
        xs: &[XsSteady],
        zold: &[f32],
        dzc: &[f32],
        qold: &[f32],
        dqc: &[f32],
        theta: f32,
    ) -> Result<f32, Refusal> {
        let mut qbest = -1e38f32;
        let mut pick = 0;
        for (k, &(f, _)) in self.branches.iter().enumerate() {
            let qs = dqc[f] * theta + qold[f];
            if qbest < qs {
                qbest = qs;
                pick = k;
            }
        }
        let u = self.up;
        let (d, _) = self.branches[pick];
        let qu = dqc[u] * theta + qold[u];
        let qd = dqc[d] * theta + qold[d];
        let zu = dzc[u] * theta + zold[u];
        let zd = theta * dzc[d] + zold[d];
        if !(0.0 <= qu && 0.0 <= qd) {
            return Ok(0.0);
        }
        let dn = ctx.hyd(&xs[d], zd, qd);
        let opts = StepOpts {
            known_ws: Some(zu),
            junction_ratio: None,
        };
        let r = ctx.step(st, &self.up_xs[pick], qu, &dn, opts)?;
        let mut ws = r.hyd.ws;
        if r.converged {
            return Ok(ws - zd);
        }
        let dz_old = zold[u] - zold[d];
        let tol = ctx.tol;
        let y = if 1.0 <= r.head_loss { 1.0 } else { r.head_loss };
        match r.critical {
            Some((zc, egc)) if !(egc <= y + dn.eg) => ws = zc,
            _ => {
                let e = r.error.abs();
                if 2.0 * tol < e {
                    ws = if tol * 5.0 < e {
                        dz_old * 0.95 + zd
                    } else {
                        ((ws - zd) + dz_old) * 0.5 + zd
                    };
                }
            }
        }
        let res = match r.critical {
            Some((zc, _)) => {
                if zc <= ws {
                    ws
                } else {
                    zc
                }
            }
            None => ws,
        };
        Ok(res - zd)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct EnergyConfluence {
    down: usize,
    branches: Vec<EnergyConfluenceBranch>,
}

#[derive(Debug, Clone)]
struct EnergyConfluenceBranch {
    up: usize,
    section: XsSteady,
}

impl EnergyConfluence {
    pub(crate) fn read(j: &XJunction, net: &Network, xs: &[XsSteady]) -> Result<Self, Refusal> {
        let reach = |r: usize| {
            net.reaches
                .get(r.wrapping_sub(1))
                .ok_or_else(|| Refusal::invalid(format!("junction reach {r}")))
        };
        let down = reach(j.down[0])?.first;
        let mut branches = Vec::new();
        for (&i, &len) in j.up.iter().zip(&j.lengths) {
            let r = reach(i)?;
            if r.downstream != (EndKind::StageEquality { partner: down }) {
                return Err(Refusal::unsupported(
                    "network.energy_junction",
                    "upstream reach lacks a confluence stage tie",
                    "P2",
                ));
            }
            let mut section = xs[r.last].clone();
            section.len = [len; 3];
            branches.push(EnergyConfluenceBranch {
                up: r.last,
                section,
            });
        }
        Ok(Self { down, branches })
    }

    pub(crate) fn fill_stages(
        &self,
        ctx: &SteadyCtx,
        state: &mut SteadyState,
        xs: &[XsSteady],
        it: &Iterate,
        stages: &mut [Option<f32>],
    ) -> Result<(), Refusal> {
        let d = self.down;
        let qd = (it.theta * it.dqc[d] + it.qold[d]).max(0.0);
        let zd = it.theta * it.dzc[d] + it.zold[d];
        // All tributaries share the same downstream section at this iterate.
        let dn = ctx.hyd(&xs[d], zd, qd);
        for branch in &self.branches {
            let u = branch.up;
            let qu = (it.theta * it.dqc[u] + it.qold[u]).max(0.0);
            let zu = it.theta * it.dzc[u] + it.zold[u];
            let old_drop = it.zold[u] - it.zold[d];
            stages[u] = Some(branch.stage(ctx, state, &dn, qu, zu, old_drop)?);
        }
        Ok(())
    }
}

impl EnergyConfluenceBranch {
    fn stage(
        &self,
        ctx: &SteadyCtx,
        state: &mut SteadyState,
        dn: &Hyd,
        qu: f32,
        zu: f32,
        old_drop: f32,
    ) -> Result<f32, Refusal> {
        let qd = dn.q[0];
        let zd = dn.ws;
        let hi = qu.max(qd);
        let ratio = if hi > 0.0 { qu.min(qd) / hi } else { 0.0 };
        let opts = StepOpts {
            known_ws: Some(zu),
            junction_ratio: Some(ratio),
        };
        let r = ctx.step(state, &self.section, qu, dn, opts)?;
        let mut ws = r.hyd.ws;
        if r.converged {
            return Ok(ws);
        }
        let err = r.error.abs();
        match r.critical {
            Some((zc, egc)) if egc > dn.eg + r.head_loss.min(1.0) => ws = zc,
            _ if err > ctx.tol * 5.0 => ws = old_drop * 0.95 + zd,
            _ if err > ctx.tol * 2.0 => ws = ((ws - zd) + old_drop) * 0.5 + zd,
            _ => {}
        }
        Ok(r.critical.map_or(ws, |(zc, _)| ws.max(zc)))
    }
}
