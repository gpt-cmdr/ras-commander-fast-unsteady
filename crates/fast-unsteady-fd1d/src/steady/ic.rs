//! Computed initial conditions: the steady backwater profile of the initial flows.
//!
//! Order of computation (inferred from the native critical-depth chain, which is bitwise only in
//! this order): reaches in decreasing reach number. A reach whose downstream end is external
//! starts from normal depth (critical depth first, then slope control); a reach whose downstream end
//! is a junction starts with one junction step from the junction's downstream side:
//! - split (one reach in, several out): from the first section of the outgoing reach with the
//!   largest specific force (first listed on ties), over that reach's junction length;
//! - confluence: from the first section of the outgoing reach, over this reach's junction length.
//!
//! A junction step uses the contraction/expansion loss scaled by `min(Q)/max(Q)` of the two
//! sections (native method 6). Each standard step is followed by the critical-depth search the
//! native output stage performs, which only moves the critical-depth seed for later searches.

use super::hydpar::{Hyd, XsSteady, first_at_or_above, line_interp};
use super::step::{SteadyCtx, SteadyState, StepOpts};
use super::xgeom::XGeometry;
use crate::Refusal;
use crate::network::{EndKind, Network};

/// Downstream condition of a reach for the steady initial profile (boundary sidecar block
/// `Flow and Seasonal Roughness Flag (plan)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IcBoundary {
    Junction,
    NormalDepth {
        slope: f32,
    },
    /// Known water surface (steady type 1; an unsteady stage hydrograph writes its first
    /// stage here).
    KnownWs {
        ws: f32,
    },
    /// Authored starting level of the storage area at a direct downstream attachment.
    StorageStage {
        ws: f32,
    },
    /// Rating curve (steady type 4; index into the rating-curve list).
    RatingCurve {
        idx: usize,
    },
    /// A downstream end drained directly into a 2D area, before the area has warmed up with the
    /// reach-end flow. The sidecar holds no card for it; this provisional profile starts from
    /// the section's critical depth. The coupled run replaces it with the warmed area's
    /// interface stage (HEC-RAS 7.0.2 BaldEagle p15: the first reach-end stage is the
    /// conveyance-weighted stage of the wet interface cells, not critical depth).
    MeshEnd,
}

/// A steady rating curve: flows ascending, with the water surface of each flow.
#[derive(Debug, Clone, PartialEq)]
pub struct IcRating {
    pub q: Vec<f32>,
    pub ws: Vec<f32>,
}

impl IcRating {
    /// Rating curve: linear interpolation of the water surface at flow `q` between the
    /// bracketing rows (first flow `>= q`). Below the first flow the left
    /// point is `(0, max(zmin01, ws_1))`; above the last flow the last two rows extrapolate.
    pub fn water_surface(&self, q: f32, zmin01: f32) -> f32 {
        let n = self.q.len();
        let k = if self.q[n - 1] < q {
            n
        } else {
            first_at_or_above(&self.q, q).0
        };
        let (q1, w1) = if k < 2 {
            (
                0.0,
                if zmin01 <= self.ws[0] {
                    self.ws[0]
                } else {
                    zmin01
                },
            )
        } else {
            (self.q[k - 2], self.ws[k - 2])
        };
        line_interp(q1, self.q[k - 1], q, w1, self.ws[k - 1])
    }
}

/// Reads `n` values in fixed 8-column fields, 10 to a line, from `lines[*at..]`.
fn fixed_values(lines: &[&str], at: &mut usize, n: usize) -> Result<Vec<f32>, Refusal> {
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let l = lines
            .get(*at)
            .ok_or_else(|| Refusal::invalid("boundary sidecar: rating curve truncated"))?;
        *at += 1;
        for c in l.as_bytes().chunks(8).take(10) {
            if v.len() == n {
                break;
            }
            let t = std::str::from_utf8(c).unwrap_or("").trim();
            if t.is_empty() {
                continue;
            }
            v.push(
                t.parse::<f32>()
                    .map_err(|_| Refusal::invalid(format!("rating curve value {t:?}")))?,
            );
        }
    }
    Ok(v)
}

/// Reads the steady boundary cards of the `.b##` sidecar. A rating curve (type 4) is followed
/// by its point count and the flow and stage rows.
pub fn read_ic_boundaries(
    b_text: &str,
    reaches: usize,
) -> Result<(Vec<IcBoundary>, Vec<IcRating>), Refusal> {
    read_ic_cards(b_text, reaches, true)
}

/// [`read_ic_boundaries`]; `dummy_junction` skips the single-reach dummy junction record. A reach
/// drained into a 2D area keeps that record as its upstream card (it has no downstream card).
fn read_ic_cards(
    b_text: &str,
    reaches: usize,
    dummy_junction: bool,
) -> Result<(Vec<IcBoundary>, Vec<IcRating>), Refusal> {
    let lines: Vec<&str> = b_text.lines().map(|l| l.trim_end_matches('\r')).collect();
    read_ic_block(b_text, &lines, reaches, dummy_junction)
        .map(|(cards, ratings, _)| (cards, ratings))
}

/// The starting level of every storage area, in geometry order. The sidecar lists them one to a
/// line after the steady boundary cards. The plan HDF can leave out a pool that heads a reach.
pub(crate) fn read_pool_levels(
    b_text: &str,
    net: &Network,
    pools: usize,
) -> Result<Vec<f32>, Refusal> {
    let lines: Vec<&str> = b_text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let (_, _, at) = read_ic_block(b_text, &lines, external_cards(net), !net.downstream_mesh)?;
    lines
        .iter()
        .skip(at)
        .take(pools)
        .map(|line| line.trim().parse::<f32>().ok().filter(|z| z.is_finite()))
        .collect::<Option<Vec<_>>>()
        .filter(|levels| levels.len() == pools)
        .ok_or_else(|| Refusal::invalid("boundary sidecar: storage-area starting levels"))
}

/// The steady boundary cards a network's external ends consume. An end attached to a 2D area
/// (upstream or downstream) has no card.
fn external_cards(net: &Network) -> usize {
    net.reaches
        .iter()
        .flat_map(|reach| [&reach.upstream, &reach.downstream])
        .filter(|&end| *end == EndKind::External)
        .count()
        - usize::from(net.upstream_mesh)
        - usize::from(net.downstream_mesh)
}

/// The steady boundary cards, the rating curves and the index of the line after them.
/// `dummy_junction` as in [`read_ic_cards`].
fn read_ic_block(
    b_text: &str,
    lines: &[&str],
    reaches: usize,
    dummy_junction: bool,
) -> Result<(Vec<IcBoundary>, Vec<IcRating>, usize), Refusal> {
    let at = lines
        .iter()
        .position(|l| l.trim() == "Flow and Seasonal Roughness Flag (plan)")
        .ok_or_else(|| Refusal::invalid("boundary sidecar: no steady boundary block"))?;
    let mut out = Vec::with_capacity(reaches);
    let mut ratings = Vec::new();
    let mut cur = at + 2;
    if lines
        .get(cur)
        .is_some_and(|line| line.trim() == "Set WS Elevations")
    {
        // The internal stage card supplies the section ID and elevation. The
        // corresponding structure initializer applies it before solving the next section.
        cur += 1 + 2 * crate::structure_rules::prescribed_stages(b_text)?.len();
    }
    // The single-reach sidecar includes a dummy junction record before the downstream closure.
    if dummy_junction
        && reaches == 1
        && lines
            .get(cur)
            .is_some_and(|l| l.split_whitespace().eq(["2", "0", "0"]))
    {
        cur += 1;
    }
    for r in 0..reaches {
        let l = lines
            .get(cur)
            .ok_or_else(|| Refusal::invalid("boundary sidecar: steady boundaries truncated"))?;
        cur += 1;
        let t: Vec<&str> = l.split_whitespace().collect();
        let kind: i32 = t
            .first()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| Refusal::invalid(format!("steady boundary fields {t:?}")))?;
        out.push(match kind {
            1 => {
                let ws: f32 = t
                    .get(1)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| Refusal::invalid(format!("known water surface in {l:?}")))?;
                IcBoundary::KnownWs { ws }
            }
            2 => IcBoundary::Junction,
            3 => {
                let slope: f32 = t
                    .get(2)
                    .or_else(|| t.get(1))
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| Refusal::invalid(format!("normal-depth slope in {l:?}")))?;
                if !(slope > 0.0) {
                    return Err(Refusal::invalid(format!("normal-depth slope {slope}")));
                }
                IcBoundary::NormalDepth { slope }
            }
            4 => {
                let n: usize = lines
                    .get(cur)
                    .and_then(|s| s.trim().parse().ok())
                    .ok_or_else(|| Refusal::invalid("rating curve point count"))?;
                cur += 1;
                if n == 0 {
                    return Err(Refusal::invalid("rating curve without points"));
                }
                let q = fixed_values(lines, &mut cur, n)?;
                let ws = fixed_values(lines, &mut cur, n)?;
                ratings.push(IcRating { q, ws });
                IcBoundary::RatingCurve {
                    idx: ratings.len() - 1,
                }
            }
            k => {
                return Err(Refusal::unsupported(
                    "ic.downstream_type",
                    format!(
                        "steady initial-profile boundary type {k} on reach {} (critical depth \
                         is not implemented)",
                        r + 1
                    ),
                    "P1",
                ));
            }
        });
    }
    Ok((out, ratings, cur))
}

/// Maps boundary cards to reaches in native numbering. Each external end consumes one card.
/// Interior ends and reaches consume no cards.
pub fn read_network_boundaries(
    text: &str,
    net: &Network,
) -> Result<(Vec<IcBoundary>, Vec<IcRating>), Refusal> {
    read_network_boundaries_with_pools(text, net, &[], false)
}

/// [`read_network_boundaries`] with the pools the reach ends attach to. `prescribed` says that the
/// start stage of every section is given, so an upstream end may carry a known-stage card.
pub(crate) fn read_network_boundaries_with_pools(
    text: &str,
    net: &Network,
    pools: &[crate::storage::Pool],
    prescribed: bool,
) -> Result<(Vec<IcBoundary>, Vec<IcRating>), Refusal> {
    let (cards, ratings) = read_ic_cards(text, external_cards(net), !net.downstream_mesh)?;
    let mut cards = cards.into_iter();
    let mut downstream = Vec::with_capacity(net.reaches.len());
    for (r, reach) in net.reaches.iter().enumerate() {
        if reach.upstream == EndKind::External
            && !(r == 0 && net.upstream_mesh)
            && !matches!(
                (cards.next(), prescribed),
                (Some(IcBoundary::Junction), _) | (Some(IcBoundary::KnownWs { .. }), true)
            )
        {
            return Err(Refusal::unsupported(
                "ic.upstream_type",
                format!(
                    "reach {}: external upstream card sets a steady boundary",
                    r + 1
                ),
                "P2",
            ));
        }
        let boundary = match reach.downstream {
            // The warmed area's interface stage closes the profile like a known water surface.
            EndKind::External if r == 0 && net.downstream_mesh => match net.mesh_end_stage {
                Some(ws) => IcBoundary::KnownWs { ws },
                None => IcBoundary::MeshEnd,
            },
            EndKind::External => cards
                .next()
                .ok_or_else(|| Refusal::invalid("missing downstream steady boundary"))?,
            EndKind::StorageStage { pool, row } => {
                let storage = pools
                    .get(pool)
                    .filter(|storage| storage.row == Some(row))
                    .ok_or_else(|| {
                        Refusal::invalid("missing starting level for reach storage end")
                    })?;
                IcBoundary::StorageStage {
                    ws: storage.initial,
                }
            }
            _ => IcBoundary::Junction,
        };
        downstream.push(boundary);
    }
    Ok((downstream, ratings))
}

/// The computed initial profile.
#[derive(Debug, Clone)]
pub struct IcProfile {
    /// The plan prescribes the start stage of every section above the external downstream ends.
    pub(crate) prescribed: bool,
    pub z: Vec<f32>,
    /// Standard-step iterations per node (`-1` at a normal-depth boundary).
    pub iterations: Vec<i32>,
    /// Steady module state after the profile (the unsteady energy junction continues from it).
    pub state: SteadyState,
    /// The steady solution at each inline structure whose starting headwater is prescribed.
    pub(crate) inline_starts: Vec<crate::structure_path::InlineStart>,
}

/// Junction of the execution sidecar that `reach` (zero-based) flows into, with the index of
/// `reach` in its upstream list.
fn junction_below(geom: &XGeometry, reach: usize) -> Option<(usize, usize)> {
    geom.junctions
        .iter()
        .enumerate()
        .find_map(|(j, x)| x.up.iter().position(|&r| r == reach + 1).map(|k| (j, k)))
}

/// Junction length between the two listed reaches: the multi-reach side carries the lengths.
pub fn junction_length(geom: &XGeometry, j: usize, up_idx: usize, dn_idx: usize) -> f32 {
    let x = &geom.junctions[j];
    if x.down.len() > 1 {
        x.lengths[dn_idx]
    } else {
        x.lengths[up_idx]
    }
}

/// The split junction takes the outgoing reach with the largest subcritical specific force.
fn governing_outlet(
    junction: &super::xgeom::XJunction,
    net: &Network,
    hyd: &[Option<Hyd>],
) -> usize {
    let mut outlet = 0;
    let mut best = 0.0f32;
    for (i, &reach) in junction.down.iter().enumerate() {
        let node = net.reaches[reach - 1].first;
        let force = hyd[node].as_ref().map_or(0.0, |h| h.momentum);
        if best < force {
            outlet = i;
            best = force;
        }
    }
    outlet
}

/// Junction loss ratio `min(Q)/max(Q)`.
fn junction_ratio(qd: f32, qu: f32) -> f32 {
    let mut lo = if qu <= qd { qu } else { qd };
    if lo <= 0.0 {
        lo = 0.0;
    }
    let mut hi = if qd <= qu { qu } else { qd };
    if hi <= 0.0 {
        hi = 0.0;
    }
    if hi <= 0.0 || lo <= 0.0 {
        return 0.0;
    }
    let r = lo / hi;
    let r = if 1.0 <= r { 1.0 } else { r };
    if r <= 0.0 { 0.0 } else { r }
}

#[allow(clippy::too_many_arguments)]
pub fn compute(
    ctx: &SteadyCtx,
    geom: &XGeometry,
    xs: &[XsSteady],
    net: &Network,
    q: &[f32],
    bounds: &[IcBoundary],
    ratings: &[IcRating],
) -> Result<IcProfile, Refusal> {
    compute_with_regime(
        ctx,
        geom,
        xs,
        net,
        q,
        bounds,
        ratings,
        false,
        false,
        &Default::default(),
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_with_regime(
    ctx: &SteadyCtx,
    geom: &XGeometry,
    xs: &[XsSteady],
    net: &Network,
    q: &[f32],
    bounds: &[IcBoundary],
    ratings: &[IcRating],
    mixed: bool,
    lateral: bool,
    bridges: &std::collections::BTreeMap<usize, crate::structure_bridge::Bridge>,
    inline: &[crate::structure_path::InlineOverflow],
) -> Result<IcProfile, Refusal> {
    let first = compute_pass(
        ctx,
        geom,
        xs,
        net,
        q,
        bounds,
        ratings,
        mixed,
        SteadyState::default(),
        &mut [],
        bridges,
        inline,
    )?;
    if !lateral {
        return Ok(first);
    }
    // The initial pass repeats for lateral structures even when the exchange is zero.
    // Keep the preceding friction and critical-depth state for the next standard step.
    compute_pass(
        ctx,
        geom,
        xs,
        net,
        q,
        bounds,
        ratings,
        mixed,
        first.state,
        &mut [],
        bridges,
        inline,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_pass(
    ctx: &SteadyCtx,
    geom: &XGeometry,
    xs: &[XsSteady],
    net: &Network,
    q: &[f32],
    bounds: &[IcBoundary],
    ratings: &[IcRating],
    mixed: bool,
    mut st: SteadyState,
    boundary_critical: &mut [Option<(f32, f32)>],
    bridges: &std::collections::BTreeMap<usize, crate::structure_bridge::Bridge>,
    inline: &[crate::structure_path::InlineOverflow],
) -> Result<IcProfile, Refusal> {
    let n = net.nodes;
    if xs.len() != n || q.len() != n || bounds.len() != net.reaches.len() {
        return Err(Refusal::invalid("initial profile: inconsistent inputs"));
    }
    let mut z = vec![f32::NAN; n];
    let mut its = vec![-1i32; n];
    let mut hyd: Vec<Option<Hyd>> = vec![None; n];
    let mut inline_starts = Vec::new();
    let mut controls = mixed.then(|| vec![false; n]);
    let mut done = vec![false; net.reaches.len()];
    for r in (0..net.reaches.len()).rev() {
        let reach = &net.reaches[r];
        let (a, b) = (reach.first, reach.last);
        match (&reach.downstream, bounds[r]) {
            (EndKind::External, IcBoundary::NormalDepth { slope }) => {
                let prior = boundary_critical.get(b).copied().flatten();
                let (crit, _, cd) = ctx.critical_with_prior(&mut st, &xs[b], q[b], prior)?;
                if let Some(previous) = boundary_critical.get_mut(b) {
                    *previous = Some((q[b], crit));
                }
                let h = ctx.normal_depth(&xs[b], q[b], slope, crit, cd, 0.0)?;
                z[b] = h.ws;
                hyd[b] = Some(h);
            }
            (EndKind::External, IcBoundary::KnownWs { ws }) => {
                // Native sets the steady downstream control to critical depth when the
                // first prescribed stage falls below it. The transient keeps its hydrograph.
                let (crit, critical_hyd, _) = ctx.critical(&mut st, &xs[b], q[b])?;
                let h = if ws <= xs[b].zmin01 || ws <= crit {
                    critical_hyd
                } else {
                    ctx.hyd(&xs[b], ws, q[b])
                };
                z[b] = h.ws;
                hyd[b] = Some(h);
                if let Some(controls) = &mut controls {
                    controls[b] = h.ws == crit;
                }
            }
            (EndKind::External, IcBoundary::MeshEnd) => {
                let (_, critical_hyd, _) = ctx.critical(&mut st, &xs[b], q[b])?;
                z[b] = critical_hyd.ws;
                hyd[b] = Some(critical_hyd);
                if let Some(controls) = &mut controls {
                    controls[b] = true;
                }
            }
            (EndKind::External, IcBoundary::RatingCurve { idx }) => {
                // Rating-curve stage, after the critical depth.
                let (crit, _, _) = ctx.critical(&mut st, &xs[b], q[b])?;
                let rc = ratings
                    .get(idx)
                    .ok_or_else(|| Refusal::invalid("rating curve index"))?;
                let ws = rc.water_surface(q[b], xs[b].zmin01);
                if ws < crit {
                    return Err(Refusal::unsupported(
                        "ic.rating_below_critical",
                        format!("reach {}: rating-curve stage below critical", r + 1),
                        "P1",
                    ));
                }
                let h = ctx.hyd(&xs[b], ws, q[b]);
                z[b] = h.ws;
                hyd[b] = Some(h);
            }
            (EndKind::StorageStage { .. }, IcBoundary::StorageStage { ws }) => {
                if !ws.is_finite() || ws <= xs[b].zmin01 {
                    return Err(Refusal::unsupported(
                        "ic.storage_stage",
                        format!(
                            "reach {}: pool starts at or below the section minimum",
                            r + 1
                        ),
                        "P2",
                    ));
                }
                let h = ctx.hyd(&xs[b], ws, q[b]);
                z[b] = h.ws;
                hyd[b] = Some(h);
            }
            (EndKind::External, IcBoundary::Junction) => {
                return Err(Refusal::invalid(format!(
                    "reach {} ends externally but its steady boundary is a junction",
                    r + 1
                )));
            }
            (
                EndKind::FlowContinuity { .. } | EndKind::StageEquality { .. },
                IcBoundary::Junction,
            ) => {
                let (j, up_idx) = junction_below(geom, r).ok_or_else(|| {
                    Refusal::invalid(format!("reach {}: no junction in the sidecar", r + 1))
                })?;
                let x = &geom.junctions[j];
                if x.down
                    .iter()
                    .any(|&d| !done.get(d - 1).copied().unwrap_or(false))
                {
                    return Err(Refusal::unsupported(
                        "ic.network_order",
                        format!("junction below reach {} is not ready in reach order", r + 1),
                        "P2",
                    ));
                }
                let dn_idx = governing_outlet(x, net, &hyd);
                let d = net.reaches[x.down[dn_idx] - 1].first;
                let len = junction_length(geom, j, up_idx, dn_idx);
                let dn = hyd[d]
                    .ok_or_else(|| Refusal::invalid("junction: downstream section not computed"))?;
                let mut jxs = xs[b].clone();
                jxs.len = [len, len, len];
                if q[b] == 0.0 {
                    return Err(Refusal::unsupported(
                        "ic.zero_flow",
                        "zero initial flow",
                        "P1",
                    ));
                }
                let opts = StepOpts {
                    known_ws: None,
                    junction_ratio: Some(junction_ratio(q[d], q[b])),
                };
                // With prescribed starts the critical depth of the end section comes first.
                let critical_first = mixed || xs[b].prescribed.is_some();
                let res = if critical_first {
                    ctx.initial_step(&mut st, &jxs, q[b], &dn, opts)?
                } else {
                    ctx.step(&mut st, &jxs, q[b], &dn, opts)?
                };
                // The stored hydraulics are the section's own (the junction length only enters
                // the loss).
                let h = ctx.hyd(&xs[b], res.hyd.ws, q[b]);
                z[b] = h.ws;
                its[b] = res.iterations;
                hyd[b] = Some(h);
                if let Some(controls) = &mut controls {
                    controls[b] = res.critical.is_some_and(|(ws, _)| h.ws == ws);
                } else if !critical_first {
                    let _ = ctx.critical(&mut st, &xs[b], q[b]);
                }
            }
            _ => {
                return Err(Refusal::invalid(format!(
                    "reach {}: steady boundary does not match the network",
                    r + 1
                )));
            }
        }
        for i in (a..b).rev() {
            let dn = hyd[i + 1].ok_or_else(|| Refusal::invalid("initial profile order"))?;
            if q[i] == 0.0 {
                return Err(Refusal::unsupported(
                    "ic.zero_flow",
                    "zero initial flow",
                    "P1",
                ));
            }
            if let Some(ws) = xs[i].prescribed {
                // The section on the upstream side of a structure keeps its stage. Elsewhere
                // critical depth replaces a stage below it or close to critical flow.
                let structure = bridges.contains_key(&i) || inline.iter().any(|s| s.upstream == i);
                let (crit, critical_hyd, _) = ctx.critical(&mut st, &xs[i], q[i])?;
                let mut h = ctx.hyd(&xs[i], ws, q[i]);
                if !structure && (ws < crit || 0.85 <= h.froude) {
                    h = critical_hyd;
                }
                z[i] = h.ws;
                hyd[i] = Some(h);
                continue;
            }
            if let Some(spillway) = inline.iter().find(|s| s.upstream == i) {
                if spillway.prescribed_start_stage.is_some() {
                    inline_starts.extend(spillway.steady_start(ctx, st, &xs[i], q[i], &dn));
                }
                let solved = spillway.initial_hydraulics(ctx, &mut st, &xs[i], q[i], &dn).ok_or_else(|| {
                    Refusal::unsupported(
                        "ic.inline_regime",
                        format!("inline structure at section {} outside the steady free-flow regime", i + 1),
                        "P2",
                    )
                })?;
                z[i] = solved.ws;
                hyd[i] = Some(solved);
                continue;
            }
            if let Some(bridge) = bridges.get(&i) {
                let ws = bridge.initial_headwater(q[i], dn.ws).ok_or_else(|| {
                    Refusal::unsupported("ic.crossing_regime", format!("crossing at section {} with flow {} cfs and tailwater {} ft falls outside the startup rating regime", i + 1, q[i], dn.ws), "P2")
                })?;
                z[i] = ws;
                hyd[i] = Some(ctx.hyd(&xs[i], ws, q[i]));
                let _ = ctx.critical(&mut st, &xs[i], q[i]);
                continue;
            }
            let res = ctx.initial_step(&mut st, &xs[i], q[i], &dn, StepOpts::default())?;
            z[i] = res.hyd.ws;
            its[i] = res.iterations;
            hyd[i] = Some(res.hyd);
            if let Some(controls) = &mut controls {
                controls[i] = res.critical.is_some_and(|(ws, _)| res.hyd.ws == ws);
            }
        }
        done[r] = true;
    }
    if let Some(controls) = controls.filter(|v| v.iter().any(|&control| control)) {
        let mut arrivals = vec![None; net.reaches.len()];
        let mut exits = vec![None; net.reaches.len()];
        for (reach_id, reach) in net.reaches.iter().enumerate() {
            let mut upstream = arrivals[reach_id];
            // The forward pass visits the upstream external boundary before seeking a
            // control. Its critical depth seeds searches even when that boundary is subcritical.
            let first = reach.first;
            let start = if reach.upstream == EndKind::External {
                Some(ctx.critical(&mut st, &xs[first], q[first])?.1)
            } else {
                None
            };
            for i in first..reach.last {
                let known = match upstream {
                    Some(h) => h,
                    None if controls[i] => match start.filter(|_| i == first) {
                        Some(h) => h,
                        None => ctx.critical(&mut st, &xs[i], q[i])?.1,
                    },
                    None => continue,
                };
                let next = i + 1;
                let critical = ctx.critical(&mut st, &xs[next], q[next])?.1;
                let res = ctx.step_supercritical(
                    &mut st, &xs[next], q[next], &known, xs[i].len, critical, None,
                )?;
                let sub = hyd[next].expect("subcritical pass visited every section");
                if sub.momentum < res.hyd.momentum || (controls[next] && res.hyd.ws != critical.ws)
                {
                    upstream = Some(res.hyd);
                    z[next] = res.hyd.ws;
                    its[next] = res.iterations;
                } else {
                    upstream = None;
                }
            }

            let last = reach.last;
            exits[reach_id] = upstream.or_else(|| controls[last].then(|| hyd[last].unwrap()));
            let Some((j, _)) = junction_below(geom, reach_id) else {
                continue;
            };
            let junction = &geom.junctions[j];
            if junction.up.iter().any(|&r| reach_id + 1 < r) {
                continue;
            }
            // After the last incoming reach is ready, choose the active approach with the
            // largest specific force. Junction list order breaks ties.
            let mut selected: Option<(usize, usize, Hyd)> = None;
            for (up_idx, &up_reach) in junction.up.iter().enumerate() {
                if let Some(approach) = exits[up_reach - 1]
                    && selected.is_none_or(|(_, _, best)| best.momentum < approach.momentum)
                {
                    selected = Some((up_idx, net.reaches[up_reach - 1].last, approach));
                }
            }
            let Some((up_idx, from, known)) = selected else {
                continue;
            };
            let preferred = governing_outlet(junction, net, &hyd);
            let other = (0..junction.down.len()).filter(|&i| i != preferred);
            for down_idx in std::iter::once(preferred).chain(other) {
                let down_reach = junction.down[down_idx];
                let down = net.reaches[down_reach - 1].first;
                let len = junction_length(geom, j, up_idx, down_idx);
                let critical = ctx.critical(&mut st, &xs[down], q[down])?.1;
                let res = ctx.step_supercritical(
                    &mut st,
                    &xs[down],
                    q[down],
                    &known,
                    [len; 3],
                    critical,
                    Some(junction_ratio(q[from], q[down])),
                )?;
                // The junction step carries the supercritical solution across the junction.
                // The mixed-flow check can recover the subcritical profile within the outgoing
                // reach.
                arrivals[down_reach - 1] = Some(res.hyd);
                z[down] = res.hyd.ws;
                its[down] = res.iterations;
            }
        }
    }
    Ok(IcProfile {
        inline_starts,
        prescribed: xs.iter().any(|x| x.prescribed.is_some()),
        z,
        iterations: its,
        state: st,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Steady boundary block of a JunctionHydraulics plan with a rating curve on reach 2 and a
    // known water surface on reach 3 (numbers only).
    const BLOCK: &str = "Flow and Seasonal Roughness Flag (plan)
       F       F
       2       0       0
       4
      10
      .9    17.4    55.1   109.4   264.9   483.6   816.8  2059.4  4229.4  8209.8
    69.1    70.1    71.1    72.1    74.1    76.1    78.1    81.1    84.1    88.1
       1   73.11       0
";

    #[test]
    fn reads_rating_curve_and_known_ws() {
        let (b, r) = read_ic_boundaries(BLOCK, 3).unwrap();
        assert_eq!(b[0], IcBoundary::Junction);
        assert_eq!(b[1], IcBoundary::RatingCurve { idx: 0 });
        assert_eq!(b[2], IcBoundary::KnownWs { ws: 73.11 });
        assert_eq!(r[0].q.len(), 10);
        assert_eq!(r[0].ws[9], 88.1);
    }

    #[test]
    fn pool_levels_follow_the_boundary_cards() {
        let net = Network::new_with_storage(
            2,
            6,
            &[2, 4],
            &[1],
            &[2],
            &[5],
            &[0],
            &[2],
            &[0],
            &[1],
            &[0],
            &[0.0],
            &[0.0],
            1,
            &[5, 6],
            &[0, 1],
            &[-1],
        )
        .unwrap();
        // A reach headed by a pool has one card, for its downstream end.
        let text = "Flow and Seasonal Roughness Flag (plan)
       F       F
Set WS Elevations
      11
       3     657
       3       0   .0003
   559.7
     657
       1       3       0       1
";
        assert_eq!(read_pool_levels(text, &net, 2).unwrap(), [559.7, 657.0]);
        assert!(read_pool_levels(text, &net, 3).is_err());
        let (bounds, _) = read_network_boundaries(text, &net).unwrap();
        assert_eq!(bounds, [IcBoundary::NormalDepth { slope: 0.0003 }]);
    }

    #[test]
    fn rating_curve_stage_matches_native() {
        // Native 7.0.2 initial stage at the rating-curve boundary for 305 cfs.
        let (_, r) = read_ic_boundaries(BLOCK, 3).unwrap();
        assert_eq!(r[0].water_surface(305.0, 60.0).to_bits(), 0x4294_eef5); // 74.46671
    }
}
