//! Initial conditions.
//!
//! `Event Conditions/Unsteady/Initial Conditions@Startup Mode = Computed` means the native solver
//! computes a steady backwater profile from the initial flows before the warm-up.
//! - The **initial flows** come from the boundary sidecar block `Initial Conditions Flow
//!   Information` (`count`, then `flow node` pairs; a flow applies from its node down to the
//!   next listed node). On JH p04 and 3R p02 they equal the native `Starting Differences Q` row 0
//!   exactly.
//! - The **initial stages** are computed by the steady standard step on the exact geometry of
//!   the execution sidecar ([`crate::steady::ic`]); on JH p04 and 3R p02 they equal native
//!   `Starting Differences WSE` row 0 bit for bit.
//! - For comparison, the stages can still be taken from a native results HDF of the same plan
//!   (`--ic-oracle`, labelled `ic_source = native_oracle`).

use crate::Refusal;
use crate::structure_input::SectionIndex;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::hdf::H5;
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IcSource {
    /// Stages from a native results HDF of the same plan (test oracle).
    NativeOracle,
    /// Steady standard-step profile computed from the bundle ([`crate::steady::ic`]).
    Computed,
    /// Section stages and flows from the plan's native restart file.
    RestartFile,
}

#[derive(Debug, Clone, Serialize)]
pub struct InitialState {
    pub z: Vec<f32>,
    pub q: Vec<f32>,
    pub source: IcSource,
    /// Whether the sidecar flows equal the oracle's flows bit for bit (`None` without oracle).
    pub flows_match_oracle: Option<bool>,
}

impl InitialState {
    /// Flow already exchanged across a lateral before warm-up. The 6.6 startup
    /// profile defers *all* lateral exchange to warm-up (see Model::read).
    /// Changes in the entered section flows must not become a lateral source,
    /// even when the start profile came from a native results file.
    pub(crate) fn warmup_exchange(&self, i: usize, hecras_6_6: bool) -> f32 {
        if hecras_6_6 {
            0.0
        } else {
            self.q[i] - self.q[i + 1]
        }
    }
}

const UNSET_FLOW: f32 = 3.1e38;

/// The reaches in an order that puts each one after those whose flows it adds up at its head.
fn reaches_downstream(net: &crate::network::Network) -> Result<Vec<usize>, Refusal> {
    let mut order = Vec::with_capacity(net.reaches.len());
    while order.len() < net.reaches.len() {
        let known = |node: usize| {
            order
                .iter()
                .any(|&r: &usize| (net.reaches[r].first..=net.reaches[r].last).contains(&node))
        };
        let next: Vec<_> = (0..net.reaches.len())
            .filter(|r| !order.contains(r))
            .filter(|&r| match &net.reaches[r].upstream {
                crate::network::EndKind::FlowContinuity { nodes, .. } => {
                    nodes.iter().all(|&n| n == net.reaches[r].first || known(n))
                }
                _ => true,
            })
            .collect();
        if next.is_empty() {
            return Err(Refusal::invalid("reaches that feed each other in a loop"));
        }
        order.extend(next);
    }
    Ok(order)
}

/// Gives every reach without entered flows its flow at the start, from the upper reaches down: the
/// reaches that meet at its head, or its own hydrograph (`head`), and on the way down the side
/// inflow `side` of each segment.
fn fill_start_flows(
    net: &crate::network::Network,
    side: &[f32],
    q: &mut [f32],
    head: impl Fn(usize) -> Option<f32>,
) -> Result<(), Refusal> {
    for r in reaches_downstream(net)? {
        let reach = &net.reaches[r];
        let first = reach.first;
        let missing = q[first..=reach.last]
            .iter()
            .take_while(|&&value| value == UNSET_FLOW)
            .count();
        if missing == 0 {
            continue;
        }
        q[first] = match &reach.upstream {
            crate::network::EndKind::FlowContinuity { nodes, signs } => nodes
                .iter()
                .zip(signs)
                .filter(|&(&node, _)| node != first)
                .fold(0.0, |sum, (&node, sign)| sum + q[node] * sign),
            _ => head(first).ok_or_else(|| {
                Refusal::invalid(format!(
                    "unset flow at node {} has no upstream flow hydrograph",
                    first + 1
                ))
            })?,
        };
        for node in first + 1..first + missing {
            q[node] = q[node - 1] + side[node - 1];
        }
    }
    Ok(())
}

const SD: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections";

/// Initial flows from the `.b##` sidecar.
pub fn sidecar_flows(
    b_path: &Path,
    reaches: &[(usize, usize)],
    nodes: usize,
) -> Result<Vec<f32>, Refusal> {
    sidecar_flows_indexed(b_path, reaches, nodes, None)
}

fn sidecar_flows_indexed(
    b_path: &Path,
    reaches: &[(usize, usize)],
    nodes: usize,
    sections: Option<&SectionIndex>,
) -> Result<Vec<f32>, Refusal> {
    let text = read_sidecar(b_path)?;
    flows_from_text(&text, reaches, nodes, sections)
}

fn read_sidecar(b_path: &Path) -> Result<String, Refusal> {
    std::fs::read_to_string(b_path)
        .map_err(|e| Refusal::invalid(format!("{}: {e}", b_path.display())))
}

fn flows_from_text(
    text: &str,
    reaches: &[(usize, usize)],
    nodes: usize,
    sections: Option<&SectionIndex>,
) -> Result<Vec<f32>, Refusal> {
    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let at = lines
        .iter()
        .position(|l| l.trim() == "Initial Conditions Flow Information")
        .ok_or_else(|| {
            Refusal::invalid("boundary sidecar: no Initial Conditions Flow Information")
        })?;
    let count: usize = lines
        .get(at + 1)
        .and_then(|l| l.split_whitespace().next())
        .and_then(|t| t.parse().ok())
        .ok_or_else(|| Refusal::invalid("boundary sidecar: bad initial-flow count"))?;
    let mut nums = Vec::new();
    let mut k = at + 2;
    while nums.len() < 2 * count {
        let l = lines
            .get(k)
            .ok_or_else(|| Refusal::invalid("boundary sidecar: initial flows truncated"))?;
        for t in l.split_whitespace() {
            nums.push(t);
        }
        k += 1;
    }
    let mut start: Vec<(usize, f32)> = Vec::with_capacity(count);
    for p in nums.chunks(2).take(count) {
        let q: f32 = p[0]
            .parse()
            .map_err(|_| Refusal::invalid(format!("initial flow {:?}", p[0])))?;
        let n: usize = p[1]
            .parse()
            .map_err(|_| Refusal::invalid(format!("initial flow node {:?}", p[1])))?;
        let section = match sections {
            Some(sections) => sections.section(n, "initial flow")?,
            None if (1..=nodes).contains(&n) => n - 1,
            None => {
                return Err(Refusal::invalid(format!(
                    "initial flow node {n} out of range"
                )));
            }
        };
        start.push((section, q));
    }
    let mut q = vec![f32::NAN; nodes];
    for &(first, last) in reaches {
        let mut cur = f32::NAN;
        for (i, qi) in q.iter_mut().enumerate().take(last + 1).skip(first) {
            if let Some(&(_, v)) = start.iter().find(|(n, _)| *n == i) {
                cur = v;
            }
            *qi = cur;
        }
    }
    if let Some(i) = q.iter().position(|v| v.is_nan()) {
        return Err(Refusal::invalid(format!(
            "no initial flow covers node {}",
            i + 1
        )));
    }
    Ok(q)
}

/// The sections with their prescribed start stages when the plan sets one at every section above
/// the external downstream ends; `None` when it sets fewer.
fn prescribed_profile(
    text: &str,
    sections: &SectionIndex,
    net: &crate::network::Network,
    steady: &crate::steady::SteadyModel,
) -> Result<Option<Vec<crate::steady::hydpar::XsSteady>>, Refusal> {
    let mut xs = steady.xs.clone();
    for (node, stage) in crate::structure_rules::prescribed_stages(text)? {
        let section = sections.section(node, "prescribed start stage")?;
        xs[section].prescribed = Some(stage);
    }
    let complete = net.reaches.iter().all(|reach| {
        let end = reach.last + usize::from(reach.downstream != crate::network::EndKind::External);
        xs[reach.first..end].iter().all(|x| x.prescribed.is_some())
            && (end > reach.last || xs[reach.last].prescribed.is_none())
    });
    Ok(complete.then_some(xs))
}

fn startup_computed(b: &Bundle) -> Result<(), Refusal> {
    let mode =
        b.h5.attrs("Event Conditions/Unsteady/Initial Conditions")
            .map_err(Refusal::invalid)?
            .get("Startup Mode")
            .and_then(|v| v.as_text().map(str::to_owned))
            .unwrap_or_default();
    if mode != "Computed" {
        return Err(Refusal::unsupported(
            "ic.startup_mode",
            format!("Initial Conditions Startup Mode = {mode:?}"),
            "P1",
        ));
    }
    Ok(())
}

impl InitialState {
    /// Checks the startup mode and builds the initial state from a native oracle file.
    pub fn from_oracle(
        b: &Bundle,
        oracle: &Path,
        reaches: &[(usize, usize)],
        nodes: usize,
    ) -> Result<Self, Refusal> {
        Self::from_oracle_with_flow(b, oracle, reaches, nodes, false)
    }

    pub(crate) fn from_oracle_with_flow(
        b: &Bundle,
        oracle: &Path,
        reaches: &[(usize, usize)],
        nodes: usize,
        use_oracle_flow: bool,
    ) -> Result<Self, Refusal> {
        startup_computed(b)?;
        let q_side = sidecar_flows_indexed(
            &b.summary.boundary_sidecar.path,
            reaches,
            nodes,
            Some(&SectionIndex::read(b)?),
        )?;
        let h = H5::open(oracle).map_err(Refusal::invalid)?;
        let read_row0 = |name: &str| -> Result<Vec<f32>, Refusal> {
            let (shape, v) = h
                .f32_array(&format!("{SD}/{name}"))
                .map_err(Refusal::invalid)?;
            if shape != [3, nodes as u64] {
                return Err(Refusal::invalid(format!(
                    "oracle {name}: shape {shape:?}, expected [3, {nodes}]"
                )));
            }
            Ok(v[..nodes].to_vec())
        };
        let z = read_row0("Starting Differences WSE")?;
        let q_oracle = read_row0("Starting Differences Q")?;
        h.verify_source().map_err(Refusal::invalid)?;
        let flows_match_oracle = q_oracle
            .iter()
            .zip(&q_side)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        Ok(Self {
            z,
            q: if use_oracle_flow { q_oracle } else { q_side },
            source: IcSource::NativeOracle,
            flows_match_oracle: Some(flows_match_oracle),
        })
    }

    /// Checks the startup mode and computes the steady initial profile from the bundle.
    pub fn computed(
        b: &Bundle,
        steady: &crate::steady::SteadyModel,
        net: &crate::network::Network,
    ) -> Result<(Self, crate::steady::ic::IcProfile), Refusal> {
        Self::computed_structures(b, steady, net, &Default::default(), &[], None, None)
            .map(|(ic, profile, _)| (ic, profile))
    }

    pub(crate) fn computed_structures(
        b: &Bundle,
        steady: &crate::steady::SteadyModel,
        net: &crate::network::Network,
        bridges: &std::collections::BTreeMap<usize, crate::structure_bridge::Bridge>,
        inline: &[crate::structure_path::InlineOverflow],
        weir: Option<&crate::lateral_weir::LateralWeir>,
        pool_stage: Option<f32>,
    ) -> Result<(Self, crate::steady::ic::IcProfile, f32), Refusal> {
        Self::computed_structures_with_pools(
            b,
            steady,
            net,
            bridges,
            inline,
            weir,
            pool_stage,
            &[],
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn computed_structures_with_pools(
        b: &Bundle,
        steady: &crate::steady::SteadyModel,
        net: &crate::network::Network,
        bridges: &std::collections::BTreeMap<usize, crate::structure_bridge::Bridge>,
        inline: &[crate::structure_path::InlineOverflow],
        weir: Option<&crate::lateral_weir::LateralWeir>,
        pool_stage: Option<f32>,
        pools: &[crate::storage::Pool],
        lateral: &[crate::lateral_inflow::Inflow],
    ) -> Result<(Self, crate::steady::ic::IcProfile, f32), Refusal> {
        startup_computed(b)?;
        let reaches: Vec<(usize, usize)> = net.reaches.iter().map(|r| (r.first, r.last)).collect();
        let text = read_sidecar(&b.summary.boundary_sidecar.path)?;
        let sections = SectionIndex::read(b)?;
        let mut q = flows_from_text(&text, &reaches, net.nodes, Some(&sections))?;
        let seed_single_reach = reaches.len() == 1 && q.iter().all(|&flow| flow == UNSET_FLOW);
        let prescribed =
            if b.summary.ruleset == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66) {
                prescribed_profile(&text, &sections, net, steady)?
            } else {
                None
            };
        if text.lines().any(|line| line.trim() == "Set WS Elevations")
            && prescribed.is_none()
            && !inline
                .iter()
                .any(|structure| structure.prescribed_start_stage.is_some())
        {
            return Err(Refusal::unsupported(
                "ic.prescribed_internal_stage",
                "prescribed internal stage outside an implemented structure",
                "P2",
            ));
        }
        // The side inflow of each segment at the start, for a network whose flows are all unset.
        let mut side = vec![0.0; net.nodes];
        if !seed_single_reach
            && b.summary.ruleset == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66)
            && q.iter().all(|&flow| flow == UNSET_FLOW)
        {
            crate::lateral_inflow::evaluate(lateral, 0.0, &mut side);
        }
        if q.contains(&UNSET_FLOW) {
            let bounds = crate::boundary::Boundaries::read(b, net.nodes)?;
            fill_start_flows(net, &side, &mut q, |node| {
                let hydrograph = bounds.flow.iter().find(|h| h.node == node)?;
                Some(hydrograph.at_hours(0.0))
            })?;
            if q.contains(&UNSET_FLOW) {
                return Err(Refusal::unsupported(
                    "ic.unset_interior_flow",
                    "unset initial flow at an interior section",
                    "P2",
                ));
            }
        }
        if seed_single_reach {
            crate::lateral_inflow::add_initial_point_flows(b, &sections, &mut q)?;
        }
        let (bounds, ratings) = crate::steady::ic::read_network_boundaries_with_pools(
            &text,
            net,
            pools,
            prescribed.is_some(),
        )?;
        let mixed = crate::lpi::Lpi::from_text(&text)?.is_some();
        let (prof, spill) = if let Some(weir) = weir.filter(|w| {
            let (_, receiver) = w.steady_reach_nodes();
            let reach_count = 1 + usize::from(receiver.is_some());
            bridges.is_empty()
                && inline.is_empty()
                && w.supports_active_start(pool_stage)
                && net.reaches.len() == reach_count
                && net.reaches.iter().all(|reach| {
                    reach.upstream == crate::network::EndKind::External
                        && reach.downstream == crate::network::EndKind::External
                })
        }) {
            compute_lateral_profile(
                steady, net, &mut q, &bounds, &ratings, mixed, weir, pool_stage,
            )?
        } else {
            let profile = crate::steady::ic::compute_with_regime(
                &steady.ctx,
                &steady.geom,
                prescribed.as_deref().unwrap_or(&steady.xs),
                net,
                &q,
                &bounds,
                &ratings,
                mixed,
                steady.lateral && bridges.is_empty() && inline.is_empty(),
                bridges,
                inline,
            )?;
            // A prescribed profile takes no lateral exchange: native starts from its flows as given.
            if !profile.prescribed && weir.is_some_and(|weir| !weir.is_dry(&profile.z)) {
                return Err(Refusal::unsupported(
                    "structure.lateral_wet_start",
                    "steady exchange is outside the qualified lateral-weir configuration",
                    "P2",
                ));
            }
            (profile, 0.0)
        };
        Ok((
            Self {
                z: prof.z.clone(),
                q,
                source: IcSource::Computed,
                flows_match_oracle: None,
            },
            prof,
            spill,
        ))
    }
}

/// Steady-start entry points for the finite-volume engine. They compute the same native
/// startup profile without reading the finite-difference unsteady solver settings.
impl InitialState {
    fn startup_model(
        b: &Bundle,
        crossings: bool,
        lateral: bool,
    ) -> Result<(crate::steady::SteadyModel, crate::network::Network), Refusal> {
        let net = crate::network::Network::from_hdf(&b.h5, b.summary.cross_sections as usize)?;
        let (gravity, friction) = crate::params::steady_settings(&b.summary.plan_parameters)?;
        let stations: Vec<_> = b
            .cross_sections()
            .map_err(|e| Refusal::invalid(e.to_string()))?
            .into_iter()
            .map(|[_, _, station, _]| station)
            .collect();
        let steady = crate::steady::SteadyModel::build_for_startup(
            &b.summary.execution_sidecar.path,
            &net,
            &stations,
            gravity,
            friction,
            crossings,
            lateral,
        )?;
        Ok((steady, net))
    }

    /// Computes the steady cross-section profile without reading unsteady solver settings.
    /// The finite-volume engine uses this profile as input to its cell and face initialization.
    pub fn computed_from_bundle(b: &Bundle) -> Result<Self, Refusal> {
        let (steady, net) = Self::startup_model(b, false, false)?;
        Ok(Self::computed(b, &steady, &net)?.0)
    }

    /// Computes the startup profile for a reach whose mesh laterals are dry at startup.
    pub fn computed_with_dry_mesh_laterals(b: &Bundle) -> Result<Self, Refusal> {
        let (mut steady, net) = Self::startup_model(b, false, true)?;
        steady.lateral = false;
        Ok(Self::computed(b, &steady, &net)?.0)
    }

    /// Computes the initial stages from the preprocessed bridge and culvert ratings.
    pub fn computed_with_crossings(b: &Bundle) -> Result<Self, Refusal> {
        let (steady, net) = Self::startup_model(b, true, false)?;
        let bridges = crate::structure_bridge::Bridge::read(b, &net)?;
        Ok(Self::computed_structures(b, &steady, &net, &bridges, &[], None, None)?.0)
    }

    /// Computes the steady profile for a single reach exchanging flow with a level pool.
    /// The closure returns transfers starting at the supplied cross section in river order.
    pub fn computed_with_lateral_pool(
        b: &Bundle,
        first_segment_face: usize,
        exchange: impl Fn(&crate::steady::XGeometry, &[f32], &[f32]) -> Result<Vec<f32>, Refusal>,
    ) -> Result<(Self, f32), Refusal> {
        use crate::network::EndKind;
        use crate::steady::{SteadyState, ic};

        startup_computed(b)?;
        let (steady, net) = Self::startup_model(b, false, true)?;
        let [reach] = net.reaches.as_slice() else {
            return Err(Refusal::invalid("steady lateral pool requires one reach"));
        };
        if reach.upstream != EndKind::External
            || reach.downstream != EndKind::External
            || !(reach.first..reach.last).contains(&first_segment_face)
        {
            return Err(Refusal::invalid("invalid steady lateral pool connection"));
        }
        let text = read_sidecar(&b.summary.boundary_sidecar.path)?;
        let sections = SectionIndex::read(b)?;
        let base = flows_from_text(
            &text,
            &[(reach.first, reach.last)],
            net.nodes,
            Some(&sections),
        )?;
        let (bounds, ratings) = ic::read_network_boundaries(&text, &net)?;
        let mixed = mixed_flow_startup(&text)?;
        let mut q = base.clone();
        let mut state = SteadyState::default();
        let mut boundary_critical = vec![None; net.nodes];
        let mut applied = 0.0;
        for trial in 0..3 {
            let profile = ic::compute_pass(
                &steady.ctx,
                &steady.geom,
                &steady.xs,
                &net,
                &q,
                &bounds,
                &ratings,
                mixed,
                state,
                &mut boundary_critical,
                &Default::default(),
                &[],
            )?;
            let transfers = exchange(&steady.geom, &profile.z, &q)?;
            if transfers.is_empty()
                || transfers.len() > reach.last - first_segment_face
                || transfers.iter().any(|flow| !flow.is_finite())
            {
                return Err(Refusal::invalid("invalid steady lateral pool transfers"));
            }
            let raw: f32 = transfers.iter().sum();
            if raw > 0.0 && raw >= 0.01 * base[reach.first] {
                break;
            }
            if trial > 0 && (raw - applied).abs() <= 0.5 * raw.abs() {
                return Ok((
                    Self {
                        z: profile.z,
                        q,
                        source: IcSource::Computed,
                        flows_match_oracle: None,
                    },
                    applied,
                ));
            }
            if trial == 0 && raw == 0.0 {
                boundary_critical.fill(None);
            }
            let next = if trial == 0 {
                0.3 * raw
            } else {
                (applied + raw) * 0.5
            };
            applied = 0.0;
            q.copy_from_slice(&base);
            if raw != 0.0 {
                let fraction = next / raw;
                for (offset, flow) in transfers.into_iter().enumerate() {
                    let transfer = flow * fraction;
                    applied += transfer;
                    for discharge in &mut q[first_segment_face + offset + 1..=reach.last] {
                        *discharge -= transfer;
                    }
                }
            }
            state = profile.state;
        }
        Err(Refusal::unsupported(
            "ic.lateral_convergence",
            "steady lateral pool exchange exceeded the qualified small-flow iteration",
            "P3",
        ))
    }
}

fn mixed_flow_startup(text: &str) -> Result<bool, Refusal> {
    let mut lines = text.lines();
    let card = "Mixed Flow - Acceleration term reduction based on Froude number";
    if lines.by_ref().all(|line| line.trim() != card) {
        return Ok(false);
    }
    match lines.next().and_then(|line| line.split_whitespace().next()) {
        Some("T") => Ok(true),
        Some("F") => Ok(false),
        _ => Err(Refusal::invalid("malformed mixed-flow sidecar record")),
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_lateral_profile(
    steady: &crate::steady::SteadyModel,
    net: &crate::network::Network,
    q: &mut [f32],
    bounds: &[crate::steady::ic::IcBoundary],
    ratings: &[crate::steady::ic::IcRating],
    mixed: bool,
    weir: &crate::lateral_weir::LateralWeir,
    pool_stage: Option<f32>,
) -> Result<(crate::steady::ic::IcProfile, f32), Refusal> {
    let (source, receiving) = weir.steady_reach_nodes();
    let source_reach = net
        .reaches
        .iter()
        .find(|r| (r.first..=r.last).contains(&source))
        .ok_or_else(|| Refusal::invalid("steady lateral source is outside the network"))?;
    let end = source_reach.last + 1;
    let receiving = receiving
        .map(|node| {
            net.reaches
                .iter()
                .find(|r| (r.first..r.last).contains(&node))
                .map(|r| node + 1..=r.last)
                .ok_or_else(|| Refusal::invalid("steady lateral receiver is outside the network"))
        })
        .transpose()?;
    let base = q.to_vec();
    let mut state = crate::steady::SteadyState::default();
    // The two-reach profile carries the critical-depth seed in traversal order.
    let mut boundary_critical = if receiving.is_some() {
        Vec::new()
    } else {
        vec![None; net.nodes]
    };
    let mut applied = 0.0;
    for trial in 0..3 {
        let profile = crate::steady::ic::compute_pass(
            &steady.ctx,
            &steady.geom,
            &steady.xs,
            net,
            q,
            bounds,
            ratings,
            mixed,
            state,
            &mut boundary_critical,
            &Default::default(),
            &[],
        )?;
        let spill = weir.steady_flows(steady, q, &profile.z, pool_stage);
        let raw: f32 = spill.iter().map(|&(_, flow)| flow).sum();
        if raw > 0.0 && raw >= 0.01 * base[source_reach.first] {
            break;
        }
        // Half the raw spill is the tolerance in the small-exchange regime. The profile
        // computed with the last applied exchange is kept.
        if trial > 0 && (raw - applied).abs() <= 0.5 * raw.abs() {
            return Ok((profile, applied));
        }
        if trial == 0 && raw == 0.0 {
            boundary_critical.fill(None);
        }
        let next = if trial == 0 {
            0.3 * raw
        } else {
            (applied + raw) * 0.5
        };
        applied = 0.0;
        q.copy_from_slice(&base);
        if raw != 0.0 {
            let fraction = next / raw;
            for (i, flow) in spill {
                let spill = flow * fraction;
                applied += spill;
                // Each transfer applies along the remaining cross sections.
                for discharge in &mut q[i + 1..end] {
                    *discharge -= spill;
                }
            }
        }
        if let Some(receiver) = receiving.clone() {
            // The first receiving cross section still carries the upstream flow.
            for discharge in &mut q[receiver] {
                *discharge += applied;
            }
        }
        state = profile.state;
    }
    Err(Refusal::unsupported(
        "ic.lateral_convergence",
        "active lateral weir exceeds the qualified steady startup range",
        "P2",
    ))
}

#[cfg(test)]
mod tests {
    use super::{UNSET_FLOW, fill_start_flows};
    use crate::network::{EndKind, Network, Reach};

    /// Sections 0-1 below a junction that sections 2-4 and 5-6 feed. The lower reach comes first.
    fn confluence() -> Network {
        let reach = |first, last, upstream| Reach {
            first,
            last,
            upstream,
            downstream: EndKind::External,
        };
        let junction = EndKind::FlowContinuity {
            nodes: vec![4, 6, 0],
            signs: vec![1.0, 1.0, -1.0],
        };
        Network {
            nodes: 7,
            reaches: vec![
                reach(0, 1, junction),
                reach(2, 4, EndKind::External),
                reach(5, 6, EndKind::External),
            ],
            upstream_mesh: false,
            downstream_mesh: false,
            mesh_end_stage: None,
            mesh_pools: false,
            row_z: (1..=7).map(|i| 2 * i).collect(),
            nrow: 14,
            storage_attachments: Vec::new(),
        }
    }

    #[test]
    fn warmup_defers_lateral_exchange_independently_of_the_profile_source() {
        use super::{IcSource, InitialState};
        for source in [IcSource::Computed, IcSource::NativeOracle] {
            let start = InitialState {
                z: vec![4.0; 3],
                q: vec![20.0, 26.0, 22.0],
                source,
                flows_match_oracle: None,
            };
            assert_eq!(start.warmup_exchange(0, true), 0.0);
            assert_eq!(start.warmup_exchange(1, true), 0.0);
            assert_eq!(start.warmup_exchange(0, false), -6.0);
            assert_eq!(start.warmup_exchange(1, false), 4.0);
        }
    }

    fn head(node: usize) -> Option<f32> {
        match node {
            2 => Some(100.0),
            5 => Some(40.0),
            _ => None,
        }
    }

    #[test]
    fn a_reach_below_a_junction_starts_with_the_flow_that_reaches_it() {
        // Side inflow into the segments below sections 0, 2 and 3.
        let side = [1.0, 0.0, 10.0, 5.0, 0.0, 0.0, 0.0];
        let mut q = [UNSET_FLOW; 7];
        fill_start_flows(&confluence(), &side, &mut q, head).unwrap();
        assert_eq!(q, [155.0, 156.0, 100.0, 110.0, 115.0, 40.0, 40.0]);
    }

    #[test]
    fn entered_flows_stay_and_a_head_without_a_hydrograph_is_named() {
        let mut q = [UNSET_FLOW; 7];
        q[5..].fill(60.0);
        fill_start_flows(&confluence(), &[0.0; 7], &mut q, head).unwrap();
        assert_eq!(q, [160.0, 160.0, 100.0, 100.0, 100.0, 60.0, 60.0]);
        let mut q = [UNSET_FLOW; 7];
        let missing = fill_start_flows(&confluence(), &[0.0; 7], &mut q, |_| None).unwrap_err();
        assert!(missing.detail.contains("node 3"), "{}", missing.detail);
    }

    #[test]
    fn reaches_in_a_loop_are_refused() {
        let mut net = confluence();
        net.reaches[1].upstream = EndKind::FlowContinuity {
            nodes: vec![1, 2],
            signs: vec![1.0, -1.0],
        };
        let mut q = [UNSET_FLOW; 7];
        assert!(fill_start_flows(&net, &[0.0; 7], &mut q, head).is_err());
    }
}
