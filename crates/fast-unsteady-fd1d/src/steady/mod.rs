//! HEC-RAS 7.0.2 steady standard step on exact cross-section geometry, shared by the computed
//! initial conditions ([`ic`]) and the energy-option junction rows ([`junction`]).
//!
//! Our own code: the initial-condition backwater sweep, standard step, cross-section hydraulic
//! properties, critical and normal depth and the energy junction rules are each stated as an
//! assumption and checked against HEC-RAS results; the float32 operation order of every
//! expression is fixed by those checks.
//!
//! Evidence: from the pre-solve bundle alone,
//! - every cross section's area, wetted perimeter, conveyance, alpha, velocity head, energy and
//!   top width at the native initial stage equal the native steady output (`<project>.ic.o##`)
//!   bit for bit on JunctionHydraulics p04 and 3ReachUnsteady p02;
//! - the computed initial stages equal native `Starting Differences WSE` row 0 bit for bit on
//!   both plans, and on the JunctionHydraulics friction-method variants 1, 3 and 4;
//! - the standard-step iteration counts equal the native ones at every cross section.
//!
//! Scope includes subcritical profiles, mixed profiles through splits and confluences, levees, temporary
//! and permanent ineffective-flow areas and rectangular obstruction blocks. Starting conditions
//! include normal depth, known stage, rating curves, and split and confluence junctions.

// The native NaN semantics of `!(a < b)` style tests are kept deliberately.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod critical;
pub mod hydpar;
pub mod ic;
pub mod junction;
mod levee;
mod obstruction;
pub mod step;
pub mod xgeom;

pub use hydpar::{Hyd, XsSteady};
pub use step::{SteadyCtx, SteadyState, StepOpts};
pub use xgeom::XGeometry;

use crate::Refusal;
use crate::network::{EndKind, Network};
use crate::params::{FrictionMethod, Params};
use junction::EnergyJunction;

/// Height of the encroachment walls above a section's highest ground point: above any stage a
/// solve reaches, so the blocked area stays blocked.
const ENCROACHMENT_WALL: f32 = 1000.0;

/// Everything the steady routines need, read once with the model.
#[derive(Debug, Clone)]
pub struct SteadyModel {
    pub geom: XGeometry,
    pub xs: Vec<XsSteady>,
    pub ctx: SteadyCtx,
    /// Whether a finite-difference lateral weir takes the repeated lateral-profile pass.
    pub(crate) lateral: bool,
    /// Split junctions with the `Unsteady Energy` option.
    pub energy: Vec<EnergyJunction>,
    pub(crate) confluences: Vec<junction::EnergyConfluence>,
}

impl SteadyModel {
    /// Reads the execution sidecar and checks it against the network (`stations` are the
    /// cross-section river stations in node order).
    pub fn build(
        x_path: &std::path::Path,
        net: &Network,
        stations: &[String],
        p: &Params,
    ) -> Result<Self, Refusal> {
        Self::from_geometry(
            XGeometry::read(x_path)?,
            net,
            stations,
            p.gravity,
            p.friction,
            false,
        )
    }

    pub(crate) fn build_placeholder(
        x_path: &std::path::Path,
        net: &Network,
        stations: &[String],
        p: &Params,
        allow_zero_pilot: bool,
    ) -> Result<Self, Refusal> {
        Self::from_geometry(
            XGeometry::read_placeholder(x_path, allow_zero_pilot)?,
            net,
            stations,
            p.gravity,
            p.friction,
            false,
        )
    }

    pub(crate) fn build_structures(
        x_path: &std::path::Path,
        net: &Network,
        stations: &[String],
        p: &Params,
        crossings: bool,
        lateral: bool,
    ) -> Result<Self, Refusal> {
        Self::from_geometry(
            XGeometry::read_structures(x_path, crossings, lateral)?,
            net,
            stations,
            p.gravity,
            p.friction,
            lateral,
        )
    }

    /// Builds the steady model from plan hydraulic settings alone, for engines that do not
    /// read the finite-difference unsteady parameters (the finite-volume startup profile).
    pub(crate) fn build_for_startup(
        x_path: &std::path::Path,
        net: &Network,
        stations: &[String],
        gravity: f32,
        friction: FrictionMethod,
        crossings: bool,
        lateral: bool,
    ) -> Result<Self, Refusal> {
        Self::from_geometry(
            XGeometry::read_structures(x_path, crossings, lateral)?,
            net,
            stations,
            gravity,
            friction,
            lateral,
        )
    }

    /// Blocks the ground outside each cross section's encroachment stations (`[left, right]` per
    /// node, in node order), as a blocked obstruction whose top is above the whole section, and
    /// rebuilds the steady sections from it. The transient solve reads the encroached property
    /// tables; the steady initial profile integrates the section geometry, so it takes the same
    /// stations here.
    pub(crate) fn encroach(&mut self, stations: &[[f32; 2]]) -> Result<(), Refusal> {
        if stations.len() != self.geom.nodes.len() {
            return Err(Refusal::invalid(format!(
                "{} encroachment station pairs for {} cross sections",
                stations.len(),
                self.geom.nodes.len()
            )));
        }
        for (k, &[left, right]) in stations.iter().enumerate() {
            let node = &mut self.geom.nodes[k];
            if !left.is_finite() || !right.is_finite() || left >= right {
                return Err(Refusal::invalid(format!(
                    "node {}: encroachment stations {left} and {right}",
                    node.station
                )));
            }
            let (Some(&first), Some(&last)) = (node.x.first(), node.x.last()) else {
                return Err(Refusal::invalid("cross section without stations"));
            };
            let top = node.y.iter().copied().fold(f32::NEG_INFINITY, f32::max) + ENCROACHMENT_WALL;
            if first < left {
                obstruction::apply(&mut node.x, &mut node.y, [first, left, top]);
            }
            if right < last {
                obstruction::apply(&mut node.x, &mut node.y, [right, last, top]);
            }
            self.xs[k] = XsSteady::new(node);
        }
        for junction in &mut self.energy {
            for x in &mut junction.up_xs {
                let len = x.len;
                *x = self.xs[junction.up].clone();
                x.len = len;
            }
        }
        Ok(())
    }

    fn from_geometry(
        geom: XGeometry,
        net: &Network,
        stations: &[String],
        gravity: f32,
        friction: FrictionMethod,
        lateral: bool,
    ) -> Result<Self, Refusal> {
        if geom.nodes.len() != net.nodes || stations.len() != net.nodes {
            return Err(Refusal::invalid(format!(
                "execution sidecar has {} cross sections, the network {}",
                geom.nodes.len(),
                net.nodes
            )));
        }
        for (n, s) in geom.nodes.iter().zip(stations) {
            if n.station.trim() != s.trim() {
                return Err(Refusal::invalid(format!(
                    "execution sidecar node {:?} where the geometry has {:?}",
                    n.station, s
                )));
            }
        }
        let xs: Vec<XsSteady> = geom.nodes.iter().map(XsSteady::new).collect();
        let ctx = SteadyCtx {
            g: gravity,
            tol: 0.01,
            max_iter: 20,
            friction: friction as u8,
        };
        let mut energy = Vec::new();
        let mut confluences = Vec::new();
        for j in geom.junctions.iter().filter(|j| j.energy) {
            if j.up.len() >= 2 && j.down.len() == 1 {
                confluences.push(junction::EnergyConfluence::read(j, net, &xs)?);
                continue;
            }
            if j.up.len() != 1 || j.down.len() < 2 {
                return Err(Refusal::unsupported(
                    "network.energy_junction",
                    "energy-option junction without a single split or merge",
                    "P2",
                ));
            }
            let reach = |r: usize| {
                net.reaches
                    .get(r.wrapping_sub(1))
                    .ok_or_else(|| Refusal::invalid(format!("junction reach {r}")))
            };
            let up = reach(j.up[0])?.last;
            let mut branches = Vec::new();
            let mut up_xs = Vec::new();
            for (k, &d) in j.down.iter().enumerate() {
                let rd = reach(d)?;
                if rd.upstream != (EndKind::StageEquality { partner: up }) {
                    return Err(Refusal::unsupported(
                        "network.energy_junction",
                        "energy junction branch without a stage tie to the incoming reach",
                        "P2",
                    ));
                }
                let len = j.lengths[k];
                branches.push((rd.first, len));
                let mut x = xs[up].clone();
                x.len = [len, len, len];
                up_xs.push(x);
            }
            energy.push(EnergyJunction {
                up,
                branches,
                up_xs,
            });
        }
        Ok(Self {
            geom,
            xs,
            ctx,
            lateral,
            energy,
            confluences,
        })
    }
}
