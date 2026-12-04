//! River-crossing row assembly from preprocessor rating families.

use crate::Refusal;
use crate::assemble::{Assembler, Iterate, NodeQ};
use crate::htab::XsProps;
use crate::model::Model;
use crate::network::Network;
use crate::structure_rating::{RatingFamily, read_families, read_river_boundaries};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_linalg::hec_skyline::SkylineSystem;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize)]
pub(crate) struct Bridge {
    pub(crate) upstream: usize,
    pub(crate) downstream: usize,
    pub(crate) schematic_node: usize,
    pub(crate) label: String,
    pub(crate) kind: fast_unsteady_results::CrossingKind,
    #[serde(skip)]
    family: RatingFamily,
}

impl Bridge {
    pub(crate) fn read(bundle: &Bundle, net: &Network) -> Result<BTreeMap<usize, Self>, Refusal> {
        let connections = read_river_boundaries(bundle)?;
        let mut out = BTreeMap::new();
        if connections.is_empty() {
            return Ok(out);
        }
        let h = &bundle.h5;
        let types = h.i32_array("Geometry/GeomPreprocess/IBC_CON/IBCTYP")?.1;
        if types.iter().any(|&v| !matches!(v, 2 | 5))
            && !fast_unsteady_bundle::storage_connection::compound_river_storage_supported(h)?
        {
            return Err(Refusal::unsupported(
                "geometry.internal_boundary",
                "mixed river crossing and other structure types",
                "P2",
            ));
        }
        let ibc = h.i32_array("Geometry/GeomPreprocess/NODE2ICS/NODE2IBC")?.1;
        let nrc = h.i32_array("Geometry/GeomPreprocess/NODE2ICS/NODE2NRC")?.1;
        let rated = types.iter().filter(|&&kind| matches!(kind, 5 | 9)).count();
        if ibc.len() != nrc.len()
            || ibc.iter().filter(|&&v| v != 0).count() != types.len()
            || nrc.iter().filter(|&&v| v != 0).count() != rated
            || connections
                .iter()
                .any(|c| ibc.get(c.schematic_node) != Some(&(c.boundary_index as i32 + 1)))
        {
            return Err(Refusal::invalid("inconsistent river crossing lookups"));
        }
        let mut families = read_families(bundle)?;
        let nodes = bundle.h5.compound_strings(
            "Geometry/GeomPreprocess/Node Info/Node Attributes",
            &["River", "Reach", "Station", "Type"],
        )?;
        for c in connections {
            if !net
                .reaches
                .iter()
                .any(|r| r.first <= c.upstream && c.downstream <= r.last)
            {
                return Err(Refusal::unsupported(
                    "geometry.internal_boundary",
                    "bridge crosses a reach boundary",
                    "P2",
                ));
            }
            let family = families
                .remove(&c.family_number)
                .ok_or_else(|| Refusal::invalid(format!("missing family {}", c.family_number)))?;
            let info = nodes
                .get(c.schematic_node)
                .ok_or_else(|| Refusal::invalid("missing crossing node"))?;
            let kind = match info[3].as_str() {
                "Bridge" => fast_unsteady_results::CrossingKind::Bridge,
                "Culvert" => fast_unsteady_results::CrossingKind::Culvert,
                _ => {
                    return Err(Refusal::unsupported(
                        "geometry.internal_boundary",
                        &info[3],
                        "P2",
                    ));
                }
            };
            let bridge = Self {
                upstream: c.upstream,
                downstream: c.downstream,
                schematic_node: c.schematic_node,
                label: info[..3].join(" "),
                kind,
                family,
            };
            if out.insert(bridge.upstream, bridge).is_some() {
                return Err(Refusal::invalid("multiple structure rows for a section"));
            }
        }
        Ok(out)
    }

    pub(crate) fn initial_headwater(&self, flow: f32, tailwater: f32) -> Option<f32> {
        self.family.initial_headwater(flow, tailwater)
    }

    pub(crate) fn assemble(
        &self,
        m: &Model,
        state: &Assembler,
        it: &Iterate,
        slots: [u32; 8],
        sys: &mut SkylineSystem,
    ) -> bool {
        let i = self.upstream;
        let j = self.downstream;
        let q = [state.q[i], state.q[j]];
        let z = [state.z[i], state.z[j]];
        let Some((coefficients, rhs)) = self.momentum(m, state, q, z, it.theta) else {
            return false;
        };
        let row = m.net.col_z(i);
        let [qu, _, qd, _, mu, zu, md, zd] = slots.map(|x| x as usize);
        sys.a[qu] = -it.theta;
        sys.a[qd] = it.theta;
        sys.rhs[row - 1] = q[0] - q[1];
        for (slot, coef) in [mu, zu, md, zd].into_iter().zip(coefficients) {
            sys.a[slot] = coef;
        }
        sys.rhs[row] = rhs;
        true
    }

    fn momentum(
        &self,
        m: &Model,
        state: &Assembler,
        q: [f32; 2],
        z: [f32; 2],
        theta: f32,
    ) -> Option<([f32; 4], f32)> {
        let reverse = q[0] < 0.0;
        if reverse != (q[1] < 0.0) {
            return None;
        }
        let ([i, j], [qin, qout], [zu, zd]) = if reverse {
            (
                [self.downstream, self.upstream],
                [-q[1], -q[0]],
                [z[1], z[0]],
            )
        } else {
            ([self.upstream, self.downstream], q, z)
        };
        let length = m.len_ch[self.upstream];
        let gravity = m.params.gravity;
        // Native reads the free-flow curve and the momentum flux at the geometric upstream
        // section's |Q| and the submerged family at the downstream section's |Q|, in either
        // direction of flow.
        let (qu, qd) = if reverse {
            (qout.max(0.001), qin.max(0.001))
        } else {
            (qin.max(0.001), qout.max(0.001))
        };
        let (free, free_slope) = self.family.free_headwater(qu);
        let submerged = self.family.crossing_submerged_headwater(qd, zd, free);
        let Some(s) = submerged.filter(|s| s.elevation > free) else {
            return (!reverse).then_some(([free_slope, -1.0, 0.0, 0.0], zu - free));
        };
        if length <= 0.0 {
            return None;
        }
        let section = |i: usize, q| CrossingSection::new(&state.props[i], &state.node[i], q);
        let [u, d] = [section(i, qin), section(j, qout)];
        let inv = 1.0 / length;
        let weighted = theta * inv;
        let area = (u.area + d.area) * 0.5;
        let headloss = s.elevation - zd;
        let delta = zd - zu;
        let u_q = -(u.velocity * weighted * u.beta);
        let d_q = d.velocity * weighted * d.beta + weighted * gravity * area * s.flow_slope;
        let u_z = -(gravity * area * weighted)
            + 0.5 * gravity * delta * u.width * weighted
            + 0.5 * weighted * gravity * u.width * headloss;
        let d_z = gravity * area * weighted
            + 0.5 * gravity * delta * d.width * weighted
            + 0.5 * weighted * gravity * d.width * headloss
            + weighted * gravity * area * 0.5 * s.tailwater_slope;
        let rhs = -((d.velocity * d.beta * qu - u.velocity * u.beta * qu) * inv
            + gravity * area * delta * inv
            + gravity * area * headloss * inv);
        // Restore the fixed geometric column order and the reach's momentum orientation.
        Some(if reverse {
            ([d_q, -d_z, u_q, -u_z], -rhs)
        } else {
            ([u_q, u_z, d_q, d_z], rhs)
        })
    }
}

struct CrossingSection {
    area: f32,
    width: f32,
    velocity: f32,
    beta: f32,
}

impl CrossingSection {
    fn new(p: &XsProps, node: &NodeQ, q: f32) -> Self {
        if q >= 0.001 && node.k != 0.0 && p.a1 != 0.0 {
            // The crossing and regular segment use the same two-zone quantities in this regime.
            return Self {
                area: node.a,
                width: node.b,
                velocity: node.v.abs(),
                beta: node.beta,
            };
        }
        let q = q.max(0.001);
        let k = p.k1 + p.k2;
        let f = if k == 0.0 { 1.0 } else { p.k1 / k };
        let area = p.a2 + p.a1;
        let ob = (1.0 - f) * q;
        let channel = f * q;
        let beta = if p.a1 == 0.0 {
            0.0
        } else {
            ((ob * ob) / p.a2 + (channel * channel) / p.a1) / ((q * q) / area)
        };
        Self {
            area,
            width: p.b1 + p.b2,
            velocity: q / area,
            beta,
        }
    }
}
