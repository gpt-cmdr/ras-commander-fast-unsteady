//! Broad-crested weirs and tabulated culverts coupling 1D level pools.

use crate::{
    Refusal,
    lateral_culvert::StartupBox,
    storage::Pool,
    structure_rating::{RatingFamily, read_family, read_pool_family},
};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_linalg::hec_skyline::SkylineProfile;

mod flap;
mod submerged;

const ATTR: &str = "Geometry/Structures/Attributes";
const INFO: &str = "Geometry/Structures/Table Info";

#[derive(Debug, Clone)]
struct Curve {
    /// Discharge, elevation and slope of the interval ending at this point.
    points: Vec<[f32; 3]>,
    submerged: Option<submerged::Family>,
}

impl Curve {
    fn read(h: &H5, name: &str) -> Result<Self, Refusal> {
        let key = format!("Geometry/Structures/Property Tables/{name}");
        let (shape, bounds) = h.i32_array(&format!("{key}/Info"))?;
        let (value_shape, values) = h.f32_array(&format!("{key}/Values"))?;
        if !matches!(shape.as_slice(), [n, 2] if *n > 0)
            || !matches!(value_shape.as_slice(), [_, 2])
            || bounds[0] != 0
            || bounds[1] < 2
        {
            return Err(Refusal::invalid(format!(
                "invalid pool weir curve {name:?}"
            )));
        }
        let rows = values.as_chunks::<2>().0;
        let points = rows.get(..bounds[1] as usize).ok_or_else(|| {
            Refusal::invalid(format!("pool weir curve {name:?} exceeds its value table"))
        })?;
        if points.iter().flatten().any(|v| !v.is_finite())
            || points
                .windows(2)
                .any(|w| w[0][1] >= w[1][1] || w[0][0] > w[1][0])
        {
            return Err(Refusal::invalid(format!(
                "nonmonotone pool weir curve {name:?}"
            )));
        }
        let mut intervals = Vec::with_capacity(points.len());
        intervals.push([points[0][0], points[0][1], 0.0]);
        for pair in points.windows(2) {
            let [[q0, z0], [q1, z1]] = [pair[0], pair[1]];
            intervals.push([q1, z1, (q1 - q0) / (z1 - z0)]);
        }
        let submerged = submerged::Family::read(&bounds.as_chunks::<2>().0[1..], rows);
        Ok(Self {
            points: intervals,
            submerged,
        })
    }

    /// Native free-flow curve computes the slope before applying the stage offset.
    fn discharge(&self, stage: f32) -> Option<(f32, f32)> {
        if stage < self.points[0][1] || stage > self.points[self.points.len() - 1][1] {
            return None;
        }
        let hi = self.points.partition_point(|p| p[1] < stage).max(1);
        let [[q0, z0, _], [_, _, d]] = [self.points[hi - 1], self.points[hi]];
        Some((d * (stage - z0) + q0, d))
    }
}

/// Linear routing between two pools: each hour the fraction `rate` of the water that the
/// receiving pool would take up between the two levels moves to it, with every level counted
/// from `elevation` up. The flow enters the two pool rows without slopes: on BaldEagleDamBrk p04
/// HEC-RAS 7.0.2 raises the receiving pool by the assembled flow alone at each step's first
/// iteration, and only further iterations follow the rising head.
#[derive(Debug, Clone)]
struct LinearRouting {
    /// Per hour, for flow from the geometry's upstream pool and for flow back to it.
    rates: [f32; 2],
    elevation: f32,
    pools: [Pool; 2],
}

impl LinearRouting {
    fn transfer(&self, stage: [f32; 2]) -> PoolTransfer {
        let reverse = stage[1] > stage[0];
        let (source, receiver) = if reverse { (1, 0) } else { (0, 1) };
        let (high, low) = (stage[source], stage[receiver]);
        if high <= self.elevation {
            return PoolTransfer::linear(0.0);
        }
        let pool = &self.pools[receiver];
        let floor = low.max(self.elevation);
        // The volumes are in acre-feet and the rates per hour.
        let scale = self.rates[source] * 43560.0 / 3600.0;
        let q = scale * (pool.volume_at(high) - pool.volume_at(floor));
        PoolTransfer::linear(if reverse { -q } else { q })
    }
}

#[derive(Debug, Clone)]
enum Hydraulic {
    Linear(Box<LinearRouting>),
    Weir(Curve),
    DryGated(PrescribedGate),
    Flap(flap::FlapCulvert),
    Rated {
        family: RatingFamily,
        group: String,
        startup: f32,
        reversible: bool,
        reverse_invert: f32,
        dry_crest_only: bool,
    },
}

pub(crate) struct PoolTransfer {
    pub(crate) discharge: f32,
    pub(crate) slopes: [f32; 2],
    /// Geometric weir, culvert subtotal and individual culvert output.
    pub(crate) components: Option<[f32; 3]>,
}

impl PoolTransfer {
    fn rated(discharge: f32, slopes: [f32; 2]) -> Self {
        Self {
            discharge,
            slopes,
            components: None,
        }
    }

    /// The whole transfer of a linear-routing connection is reported as its weir flow.
    fn linear(discharge: f32) -> Self {
        Self {
            discharge,
            slopes: [0.0; 2],
            components: Some([discharge, 0.0, 0.0]),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Weir {
    /// Row of the structure table.
    pub(crate) structure: usize,
    pub(crate) name: String,
    pub(crate) pools: [usize; 2],
    pub(crate) rows: [usize; 2],
    pub(crate) slots: [[usize; 2]; 2],
    crest: f32,
    width: f32,
    coefficient: f32,
    hydraulic: Hydraulic,
    stability: f32,
    /// The plan's 1D-2D weir submergence decay exponent, which raises the submergence factor.
    submergence_exponent: f32,
}

#[derive(Debug, Clone)]
pub(crate) struct PrescribedGate {
    pub(crate) name: String,
    pub(crate) schematic_node: usize,
    pub(crate) schedule: crate::structure_gate::GateSchedule,
    invert: f32,
}

impl Weir {
    pub(crate) fn direct_flow(&self, stage: [f32; 2]) -> f32 {
        if self.gate().is_some() {
            return 0.0;
        }
        if let Hydraulic::Linear(routing) = &self.hydraulic {
            return routing.transfer(stage).discharge;
        }
        let h = stage[0].max(stage[1]) - self.crest;
        let mut q = (self.coefficient * self.width) * crate::libm::powf(h.max(0.0), 1.5);
        if h > 0.0 {
            let ratio = ((stage[0].min(stage[1]) - self.crest) / h).clamp(0.0, 1.0);
            q *= self.submergence(ratio);
        }
        if stage[0] >= stage[1] { q } else { -q }
    }

    /// The submergence factor of the crest at a stage ratio, raised to the plan's decay exponent.
    fn submergence(&self, ratio: f32) -> f32 {
        let factor = crate::weir_submergence::broad_crest_factor(ratio);
        if self.submergence_exponent == 1.0 {
            factor
        } else {
            crate::libm::powf(factor, self.submergence_exponent)
        }
    }

    pub(crate) fn culvert_output(&self) -> Option<(&str, f32)> {
        match &self.hydraulic {
            Hydraulic::Flap(culvert) => Some((culvert.name(), culvert.initial)),
            Hydraulic::Rated { group, startup, .. } => Some((group, *startup)),
            Hydraulic::Linear(_) | Hydraulic::Weir(_) | Hydraulic::DryGated(_) => None,
        }
    }

    pub(crate) fn gate(&self) -> Option<&PrescribedGate> {
        match &self.hydraulic {
            Hydraulic::DryGated(gate) => Some(gate),
            _ => None,
        }
    }

    /// Whether the pools' connection columns hold this connection's flow.
    pub(crate) fn is_direct(&self) -> bool {
        matches!(self.hydraulic, Hydraulic::Flap(_) | Hydraulic::Linear(_))
    }

    /// Whether the upstream pool's column keeps the sign of a reverse flow.
    pub(crate) fn reports_reverse_flow(&self) -> bool {
        matches!(self.hydraulic, Hydraulic::Linear(_))
    }

    pub(crate) fn flow(&self, stage: [f32; 2]) -> Result<PoolTransfer, Refusal> {
        let curve = match &self.hydraulic {
            Hydraulic::Weir(curve) => curve,
            Hydraulic::Linear(routing) => return Ok(routing.transfer(stage)),
            Hydraulic::Flap(culvert) => return Ok(culvert.transfer(self, stage)),
            Hydraulic::Rated {
                family,
                reversible,
                reverse_invert,
                dry_crest_only,
                ..
            } => {
                let reverse = stage[1] > stage[0];
                let [headwater, tailwater] = if reverse { [stage[1], stage[0]] } else { stage };
                if *dry_crest_only && headwater > self.crest {
                    return Err(Refusal::unsupported(
                        "structure.storage_culvert_rating",
                        format!(
                            "compound pool connection {:?} overtops its crest",
                            self.name
                        ),
                        "P2",
                    ));
                }
                if reverse && !*reversible && headwater < *reverse_invert && headwater < self.crest
                {
                    return Ok(PoolTransfer::rated(-0.0, [0.0; 2]));
                }
                let (q, [dh, dt]) = (!reverse || *reversible)
                    .then(|| family.pool_discharge(headwater, tailwater))
                    .flatten()
                    .ok_or_else(|| {
                        Refusal::unsupported(
                            "structure.storage_culvert_rating",
                            format!(
                                "pool connection {:?} left its supported rating range",
                                self.name
                            ),
                            "P2",
                        )
                    })?;
                return Ok(if reverse {
                    PoolTransfer::rated(-q, [-dt, -dh])
                } else {
                    PoolTransfer::rated(q, [dh, dt])
                });
            }
            Hydraulic::DryGated(gate) => {
                if stage[0].max(stage[1]) <= self.crest.min(gate.invert) {
                    return Ok(PoolTransfer::rated(0.0, [0.0; 2]));
                }
                return Err(Refusal::unsupported(
                    "structure.storage_gate_flow",
                    format!(
                        "gated pool connection {:?} became hydraulically active",
                        self.name
                    ),
                    "P2",
                ));
            }
        };
        let upper = usize::from(stage[1] > stage[0]);
        let head = stage[upper] - self.crest;
        if head <= 0.0 {
            return Ok(PoolTransfer::rated(0.0, [0.0; 2]));
        }
        let tail = stage[1 - upper] - self.crest;
        if tail / head >= 0.75 {
            let (q, derivative) = curve
                .submerged
                .as_ref()
                .and_then(|curves| curves.discharge(stage[upper], stage[1 - upper]))
                .ok_or_else(|| {
                    Refusal::unsupported(
                        "structure.weir_submergence",
                        format!(
                            "pool weir {:?} has no submerged curve for stages {stage:?}",
                            self.name
                        ),
                        "P2",
                    )
                })?;
            let [up, down] = derivative.map(|d| d * self.stability);
            return Ok(if stage[0] > stage[1] {
                PoolTransfer::rated(q, [up, down])
            } else {
                PoolTransfer::rated(-q, [-down, -up])
            });
        }
        let z = stage[upper];
        let (q, slope) = if z < curve.points[0][1] {
            let q = self.direct_flow(stage).abs();
            (q, (q * 1.5) / head.max(0.001))
        } else {
            curve.discharge(z).ok_or_else(|| {
                Refusal::unsupported(
                    "structure.weir_curve_range",
                    format!(
                        "pool weir {:?} stage {z} exceeds its free-flow curve",
                        self.name
                    ),
                    "P2",
                )
            })?
        };
        let s = slope * self.stability;
        Ok(if upper == 0 {
            PoolTransfer::rated(q, [s, 0.0])
        } else {
            PoolTransfer::rated(-q, [0.0, -s])
        })
    }
}

/// Weir and culvert connections between two pools. `network` lists the structure rows to read in
/// a HEC-RAS 6.6 structure network, where the rating table covers any crest and barrel; without
/// it every connection is read and held to the forms qualified on their own.
pub(crate) fn read(
    b: &Bundle,
    pools: &[Pool],
    skyline: &SkylineProfile,
    gravity: f32,
    gated_pair: bool,
    network: Option<&[usize]>,
) -> Result<Vec<Weir>, Refusal> {
    let h = &b.h5;
    let compound = fast_unsteady_bundle::storage_connection::compound_river_storage_supported(h)?;
    let schematic_nodes = if compound || network.is_some() {
        h.compound_number(ATTR, "SNN ID")?
    } else {
        Vec::new()
    };
    let meta = h.compound_strings(ATTR, &["Type", "Connection", "US SA/2D", "DS SA/2D"])?;
    let culverts = h.compound_number(ATTR, "Culvert Groups")?;
    let flaps = h.compound_number(ATTR, "Culverts Flap Gates")?;
    let coef = h.compound_f32(ATTR, "Weir Coef")?;
    let start = h.compound_number(INFO, "Centerline Profile (Index)")?;
    let count = h.compound_number(INFO, "Centerline Profile (Count)")?;
    let (shape, raw) = h.f32_array("Geometry/Structures/Profile Data")?;
    if !matches!(shape.as_slice(), [_, 2])
        || [
            culverts.len(),
            flaps.len(),
            coef.len(),
            start.len(),
            count.len(),
        ]
        .iter()
        .any(|&n| n != meta.len())
    {
        return Err(Refusal::invalid("inconsistent pool weir profile arrays"));
    }
    let profile = raw.as_chunks::<2>().0;
    let stable = b
        .summary
        .plan_parameters
        .get("1D-2D IS Stablity Factor")
        .and_then(|v| v.as_f64())
        .filter(|&v| v.is_finite() && v > 0.0)
        .unwrap_or(1.0) as f32;
    let submergence_exponent = b
        .summary
        .plan_parameters
        .get("1D-2D Weir Flow Submergence Decay Exponent")
        .and_then(|v| v.as_f64())
        .filter(|&v| v.is_finite() && v > 0.0)
        .unwrap_or(1.0) as f32;
    let mut weirs = Vec::with_capacity(meta.len());
    for (i, m) in meta.into_iter().enumerate() {
        let [kind, name, up, down]: [String; 4] = m
            .try_into()
            .map_err(|_| Refusal::invalid("missing pool weir fields"))?;
        if kind != "Connection" || network.is_some_and(|rows| !rows.contains(&i)) {
            continue;
        }
        let find_pool = |n: &str| -> Result<usize, Refusal> {
            pools
                .iter()
                .position(|p| p.name == n && p.row.is_some())
                .ok_or_else(|| {
                    Refusal::invalid(format!("weir {name:?} endpoint {n:?} lacks a pool row"))
                })
        };
        let ends = [find_pool(&up)?, find_pool(&down)?];
        if ends[0] == ends[1] {
            return Err(Refusal::invalid(format!(
                "weir {name:?} connects a pool to itself"
            )));
        }
        let at = start[i] as usize;
        let n = count[i] as usize;
        let p = profile
            .get(at..at.saturating_add(n))
            .filter(|v| v.len() >= 2)
            .ok_or_else(|| Refusal::invalid(format!("invalid crest profile for weir {name:?}")))?;
        let width = p[p.len() - 1][0] - p[0][0];
        // The rating table of a culvert connection holds the flow over its crest too.
        let open = network.is_some() && culverts[i] != 0.0 && flaps[i] == 0.0;
        let direct = open && solved_directly(h, node_number(schematic_nodes[i], &name)?)?;
        let rated = open && !direct;
        let crest = p.iter().map(|row| row[1]).fold(p[0][1], f32::min);
        if p.iter()
            .any(|[x, z]| !x.is_finite() || !z.is_finite() || (*z != crest && !rated))
            || !crest.is_finite()
            || !width.is_finite()
            || width <= 0.0
            || !coef[i].is_finite()
            || coef[i] <= 0.0
        {
            return Err(Refusal::unsupported(
                "structure.weir_crest",
                format!("pool weir {name:?} requires a level broad crest"),
                "P2",
            ));
        }
        let hydraulic = if gated_pair {
            Hydraulic::DryGated(read_prescribed_gate(b, i)?)
        } else if culverts[i] == 0.0 {
            Hydraulic::Weir(Curve::read(h, &name)?)
        } else if direct {
            let initial = ends.map(|i| pools[i].initial);
            Hydraulic::Flap(flap::FlapCulvert::open(h, i, gravity, initial)?)
        } else if rated {
            let family =
                read_pool_family(h, &name, node_number(schematic_nodes[i], &name)?, ends[0])?;
            let mut rating = Hydraulic::Rated {
                startup: 0.0,
                reverse_invert: 0.0,
                dry_crest_only: false,
                group: culvert_group_name(h, i)?,
                reversible: true,
                family,
            };
            let initial = ends.map(|i| pools[i].initial);
            let [high, low] = [initial[0].max(initial[1]), initial[0].min(initial[1])];
            if let Hydraulic::Rated {
                family, startup, ..
            } = &mut rating
                && let Some((q, _)) = family.pool_discharge(high, low)
            {
                *startup = if initial[1] > initial[0] { -q } else { q };
            }
            rating
        } else {
            let barrel = StartupBox::read(h, i, gravity)?;
            let initial = ends.map(|i| pools[i].initial);
            let reversible = barrel.level_invert();
            if (initial[0] < initial[1] && (!reversible || initial[1] > crest))
                || (compound && initial[0].max(initial[1]) > crest)
            {
                return Err(Refusal::unsupported(
                    "structure.storage_culvert_start",
                    format!(
                        "rated pool connection {name:?} starts outside the qualified rating configuration"
                    ),
                    "P2",
                ));
            }
            if flaps[i] != 0.0 {
                if !reversible {
                    return Err(Refusal::unsupported(
                        "structure.storage_culvert_flap",
                        format!("flapped pool connection {name:?} requires a level invert"),
                        "P2",
                    ));
                }
                Hydraulic::Flap(flap::FlapCulvert::new(barrel, flaps[i] == 2.0, initial))
            } else {
                let family = if compound {
                    read_pool_family(h, &name, node_number(schematic_nodes[i], &name)?, ends[0])?
                } else {
                    read_family(h, &name)?
                };
                Hydraulic::Rated {
                    family,
                    startup: barrel.flow(initial),
                    reverse_invert: barrel.inverts()[1],
                    dry_crest_only: compound,
                    group: barrel.name,
                    reversible,
                }
            }
        };
        let rows = ends.map(|i| pools[i].row.unwrap());
        let slots = matrix_slots(skyline, &name, rows)?;
        let weir = Weir {
            structure: i,
            name,
            pools: ends,
            rows,
            slots,
            crest,
            width,
            coefficient: coef[i],
            hydraulic,
            stability: stable,
            submergence_exponent,
        };
        if gated_pair {
            weir.flow(ends.map(|i| pools[i].initial))?;
        }
        weirs.push(weir);
    }
    Ok(weirs)
}

/// Whether HEC-RAS solves the connection at a one-based schematic node at every step, without a
/// rating table: internal boundary type 8, where a rated connection has type 9.
fn solved_directly(h: &H5, schematic_node: i32) -> Result<bool, Refusal> {
    const IBC: &str = "Geometry/GeomPreprocess/IBC_CON";
    let nodes = h.i32_array(&format!("{IBC}/snet_node_pt"))?.1;
    let types = h.i32_array(&format!("{IBC}/IBCTYP"))?.1;
    Ok(nodes
        .iter()
        .zip(types)
        .any(|(&node, kind)| node == schematic_node && kind == 8))
}

/// The one-based schematic node of connection `name`, as the lookup tables store it.
fn node_number(value: f64, name: &str) -> Result<i32, Refusal> {
    let node = value as i32;
    if f64::from(node) != value {
        return Err(Refusal::invalid(format!(
            "invalid schematic node for pool connection {name:?}"
        )));
    }
    Ok(node)
}

/// The name of the one culvert group of connection row `structure`.
fn culvert_group_name(h: &H5, structure: usize) -> Result<String, Refusal> {
    const GROUPS: &str = "Geometry/Structures/Culvert Groups/Attributes";
    let owners = h.compound_number(GROUPS, "Structure ID")?;
    let names = h.compound_strings(GROUPS, &["Name"])?;
    let mut found = owners
        .iter()
        .zip(names)
        .filter(|(owner, _)| **owner == structure as f64);
    match (found.next(), found.next()) {
        (Some((_, name)), None) => Ok(name[0].clone()),
        _ => Err(Refusal::unsupported(
            "structure.storage_culvert_groups",
            "a rated pool connection needs one culvert group",
            "P2",
        )),
    }
}

fn matrix_slots(
    skyline: &SkylineProfile,
    name: &str,
    rows: [usize; 2],
) -> Result<[[usize; 2]; 2], Refusal> {
    let mut slots = [[0; 2]; 2];
    for (i, &row) in rows.iter().enumerate() {
        for (j, &col) in rows.iter().enumerate() {
            slots[i][j] = skyline.index(row, col).ok_or_else(|| {
                Refusal::invalid(format!(
                    "weir {name:?} has no skyline slot at ({row}, {col})"
                ))
            })?;
        }
    }
    Ok(slots)
}

/// The storage areas at the two ends of the linear-routing connection in structure row `id`.
pub(crate) fn link_pools(h: &H5, id: usize) -> Result<[usize; 2], Refusal> {
    let names = h.compound_strings("Geometry/Storage Areas/Attributes", &["Name"])?;
    let ends = h.compound_strings(ATTR, &["US SA/2D", "DS SA/2D"])?;
    let find = |end: &String| {
        names
            .iter()
            .position(|name| name[0] == *end)
            .ok_or_else(|| Refusal::invalid(format!("linear routing to unknown pool {end:?}")))
    };
    let [up, down] = ends
        .get(id)
        .map(Vec::as_slice)
        .ok_or_else(|| Refusal::invalid("missing linear routing connection"))?
    else {
        return Err(Refusal::invalid("missing linear routing ends"));
    };
    Ok([find(up)?, find(down)?])
}

/// The linear-routing connections in the structure rows `links`.
pub(crate) fn read_links(
    b: &Bundle,
    pools: &[Pool],
    skyline: &SkylineProfile,
    links: &[usize],
) -> Result<Vec<Weir>, Refusal> {
    if links.is_empty() {
        return Ok(Vec::new());
    }
    let h = &b.h5;
    let names = h.compound_strings(ATTR, &["Connection"])?;
    let [forward, back, elevation] = [
        "Linear Routing Positive Coef",
        "Linear Routing Negative Coef",
        "Linear Routing Elevation",
    ]
    .map(|field| h.compound_f32(ATTR, field));
    let (forward, back, elevation) = (forward?, back?, elevation?);
    links
        .iter()
        .map(|&id| {
            let name = names[id][0].clone();
            let ends = link_pools(h, id)?;
            let rows = match ends.map(|i| pools[i].row) {
                [Some(up), Some(down)] if ends[0] != ends[1] => [up, down],
                _ => {
                    return Err(Refusal::invalid(format!(
                        "linear routing connection {name:?} needs two coupled pools"
                    )));
                }
            };
            let rates = [forward[id], back[id]];
            if rates.iter().any(|rate| !rate.is_finite() || *rate < 0.0)
                || !elevation[id].is_finite()
            {
                return Err(Refusal::unsupported(
                    "structure.linear_routing",
                    format!("connection {name:?} needs finite rates and an elevation"),
                    "P2",
                ));
            }
            Ok(Weir {
                structure: id,
                pools: ends,
                rows,
                slots: matrix_slots(skyline, &name, rows)?,
                name,
                crest: elevation[id],
                width: 0.0,
                coefficient: 0.0,
                hydraulic: Hydraulic::Linear(Box::new(LinearRouting {
                    rates,
                    elevation: elevation[id],
                    pools: ends.map(|i| pools[i].clone()),
                })),
                stability: 1.0,
                submergence_exponent: 1.0,
            })
        })
        .collect()
}

fn read_prescribed_gate(b: &Bundle, index: usize) -> Result<PrescribedGate, Refusal> {
    const GATES: &str = "Geometry/Structures/Gate Groups/Attributes";
    const IBC: &str = "Geometry/GeomPreprocess/IBC_CON";
    let h = &b.h5;
    let invalid = || Refusal::invalid("inconsistent prescribed pool gate geometry");
    let owners = h.compound_number(GATES, "Structure ID")?;
    let mut at_connection = owners
        .iter()
        .enumerate()
        .filter_map(|(i, &value)| (value == index as f64).then_some(i));
    let gate = at_connection.next().ok_or_else(invalid)?;
    if at_connection.next().is_some() {
        return Err(invalid());
    }
    let names = h.compound_strings(GATES, &["Name"])?;
    let name = names[gate][0].clone();
    let invert = h.compound_f32(GATES, "Invert")?[gate];
    let height = h.compound_f32(GATES, "Height")?[gate];
    let nodes = h.i32_array(&format!("{IBC}/snet_node_pt"))?.1;
    let [node, _] = nodes.as_slice() else {
        return Err(invalid());
    };
    if h.compound_number(ATTR, "SNN ID")?[index] != f64::from(*node)
        || h.compound_number(GATES, "Method")?[gate] != 0.0
        || !invert.is_finite()
        || !height.is_finite()
        || height <= 0.0
        || *node <= 0
    {
        return Err(invalid());
    }
    let text = std::fs::read_to_string(&b.summary.boundary_sidecar.path)
        .map_err(|error| Refusal::invalid(format!("boundary sidecar: {error}")))?;
    let schedule = crate::structure_gate::read_prescribed_group(&text, *node as usize, &name)?;
    Ok(PrescribedGate {
        name,
        schematic_node: *node as usize - 1,
        schedule,
        invert,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream pool 100 acres from 500 ft, downstream pool 50 acres from 510 ft, threshold 520 ft.
    fn routing() -> LinearRouting {
        LinearRouting {
            rates: [0.1, 0.2],
            elevation: 520.0,
            pools: [Pool::level(100.0, 500.0), Pool::level(50.0, 510.0)],
        }
    }

    #[test]
    fn linear_routing_moves_the_receiving_volume_between_the_levels() {
        let flow = |stage| routing().transfer(stage);
        // Nothing moves until the higher pool passes the threshold.
        assert_eq!(flow([519.0, 512.0]).discharge, 0.0);
        // One acre-foot an hour is 12.1 cfs.
        let close = |a: f32, b: f32| assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} {b}");
        // Down: a tenth an hour of 50 acres over 530 to 525 ft.
        let down = flow([530.0, 525.0]);
        close(down.discharge, 0.1 * 250.0 * 12.1);
        assert_eq!(down.slopes, [0.0; 2]);
        assert_eq!(down.components, Some([down.discharge, 0.0, 0.0]));
        // A receiving pool under the threshold counts from the threshold.
        let free = flow([530.0, 512.0]);
        close(free.discharge, 0.1 * 500.0 * 12.1);
        // Back: the other rate, the other pool's area and a negative flow.
        let back = flow([525.0, 530.0]);
        close(back.discharge, -0.2 * 500.0 * 12.1);
        assert_eq!(back.slopes, [0.0; 2]);
    }

    /// A 100 ft crest at 110 ft over level pipes with their inverts at 100 ft.
    fn pipes(count: usize, submergence_exponent: f32) -> Weir {
        let group = crate::lateral_culvert::ConnectionCulvertGroup::level_pipes(count, 100.0);
        Weir {
            structure: 0,
            name: "Link".into(),
            pools: [0, 1],
            rows: [1, 2],
            slots: [[0; 2]; 2],
            crest: 110.0,
            width: 100.0,
            coefficient: 2.6,
            hydraulic: Hydraulic::Flap(flap::FlapCulvert::without_flap(group, [104.0, 103.0])),
            stability: 1.0,
            submergence_exponent,
        }
    }

    #[test]
    fn a_culvert_solved_at_every_step_passes_flow_both_ways_through_every_barrel() {
        let (one, three) = (pipes(1, 1.0), pipes(3, 1.0));
        let there = one.flow([104.0, 103.0]).unwrap().discharge;
        let back = one.flow([103.0, 104.0]).unwrap().discharge;
        assert!(there > 0.0);
        assert_eq!(back, -there);
        let all = three.flow([104.0, 103.0]).unwrap();
        assert_eq!(all.discharge, 3.0 * there);
        // Below the crest the pipes carry the whole flow, at the start as well.
        assert_eq!(all.components, Some([0.0, 3.0 * there, 3.0 * there]));
        assert_eq!(three.culvert_output().unwrap().0, "Pipes");
        assert!(three.culvert_output().unwrap().1 > 0.0);
    }

    #[test]
    fn the_decay_exponent_is_a_power_on_the_submergence_of_the_crest() {
        let crest = |exponent, stage| {
            let flow = pipes(1, exponent).flow(stage).unwrap();
            flow.components.unwrap()[0]
        };
        // A free crest has no submergence factor.
        assert_eq!(crest(1.0, [112.0, 109.0]), crest(3.0, [112.0, 109.0]));
        // Tailwater at 0.98 of the head: the factor is 0.575.
        let stage = [120.0, 119.8];
        let ratio = crest(3.0, stage) / crest(1.0, stage);
        assert!((ratio - 0.575 * 0.575).abs() < 1e-3, "{ratio}");
        assert_eq!(crest(3.0, [119.8, 120.0]), -crest(3.0, stage));
    }

    #[test]
    fn equal_levels_exchange_nothing() {
        let level = routing().transfer([530.0, 530.0]);
        assert_eq!(level.discharge, 0.0);
    }
}
