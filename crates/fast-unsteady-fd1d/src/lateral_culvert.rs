//! Stage-referenced circular culverts between a reach and a level pool.

mod profile;

use crate::{Refusal, lateral_gate::Transfer, libm::powf, structure_path::interpolate};
use fast_unsteady_bundle::Bundle;
use profile::Grade;

const GEOMETRY: &str = "Geometry/Structures/Attributes";
const GROUPS: &str = "Geometry/Structures/Culvert Groups/Attributes";
const BARRELS: &str = "Geometry/Structures/Culvert Groups/Barrels/Attributes";

const CIRCLE_PI: f32 = f32::from_bits(0x4049_0fdc);
const HEAD_TOLERANCE: f32 = 0.02;
/// Headwater tolerance of a live transfer.
const LIVE_HEAD_TOLERANCE: f32 = 0.001;

#[derive(Debug, Clone, Copy)]
enum Shape {
    Circular,
    CircularCmp,
    Rectangular { width: f32 },
}

#[derive(Debug, Clone)]
struct Barrel {
    shape: Shape,
    invert: f32,
    outlet_invert: f32,
    diameter: f32,
    length: f32,
    roughness: f32,
    entrance_loss: f32,
    exit_loss: f32,
    area: f32,
    friction_coefficient: f32,
    gravity: f32,
    double_gravity: f32,
    bed_slope: f32,
    /// The downstream water surface where it differs from the tailwater the flow is solved
    /// against (an inline structure); `None` for a level pool.
    tail_surface: Option<f32>,
    /// Take the outlet-control grade whatever the inlet grade is.
    force_outlet: bool,
    /// FHWA HDS-5 form 1 inlet-control coefficients `[K, M, c, Y]` of the entrance.
    inlet: [f32; 4],
}

/// FHWA HDS-5 form 1 inlet-control coefficients `[K, M, c, Y]` (English units) of the entrance
/// charts and scales that the circular and box barrels here take: chart 1 (concrete pipe:
/// square edge with headwall, groove end with headwall, groove end projecting), chart 2
/// (corrugated metal pipe: headwall, mitered to slope, projecting) and chart 8 (box with flared
/// wingwalls: 30 to 75 degrees, 90 and 15 degrees, 0 degrees). Other charts are refused.
fn form_one_inlet(shape: Shape, chart: u32, scale: u32) -> Option<[f32; 4]> {
    Some(match (shape, chart, scale) {
        (Shape::Circular, 1, 1) => [0.0098, 2.0, 0.0398, 0.67],
        (Shape::Circular, 1, 2) => [0.0018, 2.0, 0.0292, 0.74],
        (Shape::Circular, 1, 3) => [0.0045, 2.0, 0.0317, 0.69],
        (Shape::CircularCmp, 2, 1) => [0.0078, 2.0, 0.0379, 0.69],
        (Shape::CircularCmp, 2, 2) => [0.0210, 1.33, 0.0463, 0.75],
        (Shape::CircularCmp, 2, 3) => [0.0340, 1.50, 0.0553, 0.54],
        (Shape::Rectangular { .. }, 8, 1) => [0.026, 1.0, 0.0347, 0.81],
        (Shape::Rectangular { .. }, 8, 2) => [0.061, 0.75, 0.0400, 0.80],
        (Shape::Rectangular { .. }, 8, 3) => [0.061, 0.75, 0.0423, 0.82],
        _ => return None,
    })
}

#[derive(Clone, Copy)]
struct Trial {
    flow: f32,
    grade: f32,
}

struct Bracket {
    lower: Trial,
    upper: Trial,
}

impl Bracket {
    fn new() -> Self {
        Self {
            lower: Trial {
                flow: 0.0,
                grade: -3.4e38,
            },
            upper: Trial {
                flow: 3.4e38,
                grade: 3.4e38,
            },
        }
    }

    fn include(&mut self, flow: f32, grade: f32, target: f32) -> bool {
        let below = grade < target;
        if below {
            if flow > self.lower.flow {
                self.lower = Trial { flow, grade };
            }
        } else if flow < self.upper.flow {
            self.upper = Trial { flow, grade };
        }
        below
    }
}

struct Flow {
    total: f32,
    slopes: [f32; 2],
    area: [f32; 2],
    inlet_control: bool,
    inlet_depth: f32,
}

impl Flow {
    fn new(total: f32, slope: Option<f32>, grade: Grade, outlet_control: Grade) -> Self {
        let slopes = slope.map_or([0.0; 2], |slope| {
            let tail_slope = if outlet_control.inlet_control {
                0.0
            } else if outlet_control.full {
                -slope
            } else {
                -0.1 * slope
            };
            [slope, tail_slope]
        });
        Self {
            total,
            slopes,
            area: grade.area,
            inlet_control: grade.inlet_control,
            inlet_depth: grade.inlet_depth,
        }
    }
}

impl Barrel {
    fn new(
        inverts: [f32; 2],
        diameter: f32,
        length: f32,
        roughness: f32,
        entrance_loss: f32,
        shape: Shape,
        gravity: f32,
    ) -> Self {
        let radius = diameter * 0.5;
        let (area, hydraulic_radius) = match shape {
            Shape::Circular | Shape::CircularCmp => (radius * radius * CIRCLE_PI, diameter * 0.25),
            Shape::Rectangular { width } => {
                let area = width * diameter;
                (area, area / (width + diameter + diameter + width))
            }
        };
        let friction_factor = (29.167_257 * length) / powf(hydraulic_radius, 4.0 / 3.0);
        let [invert, outlet_invert] = inverts;
        let fall = invert - outlet_invert;
        Self {
            shape,
            invert,
            outlet_invert,
            diameter,
            length,
            roughness,
            entrance_loss,
            exit_loss: 1.0,
            area,
            friction_coefficient: (roughness * roughness) * friction_factor,
            gravity,
            double_gravity: gravity + gravity,
            bed_slope: fall / (length * length - fall * fall).sqrt(),
            tail_surface: None,
            force_outlet: false,
            inlet: match shape {
                Shape::Circular => [0.0098, 2.0, 0.0398, 0.67],
                Shape::CircularCmp => [0.0078, 2.0, 0.0379, 0.69],
                Shape::Rectangular { .. } => [0.026, 1.0, 0.0347, 0.81],
            },
        }
    }

    fn discharge(&self, headwater: f32, tailwater: f32, barrels: f32) -> Flow {
        self.discharge_with_tolerance(headwater, tailwater, barrels, HEAD_TOLERANCE)
    }

    fn discharge_with_tolerance(
        &self,
        headwater: f32,
        tailwater: f32,
        barrels: f32,
        tolerance: f32,
    ) -> Flow {
        let [seed, upper_seed] = self.seed_flows(headwater, tailwater, barrels);
        let grade = |flow| self.required_grade(flow / barrels, tailwater);
        let seed_grade = grade(seed);
        if (headwater - seed_grade.stage).abs() <= tolerance {
            let mut flow = seed * 1.1;
            let mut next = grade(flow);
            if next.stage - seed_grade.stage < 0.03 {
                flow = seed * 2.0;
                next = grade(flow);
            }
            let grade_delta = next.stage - seed_grade.stage;
            let slope = (grade_delta > 0.01).then(|| (flow - seed) / grade_delta);
            return Flow::new(seed, slope, seed_grade, next);
        }
        let mut bracket = Bracket::new();
        let mut flow = seed;
        if bracket.include(seed, seed_grade.stage, headwater) {
            flow = upper_seed;
            if bracket.include(flow, grade(flow).stage, headwater) {
                for _ in 0..6 {
                    flow += flow;
                    if !bracket.include(flow, grade(flow).stage, headwater) {
                        break;
                    }
                }
            }
        }
        if 3.0 * bracket.lower.flow < bracket.upper.flow {
            flow *= 0.6;
            let mut factor = 2.0;
            for _ in 0..6 {
                bracket.include(flow, grade(flow).stage, headwater);
                if bracket.upper.flow <= 3.5 * bracket.lower.flow {
                    break;
                }
                flow /= factor;
                factor *= 1.2;
            }
        }
        // The final bracket alternates right-anchored interpolation and bisection.
        let mut flow_grade = seed_grade;
        for i in 0..20 {
            let (upper, lower) = (bracket.upper, bracket.lower);
            flow = if i % 2 == 0 {
                interpolate(upper.grade, lower.grade, headwater, upper.flow, lower.flow)
            } else {
                (upper.flow + lower.flow) * 0.5
            };
            flow_grade = grade(flow);
            bracket.include(flow, flow_grade.stage, headwater);
            if (headwater - flow_grade.stage).abs() <= tolerance {
                break;
            }
        }
        let mut outlet_control = flow_grade;
        let mut slope = None;
        let mut final_flow = flow;
        let grade_gap = bracket.upper.grade - bracket.lower.grade;
        if !(0.001..=1.0).contains(&grade_gap) {
            let mut scale = 1.1;
            let mut shifted_flow = flow * scale;
            let mut grade_delta = 0.0;
            let mut evaluated_flow = shifted_flow;
            for _ in 0..3 {
                evaluated_flow = shifted_flow;
                outlet_control = grade(shifted_flow);
                grade_delta = outlet_control.stage - flow_grade.stage;
                if (0.001..=1.0).contains(&grade_delta) {
                    break;
                }
                if grade_delta > 1.0 {
                    shifted_flow = 0.3 * shifted_flow + 0.7 * flow;
                } else {
                    scale *= scale;
                    shifted_flow *= scale;
                }
            }
            // The derivative probe leaves the last evaluated barrel state in place
            // unless the root had a strictly smaller stage residual.
            if (headwater - flow_grade.stage).abs() < (headwater - outlet_control.stage).abs() {
                outlet_control = flow_grade;
            } else {
                final_flow = evaluated_flow;
                flow_grade = outlet_control;
            }
            slope = Some(if grade_delta > 0.001 {
                (shifted_flow - flow) / grade_delta
            } else {
                0.0
            });
        }
        Flow::new(final_flow, slope, flow_grade, outlet_control)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Group {
    pub(crate) name: String,
    pub(crate) station: f32,
    pub(crate) stations: Vec<f32>,
    pub(crate) segment: usize,
    barrels: [Barrel; 2],
    count: f32,
    flap: u32,
}

impl Group {
    /// The barrel inverts at the river (inlet) and the far (outlet) end.
    pub(crate) fn inverts(&self) -> [f32; 2] {
        [self.barrels[0].invert, self.barrels[0].outlet_invert]
    }

    pub(crate) fn evaluate(
        &self,
        pool: f32,
        river_stage: impl Fn(f32) -> f32,
        mut record: impl FnMut(f32),
    ) -> Result<(Transfer, [f32; 5]), Refusal> {
        let mut total = Transfer::default();
        let mut last_stage = 0.0;
        let mut last_area = [0.0; 2];
        for &station in &self.stations {
            last_stage = river_stage(station);
            let (transfer, area) = self.evaluate_barrel(last_stage, pool)?;
            total.add(transfer);
            record(transfer.discharge);
            last_area = area;
        }
        let [v_in, v_out] = last_area.map(|area| {
            if area > 0.0 {
                total.discharge / area
            } else {
                0.0
            }
        });
        Ok((total, [total.discharge, last_stage, pool, v_in, v_out]))
    }

    fn evaluate_barrel(&self, river: f32, pool: f32) -> Result<(Transfer, [f32; 2]), Refusal> {
        let reverse = pool > river;
        let [headwater, tailwater] = if reverse {
            [pool, river]
        } else {
            [river, pool]
        };
        let barrel = &self.barrels[usize::from(reverse)];
        let blocked = (reverse && self.flap == 1) || (!reverse && self.flap == 2);
        if blocked || headwater <= tailwater || headwater <= barrel.invert {
            return Ok((Transfer::default(), [0.0; 2]));
        }
        let flow = barrel.discharge(headwater, tailwater, self.count);
        let [dh, dt] = flow.slopes;
        let discharge = flow.total / self.count;
        if ![flow.total, dh, dt]
            .into_iter()
            .chain(flow.area)
            .all(f32::is_finite)
        {
            return Err(Refusal::invalid(format!(
                "non-finite lateral culvert flow for {:?}",
                self.name
            )));
        }
        let (discharge, river_slope, pool_slope) = if reverse {
            (-discharge, 0.0 - dt, 0.0 - dh)
        } else {
            (discharge, dh, dt)
        };
        Ok((
            Transfer {
                discharge,
                river_slope,
                pool_slope,
            },
            flow.area,
        ))
    }
}

pub(crate) fn read(
    b: &Bundle,
    stations: &[f32],
    gravity: f32,
    structure_id: usize,
) -> Result<Option<Group>, Refusal> {
    let h = &b.h5;
    if h.compound_number(GEOMETRY, "Culvert Groups")?[structure_id] == 0.0 {
        return Ok(None);
    }
    let identifiers = h.compound_number(GROUPS, "Structure ID")?;
    let mut matching = identifiers
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == structure_id as f64);
    let (index, _) = matching
        .next()
        .ok_or_else(|| Refusal::invalid("missing lateral culvert group"))?;
    if matching.next().is_some() {
        return Err(Refusal::unsupported(
            "structure.lateral_culvert_groups",
            "requires one lateral culvert group",
            "P2",
        ));
    }
    let name = h.compound_strings(GROUPS, &["Name"])?;
    let name = name[index][0].clone();
    let number = |attr| -> Result<f32, Refusal> {
        h.compound_f32(GROUPS, attr)?
            .get(index)
            .copied()
            .ok_or_else(|| Refusal::invalid(format!("missing lateral culvert {attr}")))
    };
    let code = |path, attr| -> Result<u32, Refusal> {
        let row = if path == GROUPS { index } else { structure_id };
        let values = h.compound_number(path, attr)?;
        match values.get(row) {
            Some(value) if (0.0..=u32::MAX as f64).contains(value) && value.fract() == 0.0 => {
                Ok(*value as u32)
            }
            _ => Err(Refusal::invalid(format!("missing lateral culvert {attr}"))),
        }
    };
    let diameter = number("Rise")?;
    let invert = number("US Invert")?;
    let outlet_invert = number("DS Invert")?;
    let roughness = number("Mann Top")?;
    let barrel_groups = h.compound_number(BARRELS, "Culvert Group ID")?;
    let barrel_structures = h.compound_number(BARRELS, "Structure ID")?;
    let river_stations = h.compound_f32(BARRELS, "US Station")?;
    let pool_stations = h.compound_f32(BARRELS, "DS Station")?;
    let count = code(GROUPS, "Barrels")? as usize;
    let mut stations_in_group = Vec::new();
    for (i, &group) in barrel_groups.iter().enumerate() {
        if group == index as f64 && barrel_structures[i] == structure_id as f64 {
            if river_stations[i] != pool_stations[i] {
                return Err(Refusal::unsupported(
                    "structure.lateral_culvert_station",
                    "culvert barrel stations differ at the two ends",
                    "P2",
                ));
            }
            stations_in_group.push(river_stations[i]);
        }
    }
    if stations_in_group.is_empty()
        || stations_in_group.len() != count
        || stations_in_group
            .iter()
            .any(|s| !s.is_finite() || *s < stations[0] || *s > stations[stations.len() - 1])
    {
        return Err(Refusal::invalid("invalid culvert-barrel station list"));
    }
    let station = stations_in_group.iter().sum::<f32>() / count as f32;
    let length = number("Length")?;
    let entrance_loss = number("Entrance Loss")?;
    let exit_loss = number("Exit Loss")?;
    let flap = code(GEOMETRY, "Culverts Flap Gates")?;
    let unsupported = || {
        Refusal::unsupported(
            "structure.lateral_culvert_geometry",
            "requires a straight circular barrel with a chart 1 or 2, scale 1 entrance",
            "P2",
        )
    };
    let shape = match code(GROUPS, "Chart")? {
        1 => Shape::Circular,
        2 => Shape::CircularCmp,
        _ => return Err(unsupported()),
    };
    if name.is_empty()
        || flap > 2
        || code(GROUPS, "Shape")? != 1
        || code(GROUPS, "Scale")? != 1
        || code(GROUPS, "Use Momentum")? != 0
        || number("Span")? != diameter
        || number("Mann Bottom")? != roughness
        || number("Depth for Bottom Mann")? != 0.0
        || number("Depth Blocked")? != 0.0
        || ![
            invert,
            outlet_invert,
            station,
            diameter,
            roughness,
            length,
            entrance_loss,
            exit_loss,
        ]
        .iter()
        .all(|v| v.is_finite())
        || station < stations[0]
        || station > stations[stations.len() - 1]
        || diameter <= 0.0
        || roughness <= 0.0
        || length <= (invert - outlet_invert).abs()
        || entrance_loss < 0.0
        || exit_loss != 1.0
    {
        return Err(unsupported());
    }
    let segment = stations
        .partition_point(|&s| s < station)
        .clamp(1, stations.len() - 1)
        - 1;
    let barrels = [[invert, outlet_invert], [outlet_invert, invert]].map(|z| {
        Barrel::new(
            z,
            diameter,
            length,
            roughness,
            entrance_loss,
            shape,
            gravity,
        )
    });
    if stations_in_group
        .iter()
        .any(|s| *s < stations[segment] || *s > stations[segment + 1])
    {
        return Err(Refusal::unsupported(
            "structure.lateral_culvert_attachments",
            "culvert barrel stations must lie in a single headwater segment",
            "P2",
        ));
    }
    Ok(Some(Group {
        name,
        station,
        stations: stations_in_group,
        segment,
        barrels,
        count: count as f32,
        flap,
    }))
}

/// What an inline culvert reads on its two sides: the headwater energy and stage, and the tailwater
/// stage. The tailwater velocity head does not enter the culvert (assumption, checked against
/// HEC-RAS 7.0.2 on two derived ContExp p01 fixtures; with it the free-outlet one is 0.41 ft off).
#[derive(Debug, Clone, Copy)]
pub(crate) struct InlineStages {
    pub(crate) up_energy: f32,
    pub(crate) up_stage: f32,
    pub(crate) down_stage: f32,
}

/// One culvert group through an inline structure, evaluated in the downstream direction.
#[derive(Debug, Clone)]
pub(crate) struct InlineCulvert {
    /// The group's `Name`: its `Culvert Groups` dataset in the results.
    pub(crate) name: String,
    barrel: Barrel,
    count: f32,
    flap: u32,
}

impl InlineCulvert {
    /// The lower of the two inverts.
    pub(crate) fn lowest_invert(&self) -> f32 {
        self.barrel.invert.min(self.barrel.outlet_invert)
    }

    /// Discharge of the group and its slopes with respect to the upstream energy and the
    /// downstream stage, or the reason the state is outside the implemented regime.
    pub(crate) fn evaluate(&self, stages: InlineStages) -> Result<[f32; 3], &'static str> {
        let barrel = &self.barrel;
        if self.flap == 2 || stages.up_stage <= barrel.invert.max(barrel.outlet_invert) {
            return Ok([0.0; 3]);
        }
        if stages.up_energy <= stages.down_stage {
            return Err("culvert flow would reverse");
        }
        let crown = barrel.outlet_invert + barrel.diameter;
        if stages.down_stage >= crown && barrel.invert < barrel.outlet_invert {
            return Err("the outlet of a barrel that rises downstream is submerged");
        }
        let mut barrel = barrel.clone();
        barrel.tail_surface = Some(stages.down_stage);
        let solve = |barrel: &Barrel| {
            barrel.discharge_with_tolerance(
                stages.up_energy,
                stages.down_stage,
                self.count,
                LIVE_HEAD_TOLERANCE,
            )
        };
        let mut flow = solve(&barrel);
        // Assumption: an inlet-controlled result is solved again under outlet control when
        // the downstream stage is at or above the energy at the barrel's inlet depth.
        if flow.inlet_control
            && stages.down_stage
                >= barrel.outlet_invert
                    + barrel.energy_at(flow.total / self.count, flow.inlet_depth)
        {
            barrel.force_outlet = true;
            flow = solve(&barrel);
        }
        let per_barrel = flow.total / self.count;
        let [up_slope, down_slope] = flow.slopes;
        if !(flow.total.is_finite() && up_slope.is_finite() && down_slope.is_finite()) {
            return Err("non-finite culvert flow");
        }
        Ok([per_barrel * self.count, up_slope, down_slope])
    }
}

/// Reads the culvert groups of the inline structure `structure_id`, in table order.
pub(crate) fn read_inline(
    h: &fast_unsteady_bundle::hdf::H5,
    structure_id: usize,
    gravity: f32,
) -> Result<Vec<InlineCulvert>, Refusal> {
    let unsupported = || {
        Refusal::unsupported(
            "structure.inline_culvert_geometry",
            "requires unblocked scale 1 box (chart 8) or circular (chart 1 or 2) barrels with \
             a uniform lining and exit loss 1",
            "P2",
        )
    };
    let missing = |field: &str| Refusal::invalid(format!("missing inline culvert {field}"));
    let flap = h
        .compound_number(GEOMETRY, "Culverts Flap Gates")?
        .get(structure_id)
        .copied()
        .filter(|code| [0.0, 1.0, 2.0].contains(code))
        .ok_or_else(|| missing("flap code"))?;
    let expected = h
        .compound_number(GEOMETRY, "Culvert Groups")?
        .get(structure_id)
        .copied();
    let ids = h.compound_number(GROUPS, "Structure ID")?;
    let names = h.compound_strings(GROUPS, &["Name"])?;
    let mut culverts = Vec::new();
    for (i, _) in ids
        .iter()
        .enumerate()
        .filter(|&(_, &id)| id == structure_id as f64)
    {
        let number = |field: &str| -> Result<f32, Refusal> {
            h.compound_f32(GROUPS, field)?
                .get(i)
                .copied()
                .ok_or_else(|| missing(field))
        };
        let code = |field: &str| -> Result<f64, Refusal> {
            h.compound_number(GROUPS, field)?
                .get(i)
                .copied()
                .ok_or_else(|| missing(field))
        };
        let width = number("Span")?;
        let rise = number("Rise")?;
        let n = number("Mann Top")?;
        let [up, down] = [number("US Invert")?, number("DS Invert")?];
        let length = number("Length")?;
        let entrance = number("Entrance Loss")?;
        let count = code("Barrels")?;
        let shape = match (code("Shape")?, code("Chart")?) {
            (2.0, 8.0) => Shape::Rectangular { width },
            (1.0, 1.0) if width == rise => Shape::Circular,
            (1.0, 2.0) if width == rise => Shape::CircularCmp,
            _ => return Err(unsupported()),
        };
        if code("Scale")? != 1.0
            || code("Use Momentum")? != 0.0
            || number("Mann Bottom")? != n
            || number("Depth for Bottom Mann")? != 0.0
            || number("Depth Blocked")? != 0.0
            || number("Exit Loss")? != 1.0
            || [width, rise, n, up, down, length, entrance]
                .iter()
                .any(|v| !v.is_finite())
            || width <= 0.0
            || rise <= 0.0
            || n <= 0.0
            || entrance < 0.0
            || length <= (up - down).abs()
            || !(1.0..=1000.0).contains(&count)
            || count.fract() != 0.0
        {
            return Err(unsupported());
        }
        let name = names
            .get(i)
            .and_then(|row| row.first())
            .map(|name| name.trim().to_owned())
            .filter(|name| !name.is_empty() && !name.contains('/'))
            .ok_or_else(|| missing("group name"))?;
        culverts.push(InlineCulvert {
            name,
            barrel: Barrel::new([up, down], rise, length, n, entrance, shape, gravity),
            count: count as f32,
            flap: flap as u32,
        });
    }
    if culverts.is_empty() || expected != Some(culverts.len() as f64) {
        return Err(Refusal::invalid(
            "wrong culvert group count for inline structure",
        ));
    }
    Ok(culverts)
}

#[derive(Debug, Clone)]
pub(crate) struct StartupBox {
    pub(crate) name: String,
    barrel: Barrel,
}

/// One level, uniform barrel with two stage-controlled ends.
#[derive(Debug, Clone)]
pub struct LevelCulvert(StartupBox);

/// Flow and derivatives in the geometry's headwater-to-tailwater orientation.
#[derive(Debug, Clone, Copy, Default)]
pub struct LevelCulvertFlow {
    pub discharge: f32,
    pub slopes: [f32; 2],
    pub velocity: [f32; 2],
}

impl LevelCulvert {
    /// Read the barrel parameters for a connection with one level barrel and no flap gate.
    pub fn read(
        h: &fast_unsteady_bundle::hdf::H5,
        structure: usize,
        gravity: f32,
    ) -> Result<Self, Refusal> {
        let barrel = StartupBox::read(h, structure, gravity)?;
        let flap = h.compound_number(GEOMETRY, "Culverts Flap Gates")?;
        if !barrel.level_invert() || flap.get(structure) != Some(&0.0) {
            return Err(Refusal::unsupported(
                "geometry.2d_culvert",
                "requires one level barrel without a flap gate",
                "P2",
            ));
        }
        Ok(Self(barrel))
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    pub fn invert(&self) -> f32 {
        self.0.barrel.invert
    }

    /// Evaluate the barrel for a pair of endpoint stages in ft.
    pub fn evaluate(&self, stage: [f32; 2]) -> Result<LevelCulvertFlow, Refusal> {
        match self.0.solve(stage, HEAD_TOLERANCE) {
            Some((flow, reverse)) => oriented(&flow, reverse),
            None => Ok(LevelCulvertFlow::default()),
        }
    }
}

/// A barrel's flow in the geometry's headwater-to-tailwater orientation: `reverse` when it was
/// solved from the tailwater end.
fn oriented(flow: &Flow, reverse: bool) -> Result<LevelCulvertFlow, Refusal> {
    let mut result = LevelCulvertFlow::default();
    let [dh, dt] = flow.slopes;
    let [mut entry, mut exit] = flow.area;
    if reverse {
        result.discharge = -flow.total;
        result.slopes = [-dt, -dh];
        std::mem::swap(&mut entry, &mut exit);
    } else {
        result.discharge = flow.total;
        result.slopes = flow.slopes;
    }
    result.velocity = [entry, exit].map(|area| {
        if area > 0.0 {
            result.discharge / area
        } else {
            0.0
        }
    });
    if std::iter::once(result.discharge)
        .chain(result.slopes)
        .chain(result.velocity)
        .all(f32::is_finite)
    {
        Ok(result)
    } else {
        Err(Refusal::invalid("non-finite connection culvert flow"))
    }
}

/// Refusal key of a connection culvert group outside the implemented barrel forms.
pub const CONNECTION_CULVERT_KEY: &str = "geometry.2d_culvert";

/// One culvert group of an SA/2D connection: identical barrels, each at its own station along
/// the connection, between a headwater and a tailwater stage. The barrel may slope either way;
/// flow from the tailwater side is solved through the barrel turned end for end. A flap gate
/// (`Culverts Flap Gates` 1 or 2) closes the group to flow toward the headwater side or toward
/// the tailwater side, as it does on a lateral structure.
#[derive(Debug, Clone)]
pub struct ConnectionCulvertGroup {
    /// The group's `Name`: its `Culvert Groups` dataset in the results.
    pub name: String,
    /// The station of each barrel along the connection, in barrel-table order.
    pub stations: Vec<f32>,
    /// The barrel from headwater to tailwater, and turned end for end.
    barrels: [Barrel; 2],
    flap: u32,
}

impl ConnectionCulvertGroup {
    /// Every culvert group of connection `structure`, in table order. Admitted: circular
    /// (chart 1 or 2, span equal to rise) and box (chart 8) barrels, entrance scales 1 to 3
    /// ([`form_one_inlet`]), a uniform lining, no blocked depth and no momentum option, with the
    /// two end stations of each barrel equal. Anything else is refused under
    /// [`CONNECTION_CULVERT_KEY`] with the reason.
    pub fn read_all(
        h: &fast_unsteady_bundle::hdf::H5,
        structure: usize,
        gravity: f32,
    ) -> Result<Vec<Self>, Refusal> {
        let missing = |field: &str| Refusal::invalid(format!("missing connection culvert {field}"));
        let expected = h
            .compound_number(GEOMETRY, "Culvert Groups")?
            .get(structure)
            .copied()
            .ok_or_else(|| missing("group count"))?;
        let flap = h
            .compound_number(GEOMETRY, "Culverts Flap Gates")?
            .get(structure)
            .copied()
            .filter(|code| [0.0, 1.0, 2.0].contains(code))
            .ok_or_else(|| missing("flap code"))? as u32;
        let ids = h.compound_number(GROUPS, "Structure ID")?;
        let names = h.compound_strings(GROUPS, &["Name"])?;
        // Some 7.0 geometries have no momentum column; the option is then off.
        let momentum = h.compound_number(GROUPS, "Use Momentum").ok();
        let barrel_groups = h.compound_number(BARRELS, "Culvert Group ID")?;
        let barrel_structures = h.compound_number(BARRELS, "Structure ID")?;
        let up_stations = h.compound_f32(BARRELS, "US Station")?;
        let down_stations = h.compound_f32(BARRELS, "DS Station")?;
        let mut groups = Vec::new();
        for (i, _) in ids
            .iter()
            .enumerate()
            .filter(|&(_, &id)| id == structure as f64)
        {
            let number = |field: &str| -> Result<f32, Refusal> {
                h.compound_f32(GROUPS, field)?
                    .get(i)
                    .copied()
                    .ok_or_else(|| missing(field))
            };
            let code = |field: &str| -> Result<f64, Refusal> {
                h.compound_number(GROUPS, field)?
                    .get(i)
                    .copied()
                    .ok_or_else(|| missing(field))
            };
            let name = names
                .get(i)
                .and_then(|row| row.first())
                .map(|name| name.trim().to_owned())
                .filter(|name| !name.is_empty() && !name.contains('/'))
                .ok_or_else(|| missing("group name"))?;
            let refuse = |reason: String| {
                Refusal::unsupported(
                    CONNECTION_CULVERT_KEY,
                    format!("culvert group {name:?}: {reason}"),
                    "P2",
                )
            };
            let width = number("Span")?;
            let rise = number("Rise")?;
            let n = number("Mann Top")?;
            let [up, down] = [number("US Invert")?, number("DS Invert")?];
            let length = number("Length")?;
            let entrance = number("Entrance Loss")?;
            let exit = number("Exit Loss")?;
            let count = code("Barrels")?;
            let (shape_code, chart, scale) = (code("Shape")?, code("Chart")?, code("Scale")?);
            let shape = match shape_code {
                2.0 => Shape::Rectangular { width },
                1.0 if width == rise && chart == 2.0 => Shape::CircularCmp,
                1.0 if width == rise => Shape::Circular,
                _ => {
                    return Err(refuse(format!(
                        "shape {shape_code} (circular with span equal to rise, or box, only)"
                    )));
                }
            };
            let inlet = form_one_inlet(shape, chart as u32, scale as u32).ok_or_else(|| {
                refuse(format!(
                    "entrance chart {chart} scale {scale} (circular charts 1 and 2 and box chart \
                     8, scales 1 to 3, only)"
                ))
            })?;
            if momentum
                .as_ref()
                .and_then(|values| values.get(i))
                .is_some_and(|&value| value != 0.0)
            {
                return Err(refuse("the momentum option".into()));
            }
            if number("Depth for Bottom Mann")? != 0.0 || number("Depth Blocked")? != 0.0 {
                return Err(refuse("a bottom lining depth or a blocked depth".into()));
            }
            if [width, rise, n, up, down, length, entrance, exit]
                .iter()
                .any(|v| !v.is_finite())
                || width <= 0.0
                || rise <= 0.0
                || n <= 0.0
                || entrance < 0.0
                || !(0.0..=1.0).contains(&exit)
                || length <= (up - down).abs()
                || !(1.0..=1000.0).contains(&count)
                || count.fract() != 0.0
            {
                return Err(refuse("invalid barrel dimensions or losses".into()));
            }
            let mut stations = Vec::new();
            for (k, &group) in barrel_groups.iter().enumerate() {
                if group != i as f64 || barrel_structures.get(k) != Some(&(structure as f64)) {
                    continue;
                }
                let [a, b] = [up_stations[k], down_stations[k]];
                if a != b || !a.is_finite() {
                    return Err(refuse(
                        "barrel end stations differ (one station per barrel only)".into(),
                    ));
                }
                stations.push(a);
            }
            if stations.len() != count as usize {
                return Err(Refusal::invalid(format!(
                    "culvert group {name:?}: {} barrel rows for {count} barrels",
                    stations.len()
                )));
            }
            let barrels = [[up, down], [down, up]].map(|inverts| {
                let mut barrel = Barrel::new(inverts, rise, length, n, entrance, shape, gravity);
                barrel.exit_loss = exit;
                barrel.inlet = inlet;
                barrel
            });
            groups.push(Self {
                name,
                stations,
                barrels,
                flap,
            });
        }
        if groups.is_empty() || expected != groups.len() as f64 {
            return Err(Refusal::invalid(
                "wrong culvert group count for a connection",
            ));
        }
        Ok(groups)
    }

    /// The barrel inverts at the headwater and the tailwater end.
    pub fn inverts(&self) -> [f32; 2] {
        [self.barrels[0].invert, self.barrels[0].outlet_invert]
    }

    /// The flow of one barrel between the stages `[headwater, tailwater]` in ft, in the
    /// headwater-to-tailwater orientation.
    pub fn evaluate(&self, stage: [f32; 2]) -> Result<LevelCulvertFlow, Refusal> {
        let reverse = stage[1] > stage[0];
        let [headwater, tailwater] = if reverse { [stage[1], stage[0]] } else { stage };
        let barrel = &self.barrels[usize::from(reverse)];
        let blocked = (reverse && self.flap == 1) || (!reverse && self.flap == 2);
        if blocked || headwater <= tailwater || headwater <= barrel.invert {
            return Ok(LevelCulvertFlow::default());
        }
        let flow = barrel.discharge_with_tolerance(headwater, tailwater, 1.0, HEAD_TOLERANCE);
        oriented(&flow, reverse)
    }
}

impl StartupBox {
    pub(crate) fn read(
        h: &fast_unsteady_bundle::hdf::H5,
        sid: usize,
        gravity: f32,
    ) -> Result<Self, Refusal> {
        let ids = h.compound_number(GROUPS, "Structure ID")?;
        let mut groups = ids.iter().enumerate().filter(|&(_, &id)| id == sid as f64);
        let i = groups
            .next()
            .map(|(i, _)| i)
            .ok_or_else(|| Refusal::invalid("missing storage connection culvert group"))?;
        let unsupported = || {
            Refusal::unsupported(
                "structure.storage_culvert_geometry",
                "requires one unblocked square-edged box or circular concrete barrel with a uniform lining",
                "P2",
            )
        };
        let number = |field: &str| -> Result<f32, Refusal> {
            h.compound_f32(GROUPS, field)?
                .get(i)
                .copied()
                .ok_or_else(|| Refusal::invalid(format!("missing culvert {field}")))
        };
        let code = |field: &str| -> Result<f64, Refusal> {
            h.compound_number(GROUPS, field)?
                .get(i)
                .copied()
                .ok_or_else(|| Refusal::invalid(format!("missing culvert {field}")))
        };
        let width = number("Span")?;
        let rise = number("Rise")?;
        let n = number("Mann Top")?;
        let [up, down] = [number("US Invert")?, number("DS Invert")?];
        let length = number("Length")?;
        let entrance = number("Entrance Loss")?;
        let barrels = h.compound_number(BARRELS, "Culvert Group ID")?;
        let shape = match (code("Shape")?, code("Chart")?) {
            (2.0, 8.0) => Shape::Rectangular { width },
            (1.0, 1.0) if width == rise => Shape::Circular,
            _ => return Err(unsupported()),
        };
        if groups.next().is_some()
            || barrels.iter().filter(|&&g| g == i as f64).count() != 1
            || code("Scale")? != 1.0
            || code("Use Momentum")? != 0.0
            || number("Mann Bottom")? != n
            || number("Depth for Bottom Mann")? != 0.0
            || number("Depth Blocked")? != 0.0
            || number("Exit Loss")? != 1.0
            || [width, rise, n, up, down, length, entrance]
                .iter()
                .any(|v| !v.is_finite())
            || width <= 0.0
            || rise <= 0.0
            || n <= 0.0
            || entrance < 0.0
            || length <= (up - down).abs()
        {
            return Err(unsupported());
        }
        let names = h.compound_strings(GROUPS, &["Name"])?;
        let name = names
            .get(i)
            .and_then(|r| r.first())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| Refusal::invalid("missing storage culvert group name"))?
            .clone();
        let barrel = Barrel::new([up, down], rise, length, n, entrance, shape, gravity);
        Ok(Self { name, barrel })
    }

    pub(crate) fn level_invert(&self) -> bool {
        self.barrel.invert == self.barrel.outlet_invert
    }

    pub(crate) fn inverts(&self) -> [f32; 2] {
        [self.barrel.invert, self.barrel.outlet_invert]
    }

    pub(crate) fn flow(&self, stage: [f32; 2]) -> f32 {
        self.transfer(stage, HEAD_TOLERANCE).0
    }

    pub(crate) fn live_transfer(&self, stage: [f32; 2]) -> (f32, [f32; 2]) {
        self.transfer(stage, LIVE_HEAD_TOLERANCE)
    }

    fn transfer(&self, stage: [f32; 2], tolerance: f32) -> (f32, [f32; 2]) {
        let Some((flow, reverse)) = self.solve(stage, tolerance) else {
            return (0.0, [0.0; 2]);
        };
        let [dh, dt] = flow.slopes;
        if reverse {
            (-flow.total, [-dt, -dh])
        } else {
            (flow.total, flow.slopes)
        }
    }

    fn solve(&self, stage: [f32; 2], tolerance: f32) -> Option<(Flow, bool)> {
        let reverse = stage[1] > stage[0];
        let [headwater, tailwater] = if reverse { [stage[1], stage[0]] } else { stage };
        if headwater <= tailwater || headwater <= self.barrel.invert {
            return None;
        }
        Some((
            self.barrel
                .discharge_with_tolerance(headwater, tailwater, 1.0, tolerance),
            reverse,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Barrel, ConnectionCulvertGroup, InlineCulvert, InlineStages, LevelCulvert, Shape,
        StartupBox, form_one_inlet,
    };
    use std::path::PathBuf;

    #[test]
    fn scale_one_entrances_keep_the_shape_coefficients() {
        for (shape, chart) in [
            (Shape::Circular, 1),
            (Shape::CircularCmp, 2),
            (Shape::Rectangular { width: 4.0 }, 8),
        ] {
            let barrel = Barrel::new([100.0; 2], 2.0, 50.0, 0.013, 0.5, shape, 32.174);
            assert_eq!(form_one_inlet(shape, chart, 1), Some(barrel.inlet));
            for scale in [2, 3] {
                let other = form_one_inlet(shape, chart, scale).unwrap();
                assert_ne!(other, barrel.inlet, "{shape:?} {scale}");
            }
            assert_eq!(form_one_inlet(shape, chart, 4), None);
        }
        assert_eq!(form_one_inlet(Shape::Circular, 2, 1), None);
        assert_eq!(
            form_one_inlet(Shape::Rectangular { width: 4.0 }, 10, 1),
            None
        );
    }

    #[test]
    fn a_connection_group_turns_a_sloped_barrel_for_reverse_flow() {
        let barrel = |z| Barrel::new(z, 4.0, 100.0, 0.013, 0.5, Shape::Circular, 32.174);
        let level = LevelCulvert(StartupBox {
            name: "c".into(),
            barrel: barrel([100.0; 2]),
        });
        let group = ConnectionCulvertGroup {
            name: "c".into(),
            stations: vec![0.0],
            barrels: [barrel([100.0; 2]), barrel([100.0; 2])],
            flap: 0,
        };
        // A level barrel without a flap gate is the level culvert, bit for bit.
        for levels in [
            [104.0, 103.0],
            [103.0, 104.0],
            [101.0, 100.25],
            [99.0, 98.0],
        ] {
            let [a, b] = [level.evaluate(levels), group.evaluate(levels)].map(Result::unwrap);
            let bits = |f: super::LevelCulvertFlow| {
                [f.discharge, f.slopes[0], f.slopes[1]].map(f32::to_bits)
            };
            assert_eq!(bits(a), bits(b), "{levels:?}");
        }
        let sloped = ConnectionCulvertGroup {
            barrels: [barrel([100.0, 99.0]), barrel([99.0, 100.0])],
            ..group.clone()
        };
        let forward = sloped.evaluate([103.0, 99.5]).unwrap();
        let reverse = sloped.evaluate([99.5, 103.0]).unwrap();
        assert!(forward.discharge > 0.0 && reverse.discharge < 0.0);
        assert_ne!(forward.discharge, -reverse.discharge);
        assert_eq!(sloped.evaluate([99.95, 99.5]).unwrap().discharge, 0.0);
        let closed_back = ConnectionCulvertGroup {
            flap: 1,
            ..sloped.clone()
        };
        assert_eq!(closed_back.evaluate([99.5, 103.0]).unwrap().discharge, 0.0);
        assert_eq!(
            closed_back.evaluate([103.0, 99.5]).unwrap().discharge,
            forward.discharge
        );
        let closed_forward = ConnectionCulvertGroup { flap: 2, ..sloped };
        assert_eq!(
            closed_forward.evaluate([103.0, 99.5]).unwrap().discharge,
            0.0
        );
    }

    #[test]
    fn a_level_barrel_carries_flow_in_either_direction() {
        let culvert = LevelCulvert(StartupBox {
            name: "box".into(),
            barrel: Barrel::new(
                [100.0; 2],
                2.0,
                100.0,
                0.024,
                0.5,
                Shape::Rectangular { width: 4.0 },
                32.174,
            ),
        });
        for levels in [[104.0, 103.0], [101.0, 100.25]] {
            let forward = culvert.evaluate(levels).unwrap();
            let reverse = culvert.evaluate([levels[1], levels[0]]).unwrap();
            assert!(forward.discharge > 0.0);
            assert_eq!(reverse.discharge, -forward.discharge);
            assert_eq!(reverse.slopes, [-forward.slopes[1], -forward.slopes[0]]);
            assert_eq!(
                reverse.velocity,
                [-forward.velocity[1], -forward.velocity[0]]
            );
        }
        for levels in [[103.0, 103.0], [100.0, 99.5], [99.5, 99.0]] {
            let dry_or_level = culvert.evaluate(levels).unwrap();
            assert_eq!(dry_or_level.discharge, 0.0);
            assert_eq!(dry_or_level.slopes, [0.0; 2]);
            assert_eq!(dry_or_level.velocity, [0.0; 2]);
        }
    }

    #[test]
    fn part_full_barrel_matches_native_culvert_calls() {
        let Some(root) = std::env::var_os("FAST_UNSTEADY_STRUCTURE_FIXTURES").map(PathBuf::from)
        else {
            return;
        };
        for (case, capture) in [
            ("LC01", "r2barrel"),
            ("SC01", "r2barrel"),
            ("LC01", "r2parityExact"),
            ("SC01", "r2parityExact"),
        ] {
            let path = root.join(format!("capture/{case}/{capture}/open-barrel.tsv"));
            let Ok(samples) = std::fs::read_to_string(path) else {
                continue;
            };
            assert!(!samples.is_empty());
            for (i, row) in samples.lines().enumerate() {
                let mut words = row
                    .split_ascii_whitespace()
                    .map(|word| word.parse::<u32>().unwrap());
                let barrel_values: [f32; 7] =
                    std::array::from_fn(|_| f32::from_bits(words.next().unwrap()));
                let [diameter, length, n, entrance, exit, invert, out_invert] = barrel_values;
                assert_eq!(exit, 1.0);
                let count = words.next().unwrap() as f32;
                let headwater = f32::from_bits(words.next().unwrap());
                let tailwater = f32::from_bits(words.next().unwrap());
                let expected: [u32; 3] = std::array::from_fn(|_| words.next().unwrap());
                assert_eq!(words.next(), None);
                let barrel = Barrel::new(
                    [invert, out_invert],
                    diameter,
                    length,
                    n,
                    entrance,
                    Shape::Circular,
                    32.174_05,
                );
                let flow = barrel.discharge(headwater, tailwater, count);
                let actual = [
                    (flow.total / count).to_bits(),
                    flow.slopes[0].to_bits(),
                    flow.slopes[1].to_bits(),
                ];
                assert_eq!(
                    actual, expected,
                    "{case}/{capture} culvert call {i}: {headwater}, {tailwater}"
                );
            }
        }
    }

    #[test]
    fn reverse_full_barrel_matches_native_culvert_calls() {
        let Some(root) = std::env::var_os("FAST_UNSTEADY_STRUCTURE_FIXTURES").map(PathBuf::from)
        else {
            return;
        };
        let path = root.join("capture/CF01/r2barrel/full-barrel.tsv");
        let Ok(samples) = std::fs::read_to_string(path) else {
            return;
        };
        let barrel = Barrel::new(
            [205.0; 2],
            5.0,
            10.0,
            0.013,
            0.2,
            Shape::Circular,
            32.174_05,
        );
        assert!(!samples.is_empty());
        for (i, row) in samples.lines().enumerate() {
            let words: Vec<_> = row
                .split_ascii_whitespace()
                .map(|word| word.parse::<u32>().unwrap())
                .collect();
            let [hw, tw, expected_q, expected_dh, expected_dt] = words[..] else {
                panic!("invalid native culvert call row");
            };
            let flow = barrel.discharge(f32::from_bits(hw), f32::from_bits(tw), 1.0);
            assert_eq!(
                [
                    flow.total.to_bits(),
                    flow.slopes[0].to_bits(),
                    flow.slopes[1].to_bits()
                ],
                [expected_q, expected_dh, expected_dt],
                "culvert call {i}",
            );
        }
    }

    /// Run-through of the inline group on a made-up barrel: it checks the guards and that a
    /// solve ends with a finite flow, not agreement with any HEC-RAS result.
    #[test]
    fn an_inline_group_solves_or_says_why_not() {
        let barrel = Barrel::new(
            [100.0, 99.5],
            4.0,
            100.0,
            0.013,
            0.5,
            Shape::Circular,
            32.174,
        );
        let group = InlineCulvert {
            name: "Culvert #1".into(),
            barrel,
            count: 2.0,
            flap: 0,
        };
        let stages = |up: f32, down: f32| InlineStages {
            up_energy: up,
            up_stage: up,
            down_stage: down,
        };
        let closed = InlineCulvert {
            flap: 2,
            ..group.clone()
        };
        assert_eq!(closed.evaluate(stages(103.0, 99.6)), Ok([0.0; 3]));
        assert_eq!(group.evaluate(stages(100.0, 99.6)), Ok([0.0; 3]));
        assert_eq!(
            group.evaluate(stages(102.0, 102.5)),
            Err("culvert flow would reverse")
        );
        let mut rising = group.clone();
        rising.barrel.invert = 99.0;
        assert_eq!(
            rising.evaluate(stages(106.0, 103.6)),
            Err("the outlet of a barrel that rises downstream is submerged")
        );
        // The last two tailwaters straddle the outlet crown at 103.5.
        for [up, down] in [
            [103.0, 99.6],
            [106.0, 99.6],
            [103.2, 103.0],
            [106.0, 103.0],
            [106.0, 103.6],
        ] {
            let [flow, up_slope, down_slope] = group.evaluate(stages(up, down)).unwrap();
            assert!(flow.is_finite() && flow > 0.0, "{up} {down}: {flow}");
            assert!(
                up_slope.is_finite() && down_slope.is_finite(),
                "{up} {down}"
            );
        }
    }
}
