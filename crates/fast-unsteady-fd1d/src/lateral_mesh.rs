//! Materialized cross-section and face-point connectivity for lateral weirs.

use crate::Refusal;
use crate::assemble::Assembler;
use crate::model::Model;
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_linalg::hec_skyline::SkylineSystem;

const ATTRIBUTES: &str = "Geometry/Structures/Attributes";
const DEFAULT: &str = "Geometry/Structures/Default Weir Connectivity";
const OVERRIDE: &str = "Geometry/Structures/User Defined Weir Connectivity";
const TABLES: &str = "Geometry/Structures/Table Info";
const PROFILE: &str = "Geometry/Structures/Profile Data";
const SCHEMATIC: &str = "Geometry/GeomPreprocess/NODE2ICS";

#[derive(Debug, Clone)]
pub struct LateralMesh {
    pub name: String,
    pub area: String,
    /// Zero-based schematic node, distinct from the hydraulic cross-section index.
    pub node: usize,
    pub coefficient: f32,
    pub maximum_submergence: f32,
    /// Native saved segment boundaries.
    pub stations: Vec<f32>,
    /// River section and station pairs on the default output map.
    pub output_headwater: Vec<(usize, f32)>,
    pub report_station: f32,
    pub headwater_sections: Vec<usize>,
    pub headwater_stations: Vec<f32>,
    pub tailwater_points: Vec<usize>,
    pub tailwater_stations: Vec<f32>,
    pub pieces: Vec<LateralPiece>,
    /// Evaluate each crest piece whole instead of splitting it at its tailwater midpoint.
    /// Pieces are evaluated whole when 1D-2D sweeps are configured and as midpoint halves
    /// otherwise.
    pub whole_pieces: bool,
}

#[derive(Debug, Clone)]
pub struct LateralPiece {
    pub station: [f32; 2],
    /// Crest elevations from the native crest-table chord at each piece endpoint.
    pub crest: [f32; 2],
    /// Native crest-table chord `[slope, intercept]` for the table interval holding this piece.
    pub line: [f32; 2],
    /// Elevations of the two crest-table rows that bracket this piece. The pre-check in
    /// `weir_calls` compares stages with these; the weir call itself uses `line`.
    pub crest_ends: [f32; 2],
    pub headwater_ends: [usize; 2],
    /// Downstream interpolation fraction at each piece endpoint.
    pub headwater_weights: [f32; 2],
    pub tailwater_points: [usize; 2],
    /// Index in the saved segments, which can contain several hydraulic pieces.
    pub segment: usize,
}

impl LateralPiece {
    /// Return discharge, the upstream stage derivative and submergence for this crest piece.
    pub fn hydraulics(
        &self,
        stages: &[f32],
        tailwater: Option<f32>,
        coefficient: f32,
    ) -> (f32, f32, f32) {
        let [upstream, downstream] = self.headwater_ends;
        let left = stages[upstream];
        let change = stages[downstream] - left;
        let headwater = self.headwater_weights.map(|weight| left + weight * change);
        crate::lateral_weir::mesh_discharge(
            self.station,
            self.crest,
            headwater,
            tailwater,
            coefficient,
        )
    }
}

/// One native call: the wetted part of a crest piece or of one of its halves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeirCall {
    pub start: f32,
    pub end: f32,
    /// Headwater stage minus chord crest elevation at each call end.
    pub head: [f32; 2],
}

/// The native calls for one crest piece and the stations they report.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeirCalls {
    pub calls: Vec<WeirCall>,
    /// `[start, end]` of each half that passed the native pre-check, after any
    /// wetted-end crossing. Native reports the first start as `Weir Sta US` and the last end
    /// as `Weir Sta DS`.
    pub reported: Vec<[f32; 2]>,
}

/// Native: intersect the water line and crest line through the same two stations.
///
/// Native forms every difference in float32 relative to `(x0, hw0)` and evaluates the
/// intersection in quad precision. The products are exact in float64, so float64 reproduces
/// the float32 result. It returns `None` for parallel lines.
fn water_crest_intersection(x: [f32; 2], water: [f32; 2], crest: [f32; 2]) -> Option<(f32, f32)> {
    let run = f64::from(x[1] - x[0]);
    let rise = f64::from(water[1] - water[0]);
    let below = [crest[0] - water[0], crest[1] - water[0]].map(f64::from);
    let denominator = rise + (below[0] - below[1]);
    if denominator == 0.0 {
        return None;
    }
    let along = if run == 0.0 {
        0.0
    } else {
        ((run * below[0]) / denominator) as f32
    };
    let up = ((rise * below[0]) / denominator) as f32;
    Some((along + x[0], up + water[0]))
}

impl LateralMesh {
    /// Headwater line `[slope, intercept]` of the section pair holding the piece start.
    pub fn water_line(&self, piece: &LateralPiece, stages: &[f32]) -> [f32; 2] {
        let i = self
            .headwater_stations
            .partition_point(|&station| station <= piece.station[0])
            - 1;
        let [x0, x1] = [self.headwater_stations[i], self.headwater_stations[i + 1]];
        let [z0, z1] = piece.headwater_ends.map(|section| stages[section]);
        let slope = (z0 - z1) / (x0 - x1);
        [slope, z0 - x0 * slope]
    }

    /// Midpoint of the tailwater face-point interval holding the piece start.
    pub fn middle(&self, piece: &LateralPiece) -> Option<f32> {
        let j = self
            .tailwater_stations
            .partition_point(|&station| station <= piece.station[0])
            .saturating_sub(1);
        self.tailwater_stations
            .get(j..j + 2)
            .map(|pair| 0.5 * (pair[0] + pair[1]))
    }

    /// Evaluate a crest piece using the headwater line of its source section pair.
    ///
    /// The piece is split at its tailwater midpoint. Each half is evaluated only when it passes
    /// the native pre-check against the piece-end crest elevations.
    pub fn hydraulics(
        &self,
        piece: &LateralPiece,
        stages: &[f32],
        tailwater: Option<f32>,
    ) -> (f32, f32, f32) {
        let line = self.water_line(piece, stages);
        let mut total = (0.0f32, 0.0f32, 0.0f32);
        for x in self.halves(piece) {
            if !self.passes(piece, line, x, tailwater) {
                continue;
            }
            let (q, derivative, ratio) = crate::lateral_weir::mesh_discharge_line(
                x,
                piece.line,
                line,
                tailwater,
                self.coefficient,
                None,
            );
            total = (total.0 + q, total.1 + derivative, total.2.max(ratio));
        }
        total
    }

    /// The piece, or its two halves when the tailwater midpoint lies strictly inside it.
    fn halves(&self, piece: &LateralPiece) -> Vec<[f32; 2]> {
        let [a, b] = piece.station;
        if self.whole_pieces {
            return vec![[a, b]];
        }
        match self.middle(piece).filter(|&m| a < m && m < b) {
            Some(m) => vec![[a, m], [m, b]],
            None => vec![[a, b]],
        }
    }

    /// Native pre-check: the larger headwater or tailwater stage must exceed the
    /// piece-end crest elevation at one end of the half.
    fn passes(
        &self,
        piece: &LateralPiece,
        [slope, intercept]: [f32; 2],
        x: [f32; 2],
        tailwater: Option<f32>,
    ) -> bool {
        let reach = x.map(|x| {
            let stage = slope * x + intercept;
            tailwater.map_or(stage, |tail| stage.max(tail))
        });
        x[1] > x[0] && (reach[0] > piece.crest_ends[0] || reach[1] > piece.crest_ends[1])
    }

    /// Wetted free-flow calls for a crest piece, in station order, as native forms
    /// them after the caller splits the piece at its tailwater midpoint.
    ///
    /// Native first compares each half's larger headwater or tailwater stage at
    /// each end with the piece-end crest elevations, not the half's chord. A half that passes
    /// this pre-check updates the reported stations even when the call then finds it dry.
    pub fn weir_calls(
        &self,
        piece: &LateralPiece,
        stages: &[f32],
        tailwater: Option<f32>,
    ) -> WeirCalls {
        let line = self.water_line(piece, stages);
        let [slope, intercept] = line;
        let mut result = WeirCalls::default();
        for mut x in self.halves(piece) {
            if !self.passes(piece, line, x, tailwater) {
                continue;
            }
            let mut water = x.map(|x| slope * x + intercept);
            let mut crest = x.map(|x| piece.line[0] * x + piece.line[1]);
            if water[0] <= crest[0] && water[1] <= crest[1] {
                result.reported.push(x);
                continue;
            }
            if (water[0] < crest[0] || water[1] < crest[1])
                && let Some((station, stage)) = water_crest_intersection(x, water, crest)
            {
                let end = usize::from(crest[0] <= water[0]);
                x[end] = station;
                water[end] = stage;
                crest[end] = stage;
            }
            result.reported.push(x);
            result.calls.push(WeirCall {
                start: x[0],
                end: x[1],
                head: [water[0] - crest[0], water[1] - crest[1]],
            });
        }
        result
    }
}

#[derive(Default)]
struct Connectivity {
    headwater: Vec<(String, f32)>,
    tailwater: Vec<(String, f32)>,
}

pub(crate) fn assemble(
    model: &Model,
    assembler: &Assembler,
    system: &mut SkylineSystem,
    theta: f32,
    tailwater: &[Vec<Option<f32>>],
    transfers: &mut [Vec<f32>],
) {
    let mut segments = vec![[0.0f32; 2]; model.net.nodes];
    for ((weir, tailwater), transfers) in model.mesh_laterals.iter().zip(tailwater).zip(transfers) {
        for ((piece, &tail), transfer) in weir.pieces.iter().zip(tailwater).zip(transfers) {
            let upstream = piece.headwater_ends[0];
            let (q, slope, _) = weir.hydraulics(piece, &assembler.z, tail);
            *transfer = q;
            segments[upstream][0] += q;
            segments[upstream][1] += slope;
        }
    }
    let half_stability = 0.5 * model.mesh_lateral_stability;
    for (section, [q, slope]) in segments.into_iter().enumerate() {
        if q != 0.0 || slope != 0.0 {
            let row = model.net.col_z(section);
            let dx = assembler.segment_length(model, section);
            system.rhs[row - 1] -= q / dx;
            let diagonal = (slope * half_stability) * theta / dx;
            for slot in assembler.continuity_stage_slots(section) {
                system.a[slot] += diagonal;
            }
        }
    }
}

fn unsupported(detail: impl Into<String>) -> Refusal {
    Refusal::unsupported("structure.lateral_to_2d", detail, "P4C")
}

fn index(value: f64, key: &str) -> Result<usize, Refusal> {
    if !value.is_finite() || value < 0.0 || value > i32::MAX as f64 || value.fract() != 0.0 {
        return Err(Refusal::invalid(format!("invalid {key} index: {value}")));
    }
    Ok(value as usize)
}

fn connectivity(h: &H5, path: &str, count: usize) -> Result<Vec<Connectivity>, Refusal> {
    let side = h.compound_strings(path, &["HW/TW", "RS/FP"])?;
    let structure = h.compound_number(path, "SID")?;
    let stations = h.compound_f32(path, "Station")?;
    let mut result: Vec<_> = (0..count).map(|_| Connectivity::default()).collect();
    for ((fields, sid), station) in side.into_iter().zip(structure).zip(stations) {
        let row = result
            .get_mut(index(sid, "connectivity SID")?)
            .ok_or_else(|| Refusal::invalid(format!("{path}: unknown structure {sid}")))?;
        let points = match fields[0].as_str() {
            "HW" => &mut row.headwater,
            "TW" => &mut row.tailwater,
            side => return Err(Refusal::invalid(format!("{path}: invalid side {side:?}"))),
        };
        points.push((fields[1].clone(), station));
    }
    Ok(result)
}

fn covers<T>(points: &[(T, f32)], first: f32, last: f32) -> bool {
    points.len() >= 2
        && points.iter().all(|(_, station)| station.is_finite())
        && points.windows(2).all(|pair| pair[0].1 < pair[1].1)
        && points[0].1 <= first
        && points[points.len() - 1].1 >= last
}

fn headwater_sections(
    points: &[(String, f32)],
    reach: &[String],
    xs: &[[String; 4]],
) -> Result<Vec<(usize, f32)>, Refusal> {
    points
        .iter()
        .map(|(rs, station)| {
            xs.iter()
                .position(|section| section[..2] == *reach && section[2] == *rs)
                .map(|section| (section, *station))
                .ok_or_else(|| Refusal::invalid(format!("unknown lateral cross section {rs:?}")))
        })
        .collect()
}

fn insert_cuts(cuts: &mut Vec<f32>, stations: impl Iterator<Item = f32>, first: f32, last: f32) {
    cuts.extend(stations.filter(|&station| first < station && station < last));
    cuts.sort_unstable_by(f32::total_cmp);
    cuts.dedup();
}

/// Native: elevation at `x` between `(x1, y1)` and `(x2, y2)`.
fn interp_linear(x1: f32, x2: f32, x: f32, y1: f32, y2: f32) -> f32 {
    if x2 == x1 {
        return (y1 + y2) * 0.5;
    }
    (((x2 - x) * (y2 - y1)) / (x1 - x2)) + y2
}

/// Build the crest table that native assembles before the run.
///
/// Starting from the centerline profile, it inserts the interior default headwater stations
/// and then the interior tailwater stations one at a time. Each new elevation is interpolated
/// between the current neighbors, so earlier rounded insertions feed later ones.
fn native_crest_table(crest: &[[f32; 2]], headwater: &[f32], tailwater: &[f32]) -> Vec<[f32; 2]> {
    let mut table = crest.to_vec();
    let interior = |list: &[f32]| {
        list.get(1..list.len().saturating_sub(1))
            .unwrap_or(&[])
            .to_vec()
    };
    for station in interior(headwater).into_iter().chain(interior(tailwater)) {
        if table.iter().any(|row| row[0] == station) {
            continue;
        }
        let k = table.partition_point(|row| row[0] < station);
        if k == 0 || k == table.len() {
            continue;
        }
        let [[x1, y1], [x2, y2]] = [table[k - 1], table[k]];
        table.insert(k, [station, interp_linear(x1, x2, station, y1, y2)]);
    }
    table
}

/// Native chord through consecutive crest-table points, and those points'
/// elevations.
fn table_line(table: &[[f32; 2]], station: f32) -> ([f32; 2], [f32; 2]) {
    let i = table
        .partition_point(|row| row[0] <= station)
        .clamp(1, table.len() - 1)
        - 1;
    let [[x1, y1], [x2, y2]] = [table[i], table[i + 1]];
    let slope = (y1 - y2) / (x1 - x2);
    ([slope, y1 - slope * x1], [y1, y2])
}

fn split_crest(
    crest: &[[f32; 2]],
    stations: &[f32],
    headwater: &[(usize, f32)],
    tailwater: &[(usize, f32)],
    default_headwater: &[f32],
) -> Vec<LateralPiece> {
    let tailwater_stations: Vec<f32> = tailwater.iter().map(|point| point.1).collect();
    let table = native_crest_table(crest, default_headwater, &tailwater_stations);
    let first = stations[0];
    let last = stations[stations.len() - 1];
    let mut cuts = stations.to_vec();
    insert_cuts(
        &mut cuts,
        crest
            .iter()
            .map(|row| row[0])
            .chain(headwater.iter().map(|point| point.1)),
        first,
        last,
    );
    cuts.windows(2)
        .map(|cut| {
            let station = [cut[0], cut[1]];
            let left = station[0];
            let (line, crest_ends) = table_line(&table, left);
            let hw = headwater.partition_point(|point| point.1 <= left) - 1;
            let [(i, x0), (j, x1)] = [headwater[hw], headwater[hw + 1]];
            let tw = tailwater.partition_point(|point| point.1 <= left) - 1;
            LateralPiece {
                station,
                crest: station.map(|x| line[0] * x + line[1]),
                line,
                crest_ends,
                headwater_ends: [i, j],
                headwater_weights: station.map(|x| (x - x0) / (x1 - x0)),
                tailwater_points: [tailwater[tw].0, tailwater[tw + 1].0],
                segment: stations.partition_point(|&value| value <= left) - 1,
            }
        })
        .collect()
}

pub(crate) fn read(
    bundle: &Bundle,
    xs: &[[String; 4]],
    schematic_is_section: impl Fn(usize) -> bool,
) -> Result<Vec<LateralMesh>, Refusal> {
    let h = &bundle.h5;
    let Some(shape) = h.shape(ATTRIBUTES)? else {
        return Ok(Vec::new());
    };
    let &[count] = shape.as_slice() else {
        return Err(Refusal::invalid(
            "invalid lateral structure attributes shape",
        ));
    };
    if count == 0 {
        return Ok(Vec::new());
    }
    if h.exists("Plan Data/Breach Data")? {
        return Err(unsupported("active breach data in lateral-to-2D plan"));
    }

    let count = usize::try_from(count).map_err(|_| Refusal::invalid("too many structures"))?;
    let names = h.compound_strings(
        ATTRIBUTES,
        &[
            "Type",
            "Mode",
            "US Type",
            "DS Type",
            "Weir Shape",
            "River",
            "Reach",
            "RS",
            "US River",
            "US Reach",
            "US RS",
            "DS SA/2D",
        ],
    )?;
    let area = h.compound_strings("Geometry/2D Flow Areas/Attributes", &["Name"])?;
    if area.len() != 1 || area[0][0].is_empty() {
        return Err(unsupported(
            "lateral exchange requires a single named 2D area",
        ));
    }
    let forbidden = [
        "Gate Groups",
        "Culvert Groups",
        "Culverts Flap Gates",
        "Use 2D for Overflow",
        "Use Velocity into 2D",
        "Use RC Family",
        "Use Override HTabIBCurves",
        "LW Span Multiple",
    ];
    for field in forbidden {
        if h.compound_number(ATTRIBUTES, field)?
            .iter()
            .any(|&value| value != 0.0)
        {
            return Err(unsupported(format!("active lateral control {field}")));
        }
    }
    if h.compound_number(ATTRIBUTES, "Use WS for Weir Reference")?
        .iter()
        .any(|&value| value != 1.0)
        || h.compound_f32(ATTRIBUTES, "Hagers Weir Coef")?
            .iter()
            .any(|value| !value.is_nan())
        || h.compound_f32(ATTRIBUTES, "Pilot Flow")?
            .iter()
            .any(|&value| !value.is_nan() && value != 0.0)
    {
        return Err(unsupported(
            "lateral exchange requires a water-surface-referenced plain weir",
        ));
    }
    let nodes = h.compound_number(ATTRIBUTES, "SNN ID")?;
    let coefficients = h.compound_f32(ATTRIBUTES, "Weir Coef")?;
    let submergence = h.compound_f32(ATTRIBUTES, "Weir Max Submergence")?;
    let override_hw = h.compound_number(ATTRIBUTES, "Use Override HW Connectivity")?;
    let override_tw = h.compound_number(ATTRIBUTES, "Use Override TW Connectivity")?;
    if override_hw
        .iter()
        .chain(&override_tw)
        .any(|&value| value != 0.0 && value != 1.0)
    {
        return Err(Refusal::invalid(
            "invalid lateral connectivity override flag",
        ));
    }
    let default = connectivity(h, DEFAULT, count)?;
    let overrides = override_hw
        .iter()
        .chain(&override_tw)
        .any(|&value| value == 1.0)
        .then(|| connectivity(h, OVERRIDE, count))
        .transpose()?;
    let start = h.compound_number(TABLES, "Centerline Profile (Index)")?;
    let length = h.compound_number(TABLES, "Centerline Profile (Count)")?;
    if start.len() != count || length.len() != count || names.len() != count {
        return Err(Refusal::invalid(
            "lateral metadata does not match the structure count",
        ));
    }
    let (shape, profile) = h.f32_array(PROFILE)?;
    if !matches!(shape.as_slice(), [_, 2]) {
        return Err(Refusal::invalid("invalid lateral crest profile shape"));
    }
    let crest_table = profile.as_chunks::<2>().0;
    let (ibc_shape, node2ibc) = h.i32_array(&format!("{SCHEMATIC}/NODE2IBC"))?;
    let (ics_shape, node2ics) = h.i32_array(&format!("{SCHEMATIC}/NODE2ICS"))?;
    if ibc_shape.len() != 1 || ibc_shape != ics_shape {
        return Err(Refusal::invalid(
            "inconsistent schematic lateral node tables",
        ));
    }

    let mut result = Vec::with_capacity(count);
    let mut recognized = vec![false; node2ibc.len()];
    for (id, fields) in names.iter().enumerate() {
        if fields[..5] != ["Lateral", "Weir/Gate/Culverts", "XS", "2D", "Broad Crested"]
            || fields[11] != area[0][0]
            || fields[5..7] != fields[8..10]
        {
            return Err(unsupported(format!(
                "unsupported lateral structure {id}: {fields:?}"
            )));
        }
        let node = index(nodes[id], "SNN ID")?
            .checked_sub(1)
            .filter(|&node| node < node2ibc.len())
            .ok_or_else(|| Refusal::invalid("lateral SNN ID lies outside NODE2IBC"))?;
        if schematic_is_section(node) || recognized[node] || node2ibc[node] != (id + 1) as i32 {
            return Err(unsupported(format!(
                "schematic node {} is not lateral structure {}",
                node + 1,
                id + 1
            )));
        }
        let offset = index(start[id], "centerline profile offset")?;
        let count = index(length[id], "centerline profile count")?;
        let crest = offset
            .checked_add(count)
            .and_then(|end| crest_table.get(offset..end))
            .filter(|rows| rows.len() >= 2)
            .ok_or_else(|| Refusal::invalid("invalid lateral crest profile range"))?;
        let first = crest[0][0];
        let last = crest[crest.len() - 1][0];
        if first >= last
            || crest.iter().flatten().any(|value| !value.is_finite())
            || crest.windows(2).any(|row| row[0][0] > row[1][0])
        {
            return Err(Refusal::invalid("invalid lateral crest profile"));
        }

        let default = &default[id];
        let hw_points = if override_hw[id] == 1.0 {
            &overrides.as_ref().unwrap()[id].headwater
        } else {
            &default.headwater
        };
        let tw_points = if override_tw[id] == 1.0 {
            &overrides.as_ref().unwrap()[id].tailwater
        } else {
            &default.tailwater
        };
        if !covers(&default.headwater, first, last)
            || !covers(hw_points, first, last)
            || !covers(tw_points, first, last)
        {
            return Err(unsupported(
                "lateral connectivity does not cover the crest on both sides",
            ));
        }
        // A station-only HW override retains the default section axis in the native FD exchange.
        let same_sections = hw_points
            .iter()
            .map(|point| &point.0)
            .eq(default.headwater.iter().map(|point| &point.0));
        let source = if same_sections {
            &default.headwater
        } else {
            hw_points
        };
        let headwater = headwater_sections(source, &fields[8..10], xs)?;
        if headwater.windows(2).any(|pair| pair[0].0 + 1 != pair[1].0)
            || xs[headwater[0].0][2] != fields[10]
            || node2ics[node] != (headwater[0].0 + 1) as i32
        {
            return Err(unsupported(
                "lateral headwater sections do not match the schematic alias",
            ));
        }
        let tailwater = tw_points
            .iter()
            .map(|(point, station)| {
                point
                    .parse::<usize>()
                    .map(|point| (point, *station))
                    .map_err(|_| {
                        Refusal::invalid(format!(
                            "invalid lateral tailwater face-point ID {point:?}"
                        ))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if tailwater.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(Refusal::invalid("repeated lateral tailwater face point"));
        }
        let coefficient = coefficients[id];
        let maximum_submergence = submergence[id];
        if !coefficient.is_finite()
            || coefficient <= 0.0
            || !(0.0 < maximum_submergence && maximum_submergence <= 1.0)
        {
            return Err(Refusal::invalid(
                "invalid lateral weir coefficient or maximum submergence",
            ));
        }

        // Saved segment boundaries use the completed default HW axis.
        let mut stations = vec![first, last];
        insert_cuts(
            &mut stations,
            default
                .headwater
                .iter()
                .map(|point| point.1)
                .chain(tailwater.iter().map(|point| point.1)),
            first,
            last,
        );
        let default_stations: Vec<f32> = default.headwater.iter().map(|point| point.1).collect();
        let pieces = split_crest(crest, &stations, &headwater, &tailwater, &default_stations);
        let output_headwater = headwater_sections(&default.headwater, &fields[8..10], xs)?;
        let report_station = crest.iter().min_by(|a, b| a[1].total_cmp(&b[1])).unwrap()[0];
        let (headwater_sections, headwater_stations) = headwater.into_iter().unzip();
        let (tailwater_points, tailwater_stations) = tailwater.into_iter().unzip();
        result.push(LateralMesh {
            name: fields[5..8].join(" "),
            area: fields[11].clone(),
            node,
            coefficient,
            maximum_submergence,
            stations,
            output_headwater,
            report_station,
            headwater_sections,
            headwater_stations,
            tailwater_points,
            tailwater_stations,
            pieces,
            whole_pieces: false,
        });
        recognized[node] = true;
    }
    if node2ibc
        .iter()
        .zip(recognized)
        .any(|(&kind, recognized)| kind != 0 && !recognized)
    {
        return Err(unsupported(
            "unrecognized internal boundary in lateral-to-2D plan",
        ));
    }
    Ok(result)
}
