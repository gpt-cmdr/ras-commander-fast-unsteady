//! Geometry-completed layout of an SA/2D connection between two 2D flow areas.
//!
//! Native keeps an independent perimeter face-point map on each side. The saved segment axis
//! merges both maps' interior stations inside the centerline profile, and each segment and gate
//! opening reports the perimeter cell that holds its start on each side.

mod culvert;

use crate::breach::{Input, Opening, Progress};
use crate::coupling::dry_weir_variables;
use crate::geometry::{FlowArea, Geometry};
use crate::plan_gravity::plan_two_g;
use crate::same_mesh_link::{GateCoefficients, lowest_run_middle};
use crate::weir_connectivity::WeirConnectivityTable;
use fast_unsteady_bundle::{Bundle, ruleset::RuleSet};
use fast_unsteady_results::twod::{BreachRow, MeshLinkGeometry, MeshLinkSample};

use culvert::CulvertFlows;
pub(crate) use culvert::Culverts;

const STRUCTURES: &str = "Geometry/Structures";
const PROFILE: &str = "Geometry/Structures/Profile Data";
const TABLES: &str = "Geometry/Structures/Table Info";
const GATES: &str = "Geometry/Structures/Gate Groups/Attributes";
const OPENINGS: &str = "Geometry/Structures/Gate Groups/Openings/Attributes";

/// `Weir Shape` of a broad crest; the other form is `Ogee`.
const BROAD_CRESTED: &str = "Broad Crested";

/// Recorded as an unqualified feature by a 2D solve with [`TWO_MESH_CREST_LAWS_ENV`] on.
pub const TWO_MESH_CREST_LAWS_FEATURE: &str = "output.two_mesh_crest_laws_unverified";

/// Refusal key for a two-mesh crest below the cells it joins.
pub const CREST_BELOW_CELLS_KEY: &str = "geometry.sa_2d_crest_below_cells";

/// Switch for two-mesh crest forms that no HEC-RAS result has been compared with (assumptions).
/// Off by default; off keeps the qualified dam form's values.
pub const TWO_MESH_CREST_LAWS_ENV: &str = "FAST_UNSTEADY_TWO_MESH_CREST_LAWS";

/// Switch for the run-time stop on a two-mesh crest piece that is dry on the head-water side
/// under a wet tail-water line above the crest. Off by default: the piece computes zero flow.
/// Whether the stop can fire in a verified run is not shown.
pub const TWO_MESH_DRY_HEAD_STOP_ENV: &str = "FAST_UNSTEADY_TWO_MESH_DRY_HEAD_STOP";

/// Whether [`TWO_MESH_CREST_LAWS_ENV`] admits those forms.
pub fn two_mesh_crest_laws_from_env() -> Result<bool, String> {
    env_switch(TWO_MESH_CREST_LAWS_ENV)
}

/// An environment switch: unset, empty or `0` is off and `1` is on; anything else is an error.
pub(crate) fn env_switch(name: &str) -> Result<bool, String> {
    let value = std::env::var_os(name);
    match value.as_deref().map(std::ffi::OsStr::to_str) {
        None | Some(Some("" | "0")) => Ok(false),
        Some(Some("1")) => Ok(true),
        Some(_) => Err(format!("{name} must be 0 or 1")),
    }
}

/// One side of the connection: ordered perimeter face points and the cell behind each face.
#[derive(Debug, Clone, PartialEq)]
pub struct ConnectionSide {
    pub area: usize,
    pub face_points: Vec<usize>,
    pub stations: Vec<f32>,
    /// Perimeter face between consecutive face points.
    pub faces: Vec<usize>,
    /// Physical cell behind each perimeter face.
    pub cells: Vec<usize>,
    /// Minimum elevation of each of those cells.
    pub cell_inverts: Vec<f32>,
    /// Mesh face that sets each face-point stage: the interior face between the two perimeter
    /// cells, or at a map end the perimeter face outside the map. `None` where the mesh has no
    /// such face, which only [`read_side_with_gaps`] admits.
    pub point_faces: Vec<Option<usize>>,
    /// Physical cells of each point face.
    pub point_face_cells: Vec<Vec<usize>>,
    /// Minimum elevation of each point face; infinite without one.
    pub point_face_inverts: Vec<f32>,
    /// Minimum elevation of the physical cells of each point face.
    pub point_face_cell_inverts: Vec<Vec<f32>>,
}

impl ConnectionSide {
    /// Index of the face interval that holds `station`, clamped to the map.
    pub fn interval(&self, station: f32) -> usize {
        self.stations
            .partition_point(|&value| value <= station)
            .clamp(1, self.stations.len() - 1)
            - 1
    }

    /// Every face point and face-interval midpoint, in order.
    fn breaks(&self) -> Vec<f32> {
        let mut breaks = Vec::new();
        for pair in self.stations.windows(2) {
            breaks.push(pair[0]);
            breaks.push((pair[0] + pair[1]) * 0.5);
        }
        breaks.push(self.stations[self.stations.len() - 1]);
        breaks
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GateOpening {
    pub name: String,
    pub station: f32,
    pub headwater_cell: usize,
    pub tailwater_cell: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GateGroup {
    pub name: String,
    pub width: f32,
    pub height: f32,
    pub invert: f32,
    pub sluice_coefficient: f32,
    pub orifice_coefficient: f32,
    pub weir_coefficient: f32,
    /// The group's spillway is broad-crested.
    pub broad_crested: bool,
    /// Twice the plan's gravity, in float32 (`plan_gravity`).
    pub two_g: f32,
    pub openings: Vec<GateOpening>,
}

impl GateGroup {
    fn coefficients(&self) -> GateCoefficients {
        GateCoefficients {
            width: self.width,
            sluice_coefficient: self.sluice_coefficient,
            orifice_coefficient: self.orifice_coefficient,
            weir_coefficient: self.weir_coefficient,
            broad_crested: self.broad_crested,
            two_g: self.two_g,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MeshConnection {
    pub name: String,
    pub node_pointer: i32,
    pub ruleset: RuleSet,
    pub headwater: ConnectionSide,
    pub tailwater: ConnectionSide,
    /// Centerline crest profile `[station, elevation]`.
    pub crest: Vec<[f32; 2]>,
    pub weir_coefficient: f32,
    pub weir_shape: String,
    pub design_head: f32,
    pub maximum_submergence: f32,
    /// The plan's 1D-2D weir submergence decay exponent, applied to the crest's submergence
    /// factor.
    pub weir_decay_exponent: f32,
    /// Saved `HW TW Segments/HW TW Station`.
    pub segment_stations: Vec<f32>,
    /// Headwater and tailwater cell of each saved segment.
    pub segment_cells: Vec<[usize; 2]>,
    pub gates: Vec<GateGroup>,
    pub(crate) culverts: Option<Culverts>,
    /// [`TWO_MESH_CREST_LAWS_ENV`] is on.
    pub crest_laws: bool,
    /// [`TWO_MESH_DRY_HEAD_STOP_ENV`] is on.
    pub dry_head_stop: bool,
}

impl MeshConnection {
    /// Read every Weir/Gate/Culverts connection whose two sides are different 2D areas.
    pub fn read_all(bundle: &Bundle, geometry: &Geometry) -> Result<Vec<Self>, String> {
        let h = &bundle.h5;
        let attributes = format!("{STRUCTURES}/Attributes");
        if !h.exists(&attributes)? {
            return Ok(Vec::new());
        }
        let two_g = plan_two_g(h)?;
        let fields = h.compound_strings(
            &attributes,
            &[
                "Type",
                "Mode",
                "US Type",
                "US SA/2D",
                "DS Type",
                "DS SA/2D",
                "Weir Shape",
                "Connection",
            ],
        )?;
        let number = |field| h.compound_number(&attributes, field);
        let real = |field| h.compound_f32(&attributes, field);
        let connectivity = WeirConnectivityTable::read(bundle)?;
        let ruleset = bundle.summary.ruleset.unwrap_or(RuleSet::Hecras70);
        let crest_laws = two_mesh_crest_laws_from_env()?;
        let dry_head_stop = env_switch(TWO_MESH_DRY_HEAD_STOP_ENV)?;
        let (shape, profile) = h.f32_array(PROFILE)?;
        if !matches!(shape.as_slice(), [_, 2]) {
            return Err(format!("{PROFILE}: expected station-elevation rows"));
        }
        let profile = profile.as_chunks::<2>().0;
        let profile_start = h.compound_number(TABLES, "Centerline Profile (Index)")?;
        let profile_count = h.compound_number(TABLES, "Centerline Profile (Count)")?;
        let gate_rows = if h.exists(GATES)? {
            h.compound_strings(GATES, &["Name"])?
        } else {
            Vec::new()
        };
        let gate_structure = if gate_rows.is_empty() {
            Vec::new()
        } else {
            h.compound_number(GATES, "Structure ID")?
        };
        let gate_field = |field| {
            if gate_rows.is_empty() {
                Ok(Vec::new())
            } else {
                h.compound_f32(GATES, field)
            }
        };
        let [widths, heights, inverts, sluice, orifice, weir] = [
            "Width",
            "Height",
            "Invert",
            "Sluice Coef",
            "Orifice Coef",
            "Weir Coef",
        ]
        .map(gate_field);
        let (widths, heights, inverts, sluice) = (widths?, heights?, inverts?, sluice?);
        // Only the switch path uses these three; without it a geometry that lacks them still reads.
        let (orifice, weir) = if crest_laws {
            (orifice?, weir?)
        } else {
            (orifice.unwrap_or_default(), weir.unwrap_or_default())
        };
        let gate_shapes = if gate_rows.is_empty() {
            Vec::new()
        } else {
            h.compound_strings(GATES, &["Spillway Shape"])
                .unwrap_or_default()
        };
        let (opening_names, opening_ids, opening_stations) = if h.exists(OPENINGS)? {
            (
                h.compound_strings(OPENINGS, &["Name"])?,
                [
                    h.compound_number(OPENINGS, "Structure ID")?,
                    h.compound_number(OPENINGS, "Gate Group ID")?,
                ],
                h.compound_f32(OPENINGS, "Station")?,
            )
        } else {
            (Vec::new(), [Vec::new(), Vec::new()], Vec::new())
        };

        let (coefficients, submergence, design_heads) = (
            real("Weir Coef")?,
            real("Weir Max Submergence")?,
            real("Weir Design EG Head")?,
        );
        let nodes = number("SNN ID")?;
        let culvert_groups = number("Culvert Groups")?;
        let weir_decay_exponent = weir_decay_exponent(bundle)?;
        let mut result = Vec::new();
        for (id, item) in fields.iter().enumerate() {
            if item[0] != "Connection"
                || item[1] != "Weir/Gate/Culverts"
                || item[2] != "2D"
                || item[4] != "2D"
                || item[3] == item[5]
            {
                continue;
            }
            let name = item[7].clone();
            let area = |side: &str| {
                geometry
                    .areas
                    .iter()
                    .position(|area| area.name == side)
                    .ok_or_else(|| format!("{name}: unknown mesh side {side:?}"))
            };
            let side = |tag: &str, area: usize| -> Result<ConnectionSide, String> {
                let rows = connectivity.side(id, &name, tag)?;
                read_side(&name, tag, area, &geometry.areas[area], &rows)
            };
            let headwater = side("HW", area(&item[3])?)?;
            let tailwater = side("TW", area(&item[5])?)?;

            let offset = usize::try_from(profile_start[id] as i64)
                .map_err(|_| format!("{name}: invalid centerline profile offset"))?;
            let count = usize::try_from(profile_count[id] as i64)
                .map_err(|_| format!("{name}: invalid centerline profile count"))?;
            let crest = offset
                .checked_add(count)
                .and_then(|end| profile.get(offset..end))
                .filter(|rows| rows.len() >= 2)
                .ok_or_else(|| format!("{name}: invalid centerline profile range"))?
                .to_vec();
            if crest.iter().flatten().any(|value| !value.is_finite())
                || crest.windows(2).any(|row| row[1][0] < row[0][0])
                || crest[0][0] >= crest[crest.len() - 1][0]
            {
                return Err(format!("{name}: invalid centerline profile"));
            }

            // The saved segment axis spans the centerline profile and cuts at every interior
            // station of either perimeter map.
            let [first, last] = [crest[0][0], crest[crest.len() - 1][0]];
            let mut segment_stations = vec![first, last];
            segment_stations.extend(
                headwater
                    .stations
                    .iter()
                    .chain(&tailwater.stations)
                    .copied()
                    .filter(|&station| first < station && station < last),
            );
            segment_stations.sort_unstable_by(f32::total_cmp);
            segment_stations.dedup();
            let segment_cells = segment_stations[..segment_stations.len() - 1]
                .iter()
                .map(|&station| {
                    [
                        headwater.cells[headwater.interval(station)],
                        tailwater.cells[tailwater.interval(station)],
                    ]
                })
                .collect();

            let mut gates = Vec::new();
            for (group, row) in gate_rows.iter().enumerate() {
                if gate_structure[group] != id as f64 {
                    continue;
                }
                let openings = opening_names
                    .iter()
                    .zip(&opening_stations)
                    .enumerate()
                    .filter(|&(k, _)| {
                        opening_ids[0][k] == id as f64 && opening_ids[1][k] == gates.len() as f64
                    })
                    .map(|(_, (opening, &station))| GateOpening {
                        name: opening[0].clone(),
                        station,
                        headwater_cell: headwater.cells[headwater.interval(station)],
                        tailwater_cell: tailwater.cells[tailwater.interval(station)],
                    })
                    .collect::<Vec<_>>();
                if openings.is_empty() {
                    return Err(format!("{name}: gate group {} has no openings", row[0]));
                }
                gates.push(GateGroup {
                    name: row[0].clone(),
                    width: widths[group],
                    height: heights[group],
                    invert: inverts[group],
                    sluice_coefficient: sluice[group],
                    orifice_coefficient: orifice.get(group).copied().unwrap_or(0.0),
                    weir_coefficient: weir.get(group).copied().unwrap_or(0.0),
                    broad_crested: gate_shapes
                        .get(group)
                        .is_some_and(|shape| shape[0] == "Broad Crested"),
                    two_g,
                    openings,
                });
            }
            let culverts = if culvert_groups[id] != 0.0 {
                Some(Culverts::read(
                    bundle,
                    geometry,
                    &name,
                    id,
                    [&headwater, &tailwater],
                    0.5 * two_g,
                )?)
            } else {
                None
            };
            result.push(MeshConnection {
                name,
                node_pointer: i32::try_from(nodes[id] as i64)
                    .map_err(|_| "connection node pointer exceeds int32")?,
                ruleset,
                headwater,
                tailwater,
                crest,
                weir_coefficient: coefficients[id],
                weir_shape: item[6].clone(),
                design_head: design_heads[id],
                maximum_submergence: submergence[id],
                weir_decay_exponent,
                segment_stations,
                segment_cells,
                gates,
                culverts,
                crest_laws,
                dry_head_stop,
            });
        }
        Ok(result)
    }
}

/// One crest piece, in the order native reports them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrestPiece {
    pub start: f32,
    pub end: f32,
    /// Crest elevation at the piece start and end.
    pub crest: [f32; 2],
    /// Headwater and tailwater face intervals that hold the piece start.
    pub headwater: usize,
    pub tailwater: usize,
}

/// One wetted crest piece of an exchange, as clipped at the crest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WetPiece {
    pub piece: CrestPiece,
    /// Weir coefficient: the crest's, or the breach's in an open breach.
    pub coefficient: f32,
    pub discharge: f32,
    /// Wetted start and end stations.
    pub stations: [f32; 2],
    /// Headwater stage at the wetted start and end.
    pub water: [f32; 2],
    pub mean_head: f32,
    pub mean_tail: f32,
    /// Tailwater line at the wetted start and end.
    pub tail: [f32; 2],
    /// Crest elevation at the wetted start and end.
    pub sill: [f32; 2],
}

/// Face transfers and totals of one two-mesh connection evaluation.
#[derive(Debug, Clone, Default)]
pub struct MeshExchange {
    /// Signed inflow into each headwater perimeter face (negative leaves the mesh).
    pub headwater: Vec<(usize, f64)>,
    /// Inflow into each tailwater perimeter face.
    pub tailwater: Vec<(usize, f64)>,
    /// Wetted connection area per headwater and tailwater face (gate openings and crest).
    pub headwater_areas: Vec<(usize, f32)>,
    pub tailwater_areas: Vec<(usize, f32)>,
    pub gate_cfs: f32,
    /// What the culvert barrels move.
    pub(crate) culverts: CulvertFlows,
    pub weir_cfs: f32,
    /// Transfer the headwater area books as outflow: the crest transfers of the headwater
    /// faces summed in float32, in face order, then the gate flow added (BaldEagle p18 Upper, 12,480 of 12,480 captured Windows 7.0.2 steps).
    pub headwater_cfs: f32,
    /// Each wetted crest piece with its discharge.
    pub pieces: Vec<WetPiece>,
    /// Gate opening and the headwater and tailwater stages at the first gate centerline.
    pub gate_opening: f32,
    pub gate_stages: [f32; 2],
    pub gate_area: f32,
    /// Station and discharge of each gate opening.
    pub openings: Vec<(f32, f32)>,
    /// Start-of-step stages of the headwater and tailwater perimeter cells.
    pub headwater_cells: Vec<f64>,
    pub tailwater_cells: Vec<f64>,
    /// The breach of a connection that has one, started or not.
    pub(crate) breach: Option<ExchangeBreach>,
    /// Head-water faces that hold a wetted piece of an open breach.
    pub(crate) breach_headwater_faces: Vec<usize>,
}

/// The breach of a two-mesh connection.
#[derive(Debug)]
pub(crate) struct MeshBreach {
    pub(crate) input: Input,
    /// Elevation of the level crest the breach is cut into.
    top: f32,
    /// [`MeshConnection::breaks`].
    breaks: Vec<f32>,
}

impl MeshBreach {
    /// Refuses a breach whose full cut does not lie on one level part of an ogee crest.
    pub(crate) fn new(input: Input, connection: &MeshConnection) -> Result<Self, String> {
        let crest = &connection.crest;
        let invalid = || {
            format!(
                "{}: a two-mesh breach requires an ogee crest that is level over the full cut",
                connection.name
            )
        };
        let top = crest
            .windows(2)
            .find(|span| span[0][0] < input.station && input.station <= span[1][0])
            .ok_or_else(invalid)?[0][1];
        let input = input.with_crest(top);
        let last = input.growth;
        let reach_left = 0.5 * last.final_width + last.left_slope * (top - last.final_invert);
        let reach_right = 0.5 * last.final_width + last.right_slope * (top - last.final_invert);
        let [lo, hi] = [input.station - reach_left, input.station + reach_right];
        let level = crest
            .windows(2)
            .filter(|span| span[0][0] < hi && span[1][0] > lo)
            .all(|span| span[0][1] == top && span[1][1] == top);
        if connection.weir_shape != "Ogee"
            || top <= input.pipe_center()
            || lo < crest[0][0]
            || hi > crest[crest.len() - 1][0]
            || !level
        {
            return Err(invalid());
        }
        Ok(Self {
            input,
            top,
            breaks: connection.breaks(),
        })
    }
}

/// What one exchange does through the breach.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExchangeBreach {
    pub(crate) progress: Progress,
    station: f32,
    opening: Option<Opening>,
    /// Head and tail water at the breach station.
    heads: [f32; 2],
    discharge: f32,
    area: f32,
}

impl MeshExchange {
    /// Flow of the gates, or of the culverts of a connection without gates.
    pub(crate) fn outlet_cfs(&self) -> f32 {
        if self.culverts.rows.is_empty() {
            self.gate_cfs
        } else {
            self.culverts.total()
        }
    }

    /// Flow of a piping breach. The flow of an open one is in `weir_cfs`.
    pub(crate) fn pipe_cfs(&self) -> f32 {
        self.breach
            .filter(|breach| breach.opening.is_some_and(|opening| opening.top.is_some()))
            .map_or(0.0, |breach| breach.discharge)
    }

    /// Add one face-pair transfer, summed in single precision with the previous transfer
    /// when both use the same face pair.
    fn push(groups: &mut Vec<(usize, usize, f32, f32)>, hw: usize, tw: usize, q: f32, area: f32) {
        match groups.last_mut() {
            Some(last) if last.0 == hw && last.1 == tw => {
                last.2 += q;
                last.3 += area;
            }
            _ => groups.push((hw, tw, q, area)),
        }
    }

    /// Add the groups to their perimeter faces and return the float32 sum of the headwater
    /// face transfers in face order. `headwater_area`: the groups' areas count on the
    /// head-water faces too (crest pieces), not only on the tail-water faces (gate openings).
    fn flush(&mut self, groups: Vec<(usize, usize, f32, f32)>, headwater_area: bool) -> f32 {
        // Native accumulates the transfer of each perimeter face in float32 on each side, so
        // two pieces that share a headwater face but not a tailwater face add before they
        // reach the cell (BaldEagle p18 face 58 at 28.77 h).
        let mut sides: [Vec<(usize, f32)>; 2] = [Vec::new(), Vec::new()];
        for &(hw, tw, q, _) in &groups {
            for (side, face) in sides.iter_mut().zip([hw, tw]) {
                match side.iter_mut().find(|(f, _)| *f == face) {
                    Some((_, total)) => *total += q,
                    None => side.push((face, q)),
                }
            }
        }
        let [headwater, tailwater] = sides;
        let headwater_sum = headwater.iter().fold(0.0_f32, |sum, &(_, q)| sum + q);
        self.headwater
            .extend(headwater.into_iter().map(|(f, q)| (f, -f64::from(q))));
        self.tailwater
            .extend(tailwater.into_iter().map(|(f, q)| (f, f64::from(q))));
        for (hw, tw, _, area) in groups {
            for (areas, face, counts) in [
                (&mut self.headwater_areas, hw, headwater_area),
                (&mut self.tailwater_areas, tw, true),
            ] {
                if !counts {
                    continue;
                }
                match areas.iter_mut().find(|(f, _)| *f == face) {
                    Some((_, total)) => *total += area,
                    None => areas.push((face, area)),
                }
            }
        }
        headwater_sum
    }
}

/// Assumption: how far below a cell minimum (ft) a stored crest point lies before it counts.
const CREST_BELOW_TOLERANCE_FT: f32 = 0.005;

impl MeshConnection {
    /// The first crest point that lies more than [`CREST_BELOW_TOLERANCE_FT`] below a cell its
    /// saved segment connects, as `(station, elevation, cell minimum)`. Two retained HEC-RAS
    /// 7.0.2 run logs report such a crest raised to the higher of the two cell minimums.
    pub fn crest_below_cells(&self) -> Option<(f32, f32, f32)> {
        self.segment_stations.windows(2).find_map(|segment| {
            let [first, last] = [segment[0], segment[1]];
            let required = self.headwater.cell_inverts[self.headwater.interval(first)]
                .max(self.tailwater.cell_inverts[self.tailwater.interval(first)]);
            self.crest
                .iter()
                .find(|p| {
                    p[0] >= first && p[0] <= last && p[1] + CREST_BELOW_TOLERANCE_FT < required
                })
                .map(|p| (p[0], p[1], required))
        })
    }

    /// The raised crest for a connection where [`Self::crest_below_cells`] finds a point, by the
    /// rule that two logged HEC-RAS 7.0.2 raises agree with: every stored point of a segment goes
    /// up to the higher of the two cell minimums of the segment, and a point on a segment
    /// boundary takes both neighbours, which makes a step.
    pub fn raised_crest(&self) -> Vec<[f32; 2]> {
        let required: Vec<f32> = self
            .segment_stations
            .windows(2)
            .map(|segment| {
                self.headwater.cell_inverts[self.headwater.interval(segment[0])]
                    .max(self.tailwater.cell_inverts[self.tailwater.interval(segment[0])])
            })
            .collect();
        let segment_of = |count: usize| count.clamp(1, required.len()) - 1;
        let mut raised: Vec<[f32; 2]> = Vec::with_capacity(self.crest.len());
        for (i, &[s, z]) in self.crest.iter().enumerate() {
            // The segments before and after the station; inside a segment they are the same.
            let before = segment_of(self.segment_stations.partition_point(|&b| b < s));
            let after = segment_of(self.segment_stations.partition_point(|&b| b <= s));
            // Of two stored rows at one station the first ends the span on the left and the
            // second starts the span on the right.
            let first = self.crest.get(i + 1).is_some_and(|next| next[0] == s);
            let second = i > 0 && self.crest[i - 1][0] == s;
            let segments = match (first, second) {
                (true, false) => [before, before],
                (false, true) => [after, after],
                _ => [before, after],
            };
            for k in segments {
                let row = [s, z.max(required[k])];
                if raised.last() != Some(&row) {
                    raised.push(row);
                }
            }
        }
        raised
    }

    /// The native crest piece list for a crest of level spans and vertical steps.
    ///
    /// Pieces cut at every interior face point and face-interval midpoint of both sides and at
    /// the crest knots. A vertical crest step yields one zero-length piece. When the headwater
    /// face-interval midpoint that holds the step lies before it, native restarts the next crest
    /// span there: a backward piece from the step to that midpoint, then one piece from the
    /// midpoint to the next headwater break, both at the new crest elevation and without the
    /// tailwater cuts in between (BaldEagle p18 at 2250 ft).
    pub fn crest_pieces(&self) -> Result<Vec<CrestPiece>, String> {
        let crest = &self.crest;
        if !self.crest_laws
            && !self.is_ungated_broad_crest()
            && crest
                .windows(2)
                .any(|pair| pair[0][0] != pair[1][0] && pair[0][1] != pair[1][1])
        {
            return Err(format!(
                "{}: sloped crest spans are not qualified for two-mesh routing",
                self.name
            ));
        }
        let headwater_breaks = self.headwater.breaks();
        let breaks = self.breaks();
        let piece = |start, end, level| self.piece(start, end, level);
        let mut pieces = Vec::new();
        let mut after_step = false;
        for pair in crest.windows(2) {
            let [[x0, z0], [x1, z1]] = [pair[0], pair[1]];
            if x0 == x1 {
                pieces.push(piece(x0, x1, [z0, z1]));
                after_step = true;
                continue;
            }
            // Elevation of this span at a station; a level span keeps `z0` exactly.
            let z = |x: f32| {
                if z0 == z1 {
                    z0
                } else if x == x1 {
                    z1
                } else {
                    z0 + ((z1 - z0) * (x - x0)) / (x1 - x0)
                }
            };
            let mut x = x0;
            if after_step {
                let side = &self.headwater;
                let i = side.interval(x0);
                let middle = (side.stations[i] + side.stations[i + 1]) * 0.5;
                if middle < x0 {
                    if z0 != z1 {
                        return Err(format!(
                            "{}: a sloped span restarts after a crest step",
                            self.name
                        ));
                    }
                    let next = headwater_breaks
                        .iter()
                        .copied()
                        .find(|&b| b > middle)
                        .filter(|&b| b < x1)
                        .ok_or_else(|| format!("{}: crest restart leaves its span", self.name))?;
                    pieces.push(piece(x0, middle, [z0, z0]));
                    pieces.push(piece(middle, next, [z0, z0]));
                    x = next;
                }
            }
            after_step = false;
            let from = x;
            for &b in breaks.iter().filter(|&&b| from < b && b < x1) {
                pieces.push(piece(x, b, [z(x), z(b)]));
                x = b;
            }
            pieces.push(piece(x, x1, [z(x), z1]));
        }
        Ok(pieces)
    }

    /// The stations inside the crest where a crest piece ends: every face point and
    /// face-interval midpoint of both sides, in order.
    fn breaks(&self) -> Vec<f32> {
        let [first, last] = [self.crest[0][0], self.crest[self.crest.len() - 1][0]];
        let mut breaks: Vec<f32> = [&self.headwater, &self.tailwater]
            .into_iter()
            .flat_map(ConnectionSide::breaks)
            .filter(|&x| first < x && x < last)
            .collect();
        breaks.sort_unstable_by(f32::total_cmp);
        breaks.dedup();
        breaks
    }

    fn piece(&self, start: f32, end: f32, crest: [f32; 2]) -> CrestPiece {
        CrestPiece {
            start,
            end,
            crest,
            headwater: self.headwater.interval(start),
            tailwater: self.tailwater.interval(start),
        }
    }

    /// The crest pieces of an open breach: its sides from the crest down and its bottom, cut
    /// where the crest is.
    fn breach_pieces(&self, breach: &MeshBreach, opening: Opening) -> Vec<CrestPiece> {
        let half = 0.5 * opening.width;
        let wing_left = opening.left_slope * (breach.top - opening.bottom);
        let wing_right = opening.right_slope * (breach.top - opening.bottom);
        let station = breach.input.station;
        let outline = [
            [station - (half + wing_left), breach.top],
            [station - half, opening.bottom],
            [station + half, opening.bottom],
            [station + (half + wing_right), breach.top],
        ];
        let mut pieces = Vec::new();
        for span in outline.windows(2) {
            let [[x0, z0], [x1, z1]] = [span[0], span[1]];
            let z = |x: f32| {
                if x == x1 {
                    z1
                } else {
                    z0 + ((z1 - z0) * (x - x0)) / (x1 - x0)
                }
            };
            let mut x = x0;
            let inside = breach.breaks.iter().filter(|&&b| x0 < b && b < x1);
            for &b in inside.chain([&x1]) {
                if b > x {
                    pieces.push(self.piece(x, b, [z(x), z(b)]));
                }
                x = b;
            }
        }
        pieces
    }

    /// Index of the saved segment that holds `station`.
    fn segment(&self, station: f32) -> usize {
        self.segment_stations
            .partition_point(|&start| start <= station)
            .clamp(1, self.segment_stations.len())
            - 1
    }

    /// Face-point stages `[left, right]` of one side.
    ///
    /// A point whose face was wet at the start of the previous step (its diffusion-wave face
    /// water surface, bed-limited between its two cells, lies above the face's minimum
    /// elevation) takes that previous water surface on both sides. Otherwise each side takes the
    /// current stage of its own perimeter cell. BaldEagle p18 tailwater point 2719.66 at
    /// rows 376-429 needs the bed-limited stage (650.19 ft), not the higher cell (657.18 ft).
    fn face_point_stages(side: &ConnectionSide, stage: &[f64], previous: &[f64]) -> Vec<[f32; 2]> {
        let n = side.stations.len();
        (0..n)
            .map(|j| {
                let cells = &side.point_face_cells[j];
                let water = if let [a, b] = cells[..] {
                    let inverts = &side.point_face_cell_inverts[j];
                    crate::forcing::interior_face_stage(
                        [previous[a], previous[b]],
                        [f64::from(inverts[0]), f64::from(inverts[1])],
                        f64::from(side.point_face_inverts[j]),
                    )
                } else {
                    cells
                        .iter()
                        .map(|&cell| previous[cell])
                        .fold(f64::NEG_INFINITY, f64::max)
                };
                if water > f64::from(side.point_face_inverts[j]) {
                    return [water as f32; 2];
                }
                let own = |interval: usize| stage[side.cells[interval]] as f32;
                [own(j.saturating_sub(1)), own(j.min(n - 2))]
            })
            .collect()
    }

    /// Headwater or tailwater half lines `[slope, intercept]` of each face interval: from the
    /// face-point stage at its start to the cell stage at its midpoint, and from there to the
    /// face-point stage at its end. A dry cell gives level lines.
    pub(crate) fn half_lines(
        side: &ConnectionSide,
        stage: &[f64],
        previous: &[f64],
    ) -> Vec<[[f32; 2]; 2]> {
        let points = Self::face_point_stages(side, stage, previous);
        Self::half_lines_through(side, stage, &points)
    }

    /// [`Self::half_lines`] of an SWE-ELM side: a point whose mesh face section is wet in the
    /// last accepted sweep (`face_stage`, above the face's minimum elevation) takes that section
    /// stage on both sides, the rule of the SWE-ELM breach tail water. Otherwise each side takes
    /// the current stage of its own perimeter cell, as on diffusion wave.
    pub(crate) fn sweep_half_lines(
        side: &ConnectionSide,
        stage: &[f64],
        face_stage: &dyn Fn(usize) -> f64,
    ) -> Vec<[[f32; 2]; 2]> {
        let n = side.stations.len();
        let points: Vec<[f32; 2]> = (0..n)
            .map(|j| {
                if let Some(face) = side.point_faces[j] {
                    let water = face_stage(face);
                    if water > f64::from(side.point_face_inverts[j]) {
                        return [water as f32; 2];
                    }
                }
                let own = |interval: usize| stage[side.cells[interval]] as f32;
                [own(j.saturating_sub(1)), own(j.min(n - 2))]
            })
            .collect();
        Self::half_lines_through(side, stage, &points)
    }

    fn half_lines_through(
        side: &ConnectionSide,
        stage: &[f64],
        points: &[[f32; 2]],
    ) -> Vec<[[f32; 2]; 2]> {
        (0..side.cells.len())
            .map(|i| {
                let [a, b] = [side.stations[i], side.stations[i + 1]];
                let middle = (a + b) * 0.5;
                let level = stage[side.cells[i]] as f32;
                if level <= side.cell_inverts[i] {
                    return [[0.0, level]; 2];
                }
                // Each half line passes through its face point: native takes the intercept
                // from the point, not from the cell centre (BaldEagle p18 tailwater at
                // station 2719.66, 49.1 h).
                let rise = (points[i][1] - level) / (a - middle);
                let fall = (level - points[i + 1][0]) / (middle - b);
                [
                    [rise, points[i][1] - rise * a],
                    [fall, points[i + 1][0] - fall * b],
                ]
            })
            .collect()
    }

    /// The half line that applies to a piece: the first half when the
    /// piece centre lies before the first midpoint of the side after the start of the saved
    /// segment holding the piece, the second half otherwise.
    fn piece_line(
        &self,
        side: &ConnectionSide,
        lines: &[[[f32; 2]; 2]],
        piece: &CrestPiece,
        interval: usize,
    ) -> [f32; 2] {
        let key = self.segment_stations[self.segment(piece.start)];
        let split = side
            .stations
            .windows(2)
            .map(|pair| (pair[0] + pair[1]) * 0.5)
            .find(|&middle| middle > key)
            .unwrap_or(f32::INFINITY);
        lines[interval][usize::from((piece.start + piece.end) * 0.5 >= split)]
    }

    /// Whether this is a broad crest without a gate group: with an ogee crest of approach ratio
    /// 0.6, the crest forms compared with HEC-RAS 7.0.2 (`docs/linked-watersheds-dag.md`). A
    /// gated one waits behind [`TWO_MESH_CREST_LAWS_ENV`].
    pub(crate) fn is_ungated_broad_crest(&self) -> bool {
        self.weir_shape == BROAD_CRESTED && self.gates.is_empty()
    }

    fn crest_law(&self) -> CrestLaw {
        if self.weir_shape == BROAD_CRESTED {
            CrestLaw::BroadCrested
        } else {
            CrestLaw::Ogee {
                design_head: self.design_head,
            }
        }
    }

    /// Explicit exchange from the start-of-step stages of both meshes: free sluice openings
    /// and wetted ogee crest pieces. Each transfer leaves the headwater perimeter face and
    /// enters the tailwater perimeter face that hold its station. `breach` is the connection's
    /// breach with its accepted progress and the start and end of the step in seconds: the pipe
    /// adds its flow beside the gates, and an open breach adds its sides and bottom as crest
    /// pieces with the breach's weir coefficient.
    pub(crate) fn exchange(
        &self,
        pieces: &[CrestPiece],
        opening: f32,
        headwater_stage: &[f64],
        tailwater_stage: &[f64],
        previous: [&[f64]; 2],
        breach: Option<(&MeshBreach, Progress, [f64; 2])>,
    ) -> Result<MeshExchange, String> {
        let hw_lines = Self::half_lines(&self.headwater, headwater_stage, previous[0]);
        let tw_lines = Self::half_lines(&self.tailwater, tailwater_stage, previous[1]);
        let mut result = MeshExchange {
            gate_opening: opening,
            headwater_cells: self
                .headwater
                .cells
                .iter()
                .map(|&c| headwater_stage[c])
                .collect(),
            tailwater_cells: self
                .tailwater
                .cells
                .iter()
                .map(|&c| tailwater_stage[c])
                .collect(),
            ..MeshExchange::default()
        };
        let mut gate_flows = Vec::new();
        let mut breach_pieces = Vec::new();
        let [mut breach_coefficient, mut breach_top] = [f32::NAN; 2];
        if let Some((breach, progress, [step_start, elapsed])) = breach {
            let input = &breach.input;
            let heads = [
                (&self.headwater, &result.headwater_cells),
                (&self.tailwater, &result.tailwater_cells),
            ]
            .map(|(side, cells)| {
                side_stage(
                    side,
                    &Self::reported_point_stages(side, cells),
                    input.station,
                )
            });
            // The trigger reads the perimeter cell, as on a connection inside one mesh. On derived
            // BaldEagle p18 the cell and the station reach it in the same step.
            let pool = result.headwater_cells[self.headwater.interval(input.station)] as f32;
            let (progress, cut) = input.trial(progress, elapsed, step_start, pool);
            let mut row = ExchangeBreach {
                progress,
                station: input.station,
                opening: cut,
                heads,
                discharge: 0.0,
                area: 0.0,
            };
            if let Some(cut) = cut {
                if heads[1] > heads[0] {
                    return Err(format!(
                        "{}: reverse flow through a breach is unsupported",
                        self.name
                    ));
                }
                if let Some(top) = cut.top {
                    (row.discharge, row.area, _) =
                        input.pipe_discharge(cut, top, heads[0], heads[1], self.design_head);
                    let hw = self.headwater.faces[self.headwater.interval(input.station)];
                    let tw = self.tailwater.faces[self.tailwater.interval(input.station)];
                    // As on a storage-area connection, the pipe adds no flow area to the faces
                    // for their reported velocity.
                    MeshExchange::push(&mut gate_flows, hw, tw, row.discharge, 0.0);
                } else {
                    breach_pieces = self.breach_pieces(breach, cut);
                    breach_coefficient = input.weir_coefficient();
                    breach_top = breach.top;
                }
            }
            result.breach = Some(row);
        }
        for group in &self.gates {
            if opening > group.height {
                return Err(format!(
                    "{}: gate opening exceeds the group height",
                    self.name
                ));
            }
            for gate in &group.openings {
                let head = headwater_stage[gate.headwater_cell] as f32 - group.invert;
                let tail = tailwater_stage[gate.tailwater_cell] as f32;
                if result.openings.is_empty() {
                    result.gate_stages = [headwater_stage[gate.headwater_cell] as f32, tail];
                }
                let q = if self.crest_laws {
                    // Behind the switch a two-mesh gate takes the same-mesh gate law (an assumption: no
                    // HEC-RAS result of a two-mesh gate leaves free flow). Weir flow through the opening
                    // of a spillway that is not broad-crested takes an ogee correction that is not applied
                    // here, so that case still stops.
                    let high = head.max(tail - group.invert);
                    if !group.broad_crested && high > 0.0 && high < 1.25 * opening {
                        return Err(format!("{}: gate left the free sluice range", self.name));
                    }
                    group
                        .coefficients()
                        .discharge(opening, head, tail - group.invert)
                        .ok_or_else(|| {
                            format!(
                                "{}: no gate flow law below 1.25 openings for this spillway",
                                self.name
                            )
                        })?
                } else {
                    if opening > 0.0
                        && (head <= 1.25 * opening || tail - group.invert >= 0.67 * head)
                    {
                        return Err(format!("{}: gate left the free sluice range", self.name));
                    }
                    crate::native_pow::pow32(group.two_g, 0.5)
                        * group.sluice_coefficient
                        * group.width
                        * opening
                        * crate::native_pow::pow32(head.max(0.0), 0.5)
                };
                result.gate_cfs += q;
                result.openings.push((gate.station, q));
                let hw = self.headwater.faces[self.headwater.interval(gate.station)];
                let tw = self.tailwater.faces[self.tailwater.interval(gate.station)];
                // The wetted part of the opening.
                let wetted = if self.crest_laws {
                    opening.min(head.max(0.0))
                } else {
                    opening
                };
                let area = ((group.invert + wetted) - group.invert) * group.width;
                // Native reports the area of one opening, not the group total.
                result.gate_area = area;
                MeshExchange::push(&mut gate_flows, hw, tw, q, area);
            }
        }
        if let Some(culverts) = &self.culverts {
            result.culverts = culverts.flows(
                &self.name,
                [&result.headwater_cells, &result.tailwater_cells],
            )?;
            for &(_, [hw, tw], q) in &result.culverts.barrels {
                let (hw, tw) = (self.headwater.faces[hw], self.tailwater.faces[tw]);
                MeshExchange::push(&mut gate_flows, hw, tw, q, 0.0);
            }
        }
        // The head-water faces count only crest and open-breach area for their velocity: on
        // BaldEagle p18 with the Dam breached (HEC-RAS 7.0.2), the head-water face that holds the
        // gates and the breach reports the face flow (gates included) over the breach and crest
        // area alone once the pipe has collapsed, and nothing before.
        let _ = result.flush(gate_flows, false);
        // The crest is evaluated by connection segment: the discharge of the segment's pieces
        // is summed in float32, one running float32 total of the crest flow area is kept, and
        // each segment gets the change of that total. The segments are then added to their
        // perimeter faces in segment order (BaldEagle p18 face 58 at 28.83 h).
        let mut crest_flows: Vec<(usize, usize, f32, f32)> = Vec::new();
        // Segment index and the running area total where each segment starts.
        let mut crest_segments: Vec<(usize, f32)> = Vec::new();
        let mut total_area = 0.0_f32;
        let crest = pieces.iter().map(|piece| (piece, false));
        let cut = breach_pieces.iter().map(|piece| (piece, true));
        for (piece, in_breach) in crest.chain(cut) {
            if piece.end <= piece.start {
                continue;
            }
            let headwater = self.piece_line(&self.headwater, &hw_lines, piece, piece.headwater);
            let tailwater = self.piece_line(&self.tailwater, &tw_lines, piece, piece.tailwater);
            let [left, right] = piece.crest;
            let at = |[a, b]: [f32; 2], x: f32| a * x + b;
            // The line with the greater mean of its two end values is the upper water of the
            // piece, whichever mesh it belongs to; flow out of the tail-water mesh is negative
            // (an assumption until a HEC-RAS result with reverse flow is compared).
            let mean = |line: [f32; 2]| (at(line, piece.start) + at(line, piece.end)) * 0.5;
            let crest_laws = self.crest_laws && !in_breach;
            let reversed = crest_laws && mean(tailwater) > mean(headwater);
            let (water, tail) = if reversed {
                (tailwater, headwater)
            } else {
                (headwater, tailwater)
            };
            let refused = || format!("{}: reverse crest flow is not qualified", self.name);
            if at(water, piece.start) <= left && at(water, piece.end) <= right {
                // A dry head-water side under a wet tail-water cell above the crest is flow
                // back over it: zero here, or refused behind the dry-head switch.
                let cell = self.tailwater.cells[piece.tailwater];
                let wet =
                    tailwater_stage[cell] > f64::from(self.tailwater.cell_inverts[piece.tailwater]);
                if self.dry_head_stop
                    && !crest_laws
                    && wet
                    && (at(tail, piece.start) > left || at(tail, piece.end) > right)
                {
                    return Err(refused());
                }
                continue;
            }
            if !crest_laws
                && (at(tail, piece.start) > at(water, piece.start)
                    || at(tail, piece.end) > at(water, piece.end))
            {
                return Err(refused());
            }
            if in_breach && at(water, piece.start).max(at(water, piece.end)) > breach_top {
                return Err(format!(
                    "{}: flow over the crest beside an open breach is unsupported",
                    self.name
                ));
            }
            let coefficient = if in_breach {
                breach_coefficient
            } else {
                self.weir_coefficient
            };
            let OgeeFlow {
                discharge: q,
                stations: wet,
                water: wet_water,
                mean_head,
                mean_tail,
                tail: wet_tail,
                sill,
            } = ogee_piece(
                [piece.start, piece.end],
                piece.crest,
                coefficient,
                self.crest_law(),
                crest_laws,
                self.weir_decay_exponent,
                water,
                tail,
            )
            .ok_or_else(|| {
                format!(
                    "{}: unqualified water line on crest piece [{}, {}]",
                    self.name, piece.start, piece.end
                )
            })?;
            let q = if reversed { -q } else { q };
            let hw = self.headwater.faces[piece.headwater];
            let tw = self.tailwater.faces[piece.tailwater];
            result.weir_cfs += q;
            result.pieces.push(WetPiece {
                piece: *piece,
                coefficient,
                discharge: q,
                stations: wet,
                water: wet_water,
                mean_head,
                mean_tail,
                tail: wet_tail,
                sill,
            });
            // The connection area averages the two end heads, as the reported flow area does.
            let before = total_area;
            let area = (wet[1] - wet[0])
                * (((wet_water[0] - sill[0]) + (wet_water[1] - sill[1])) * 0.5).max(0.0);
            total_area += area;
            if let Some(row) = result.breach.as_mut().filter(|_| in_breach) {
                row.discharge += q;
                row.area += area;
                if !result.breach_headwater_faces.contains(&hw) {
                    result.breach_headwater_faces.push(hw);
                }
            }
            let segment = self.segment(piece.start);
            match (crest_flows.last_mut(), crest_segments.last()) {
                (Some(last), Some(&(current, start))) if current == segment => {
                    if (last.0, last.1) != (hw, tw) {
                        return Err(format!(
                            "{}: crest segment {segment} spans two perimeter faces",
                            self.name
                        ));
                    }
                    last.2 += q;
                    last.3 = total_area - start;
                }
                _ => {
                    crest_segments.push((segment, before));
                    crest_flows.push((hw, tw, q, total_area - before));
                }
            }
        }
        result.headwater_cfs =
            result.flush(crest_flows, true) + result.outlet_cfs() + result.pipe_cfs();
        Ok(result)
    }

    /// Native `SA 2D Area Conn` geometry of this connection, with the station of its breach.
    pub fn output_geometry(&self, breach_station: Option<f32>) -> Result<MeshLinkGeometry, String> {
        let (gate_name, openings) = match (self.gates.as_slice(), &self.culverts) {
            ([], _) => (String::new(), &[][..]),
            ([group], None) => (group.name.clone(), group.openings.as_slice()),
            _ => {
                return Err(format!(
                    "{}: output requires one gate group, culverts or neither",
                    self.name
                ));
            }
        };
        if openings.is_empty() && !self.gates.is_empty() {
            return Err(format!("{}: gate group without openings", self.name));
        }
        let ids = |values: &[usize]| values.iter().map(|&v| v as i32).collect::<Vec<_>>();
        let sides = [&self.headwater, &self.tailwater];
        Ok(MeshLinkGeometry {
            connection_name: self.name.clone(),
            gate_name,
            culvert: self
                .culverts
                .as_ref()
                .map(|culverts| culverts.output_groups(sides)),
            culvert_velocities: true,
            equation_weir: false,
            outlet_curve: false,
            node_pointer: self.node_pointer,
            starting_station: self.segment_stations[0],
            reference_station: breach_station.unwrap_or_else(|| self.reference_station()),
            breach_station,
            face_points: sides.map(|side| ids(&side.face_points)),
            face_point_stations: sides.map(|side| side.stations.clone()),
            cells: sides.map(|side| ids(&side.cells)),
            segment_stations: self.segment_stations.clone(),
            segment_cells: [0, 1].map(|k| {
                self.segment_cells
                    .iter()
                    .map(|cells| cells[k] as i32)
                    .collect()
            }),
            gate_cells: [
                openings.iter().map(|o| o.headwater_cell as i32).collect(),
                openings.iter().map(|o| o.tailwater_cell as i32).collect(),
            ],
            truncate_tailwater_cells_to_headwater: self.ruleset == RuleSet::Hecras66,
        })
    }

    /// The station `Structure Variables` refers its stages to: the mean gate station, the middle
    /// of the culvert group with the lowest invert, or the middle of the lowest run of the crest
    /// (BaldEagle p18 without its gates, HEC-RAS 7.0.2: 2550 ft for the notch from 2250 to
    /// 2850 ft).
    fn reference_station(&self) -> f32 {
        if let Some(group) = self.gates.first() {
            group.openings.iter().map(|o| o.station).sum::<f32>() / group.openings.len() as f32
        } else if let Some(culverts) = &self.culverts {
            culverts.reference_station
        } else {
            lowest_run_middle(&self.crest)
        }
    }

    /// Reported face-point water surfaces of one side: the mean of two wet perimeter cells,
    /// the lower stage otherwise (wetness is tested before narrowing), the cell at a map end.
    fn reported_point_stages(side: &ConnectionSide, cells: &[f64]) -> Vec<f32> {
        let n = side.stations.len();
        let wet = |i: usize| cells[i] > f64::from(side.cell_inverts[i]);
        (0..n)
            .map(|j| {
                if j == 0 {
                    cells[0] as f32
                } else if j + 1 == n {
                    cells[n - 2] as f32
                } else {
                    let [left, right] = [cells[j - 1] as f32, cells[j] as f32];
                    if wet(j - 1) && wet(j) {
                        0.5 * (left + right)
                    } else {
                        left.min(right)
                    }
                }
            })
            .collect()
    }

    /// Water surface of one side at each segment station, interpolated in single precision
    /// from the upper face point of the interval holding the station.
    fn segment_stages(&self, side: &ConnectionSide, cells: &[f64]) -> Vec<f32> {
        let points = Self::reported_point_stages(side, cells);
        self.segment_stations
            .iter()
            .map(|&x| side_stage(side, &points, x))
            .collect()
    }

    /// One output row of the connection from the exchange evaluated for that step.
    pub fn result_sample(&self, exchange: &MeshExchange) -> MeshLinkSample {
        let [stage, tail] = if self.gates.is_empty() {
            let station = self.reference_station();
            [
                exchange.headwater_cells[self.headwater.interval(station)] as f32,
                exchange.tailwater_cells[self.tailwater.interval(station)] as f32,
            ]
        } else {
            exchange.gate_stages
        };
        let gate_submergence =
            if let Some(group) = self.gates.first().filter(|_| exchange.gate_cfs > 0.0) {
                let ratio = (tail - group.invert).max(0.0) / (stage - group.invert);
                ratio * exchange.gate_cfs / exchange.gate_cfs
            } else {
                0.0
            };
        let mut weir = dry_weir_variables(exchange.weir_cfs, self.ruleset);
        if !exchange.pieces.is_empty() {
            let mut width = 0.0_f32;
            let mut area = 0.0_f32;
            let mut depth = 0.0_f32;
            let mut submerged = 0.0_f32;
            let mut weighted = 0.0_f32;
            let [mut start, mut end] = [f32::INFINITY, f32::NEG_INFINITY];
            for wet in &exchange.pieces {
                let crest = (wet.sill[0] + wet.sill[1]) * 0.5;
                let length = wet.stations[1] - wet.stations[0];
                width += length;
                // Native forms the flow area from the two end heads, not the mean stage.
                area +=
                    length * (((wet.water[0] - wet.sill[0]) + (wet.water[1] - wet.sill[1])) * 0.5);
                weighted += wet.discharge * wet.coefficient;
                // Native's maximum depth is the headwater above the higher of the crest and the
                // tailwater line, at either wetted end (qualified on p18 rows 375-431, where the
                // tailwater line rises over the crest at a piece start).
                for k in 0..2 {
                    depth = depth.max(wet.water[k] - wet.sill[k].max(wet.tail[k]));
                }
                start = start.min(wet.stations[0]);
                end = end.max(wet.stations[1]);
                if wet.mean_tail > crest {
                    submerged += wet.discharge * ((wet.mean_tail - crest) / wet.mean_head);
                }
            }
            weir = [
                exchange.weir_cfs,
                start,
                end,
                width,
                depth,
                area / width,
                area,
                weighted / exchange.weir_cfs,
                submerged / exchange.weir_cfs,
            ];
        }
        let mut segment_flows = vec![0.0_f32; self.segment_stations.len()];
        let pipe = exchange.pipe_cfs();
        // A connection with a breach reports the stages of the perimeter cells at the breach.
        let mut structure_stages = [stage, tail];
        let breach = exchange.breach.map(|breach| {
            segment_flows[self.segment(breach.station)] += pipe;
            structure_stages = [
                exchange.headwater_cells[self.headwater.interval(breach.station)] as f32,
                exchange.tailwater_cells[self.tailwater.interval(breach.station)] as f32,
            ];
            BreachRow {
                values: breach.row(),
                started_at: breach.progress.started_at,
            }
        });
        // Native books the gate openings in the segments, the culvert barrels nowhere (derived
        // BaldEagle Dam with three culvert groups: every segment reads its crest flow alone).
        for &(station, q) in &exchange.openings {
            segment_flows[self.segment(station)] += q;
        }
        for wet in &exchange.pieces {
            segment_flows[self.segment(wet.piece.start)] += wet.discharge;
        }
        let cells = [&exchange.headwater_cells, &exchange.tailwater_cells]
            .map(|v| v.iter().map(|&z| z as f32).collect());
        let outlets = exchange.outlet_cfs();
        MeshLinkSample {
            culvert: self
                .culverts
                .is_some()
                .then(|| exchange.culverts.rows.clone()),
            gate: [
                exchange.gate_cfs,
                exchange.gate_opening,
                stage,
                tail,
                exchange.gate_area,
                gate_submergence,
            ],
            structure: [
                outlets + exchange.weir_cfs + pipe,
                exchange.weir_cfs,
                structure_stages[0],
                structure_stages[1],
                outlets,
                0.0,
            ],
            breach,
            weir,
            segment_flows,
            cells,
            segment_stages: [
                self.segment_stages(&self.headwater, &exchange.headwater_cells),
                self.segment_stages(&self.tailwater, &exchange.tailwater_cells),
            ],
        }
    }
}

impl ExchangeBreach {
    /// The ten `Breaching Variables`.
    fn row(&self) -> [f32; 10] {
        let mut values = [f32::NAN; 10];
        values[..2].copy_from_slice(&self.heads);
        if let Some(opening) = self.opening {
            let [left_slope, right_slope] = opening
                .top
                .map_or([opening.left_slope, opening.right_slope], |_| [f32::NAN; 2]);
            values[2..].copy_from_slice(&[
                opening.width,
                opening.bottom,
                left_slope,
                right_slope,
                self.discharge,
                if self.area > 0.0 {
                    self.discharge / self.area
                } else {
                    0.0
                },
                self.area,
                opening.top.unwrap_or(f32::NAN),
            ]);
        }
        values
    }
}

/// Water surface of one side at station `x` between its reported face-point stages,
/// interpolated in single precision from the upper face point of the interval holding it.
fn side_stage(side: &ConnectionSide, points: &[f32], x: f32) -> f32 {
    let i = side.interval(x);
    let [x0, x1] = [side.stations[i], side.stations[i + 1]];
    let [z0, z1] = [points[i], points[i + 1]];
    z1 + ((x1 - x) * (z1 - z0)) / (x0 - x1)
}

/// One side of a connection whose every face point has a stage face.
fn read_side(
    name: &str,
    tag: &str,
    index: usize,
    area: &FlowArea,
    rows: &[(usize, f32)],
) -> Result<ConnectionSide, String> {
    let side = read_side_with_gaps(name, tag, index, area, rows)?;
    match side.point_faces.iter().position(Option::is_none) {
        Some(j) => Err(format!("{name}: {tag} face point {j} has no stage face")),
        None => Ok(side),
    }
}

/// One side of a connection. A face point whose two perimeter cells share no face (a third cell
/// lies between them) has no stage face; its two sides then take their own cells' stages.
pub(crate) fn read_side_with_gaps(
    name: &str,
    tag: &str,
    index: usize,
    area: &FlowArea,
    rows: &[(usize, f32)],
) -> Result<ConnectionSide, String> {
    let invalid = || format!("{name}: {tag} requires an ordered perimeter face-point map");
    if rows.len() < 2 {
        return Err(invalid());
    }
    let mut face_points = Vec::with_capacity(rows.len());
    let mut stations = Vec::with_capacity(rows.len());
    for &(point, station) in rows {
        if point >= area.mesh.face_points.len()
            || !station.is_finite()
            || stations.last().is_some_and(|&last| station < last)
        {
            return Err(invalid());
        }
        face_points.push(point);
        stations.push(station);
    }
    let mut faces = Vec::with_capacity(rows.len() - 1);
    let mut cells = Vec::with_capacity(rows.len() - 1);
    for pair in face_points.windows(2) {
        let face = area
            .mesh
            .faces
            .iter()
            .position(|face| face.points == [pair[0], pair[1]] || face.points == [pair[1], pair[0]])
            .ok_or_else(invalid)?;
        let (cell, _) = area.mesh.boundary_cell(face).ok_or_else(invalid)?;
        faces.push(face);
        cells.push(cell);
    }
    let cell_inverts = cells
        .iter()
        .map(|&cell| area.mesh.cells[cell].minimum_elevation)
        .collect();
    let mesh = &area.mesh;
    let n = face_points.len();
    let point_faces = (0..n)
        .map(|j| {
            if j == 0 || j + 1 == n {
                // The perimeter face outside the map that shares the end face point.
                let inside = faces[j.min(n - 2)];
                (0..mesh.faces.len()).find(|&face| {
                    face != inside
                        && mesh.faces[face].points.contains(&face_points[j])
                        && mesh.boundary_cell(face).is_some()
                })
            } else {
                let pair = [cells[j - 1], cells[j]];
                mesh.faces.iter().position(|face| {
                    face.points.contains(&face_points[j])
                        && (face.cells == pair || face.cells == [pair[1], pair[0]])
                })
            }
        })
        .collect::<Vec<Option<usize>>>();
    let point_face_cells: Vec<Vec<usize>> = point_faces
        .iter()
        .map(|face| {
            face.iter()
                .flat_map(|&face| mesh.faces[face].cells)
                .filter(|&cell| mesh.is_physical_cell(cell))
                .collect()
        })
        .collect();
    let point_face_inverts = point_faces
        .iter()
        .map(|face| face.map_or(f32::INFINITY, |face| mesh.faces[face].minimum_elevation))
        .collect();
    let point_face_cell_inverts = point_face_cells
        .iter()
        .map(|cells: &Vec<usize>| {
            cells
                .iter()
                .map(|&cell| mesh.cells[cell].minimum_elevation)
                .collect()
        })
        .collect();
    Ok(ConnectionSide {
        area: index,
        face_points,
        stations,
        faces,
        cells,
        cell_inverts,
        point_faces,
        point_face_cells,
        point_face_inverts,
        point_face_cell_inverts,
    })
}

/// Free ogee correction for the qualified approach-height ratio 0.6. The curve is an assumption
/// until HEC-RAS results confirm it.
pub(crate) fn ogee_ratio(head_ratio: f32) -> f32 {
    const HEAD: [f32; 8] = [0.0, 0.04, 0.16, 0.31, 0.61, 1.0, 1.35, 1.6];
    const RATIO: [f32; 8] = [0.785, 0.8, 0.84, 0.88, 0.94, 1.0, 1.04, 1.07];
    let i = HEAD
        .partition_point(|&value| value <= head_ratio)
        .clamp(1, HEAD.len() - 1);
    interpolate(
        [HEAD[i - 1], HEAD[i]],
        head_ratio.min(1.6),
        [RATIO[i - 1], RATIO[i]],
    )
}

/// Ogee submergence factor from the Design of Small Dams loss curve, for the relative
/// head `(headwater - tailwater) / head`.
pub(crate) fn ogee_submergence(relative_head: f32) -> f32 {
    const HEAD: [f32; 8] = [0.0, 0.052, 0.086, 0.23, 0.34, 0.495, 0.705, 0.85];
    const LOSS: [f32; 8] = [100.0, 60.0, 40.0, 10.0, 6.0, 3.0, 1.0, 0.0];
    let x = relative_head.clamp(0.0001, 0.85);
    let i = HEAD.partition_point(|&v| v <= x).min(HEAD.len() - 1);
    let fraction = (x - HEAD[i - 1]) / (HEAD[i] - HEAD[i - 1]);
    let loss = LOSS[i - 1] - fraction * (LOSS[i - 1] - LOSS[i]);
    (100.0 - loss) * 0.01
}

/// Plan key of the 1D-2D weir submergence decay exponent.
const WEIR_DECAY_EXPONENT: &str = "1D-2D Weir Flow Submergence Decay Exponent";

/// The plan's 1D-2D weir submergence decay exponent: 1 (the HEC-RAS default) when the plan
/// does not carry it, an error when it is not a positive finite number.
pub(crate) fn weir_decay_exponent(bundle: &Bundle) -> Result<f32, String> {
    match bundle.summary.plan_parameters.get(WEIR_DECAY_EXPONENT) {
        None => Ok(1.0),
        Some(value) => value
            .as_f64()
            .map(|value| value as f32)
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or_else(|| format!("invalid {WEIR_DECAY_EXPONENT}")),
    }
}

/// A weir submergence factor raised to the plan's decay exponent. HEC-RAS 7.0.2 applies the
/// exponent to the two-mesh connection crest and to a breach opening: BaldEagle p18 and p19
/// with the exponent at 3 part from their default runs exactly when the factor first falls
/// below 1. The default exponent keeps the factor bit for bit.
pub(crate) fn decayed(factor: f32, exponent: f32) -> f32 {
    if exponent == 1.0 {
        factor
    } else {
        crate::native_pow::pow32(factor, exponent)
    }
}

fn interpolate([left, right]: [f32; 2], x: f32, [low, high]: [f32; 2]) -> f32 {
    (high - low) * (right - x) / (left - right) + high
}

/// Discharge of one level ogee crest piece between two meshes, as native reports it for a
/// water line within 0.0001 ft/ft of the crest grade.
///
/// The free discharge uses the head at the piece start and the ogee correction of the mean
/// head. When the mean tailwater line is above the crest, the Small Dams factor for the mean
/// headwater and tailwater applies before the ogee correction. Other water lines are not yet
/// qualified and return `None`.
pub fn ogee_piece_discharge(
    stations: [f32; 2],
    crest: f32,
    coefficient: f32,
    design_head: f32,
    water_line: [f32; 2],
    tail_line: [f32; 2],
) -> Option<f32> {
    ogee_piece(
        stations,
        [crest; 2],
        coefficient,
        CrestLaw::Ogee { design_head },
        false,
        1.0,
        water_line,
        tail_line,
    )
    .map(|flow| flow.discharge)
}

/// Flow over one level crest span out of the mesh into a storage area at `pool` ft, where the
/// mean of the mesh's water line over the span is above the pool.
pub(crate) struct CrestFlowBack {
    /// Positive toward the storage area (cfs).
    pub discharge: f32,
    /// Wetted area of the span (ft2).
    pub area: f32,
    /// Pool depth over the crest to the mean head; zero when the crest is not submerged.
    pub submergence: f32,
}

/// [`CrestFlowBack`] of an ogee span by the law of a two-mesh crest piece, with the mesh's
/// `water_line` as head water and the pool as tail water; `None` where the span discharges from
/// the pool.
pub(crate) fn crest_flow_back(
    stations: [f32; 2],
    crest: f32,
    [coefficient, design_head, decay]: [f32; 3],
    water_line: [f32; 2],
    pool: f32,
) -> Option<CrestFlowBack> {
    let water = stations.map(|x| water_line[0] * x + water_line[1]);
    if (water[0] + water[1]) * 0.5 <= pool {
        return None;
    }
    let flow = ogee_piece(
        stations,
        [crest; 2],
        coefficient,
        CrestLaw::Ogee { design_head },
        false,
        decay,
        water_line,
        [0.0, pool],
    )?;
    let heads = [0, 1].map(|k| flow.water[k] - flow.sill[k]);
    Some(CrestFlowBack {
        discharge: flow.discharge,
        area: (flow.stations[1] - flow.stations[0]) * ((heads[0] + heads[1]) * 0.5).max(0.0),
        submergence: ((pool - crest) / flow.mean_head).max(0.0),
    })
}

/// Where the water line meets the crest line.
///
/// Differences are formed in float32 relative to `(x0, w0)` and the intersection in higher
/// precision; float64 reproduces it because the products are exact.
fn crest_intersection(x: [f32; 2], water: [f32; 2], sill: [f32; 2]) -> Option<(f32, f32)> {
    let run = f64::from(x[1] - x[0]);
    let rise = f64::from(water[1] - water[0]);
    let [below, far] = sill.map(|z| f64::from(z - water[0]));
    let closing = (rise - far) + below;
    if closing == 0.0 {
        return None;
    }
    let along = if run == 0.0 {
        0.0
    } else {
        ((run * below) / closing) as f32
    };
    let up = ((rise * below) / closing) as f32;
    Some((along + x[0], up + water[0]))
}

/// Free-flow correction and submergence curve of a crest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CrestLaw {
    Ogee { design_head: f32 },
    BroadCrested,
}

/// A wetted piece of a broad crest between two sloping water lines.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BroadPiece {
    pub(crate) discharge: f32,
    pub(crate) stations: [f32; 2],
    /// Upper water, lower water and crest at the wetted ends.
    pub(crate) water: [f32; 2],
    pub(crate) tail: [f32; 2],
    pub(crate) sill: [f32; 2],
    /// Lower over upper mean water above the mean crest, 0 to 1.
    pub(crate) submergence: f32,
}

/// [`ogee_piece`] with the broad-crested law; the lines are `[slope, intercept]`.
pub(crate) fn broad_crested_piece(
    stations: [f32; 2],
    crest: [f32; 2],
    coefficient: f32,
    decay: f32,
    water: [f32; 2],
    tail: [f32; 2],
) -> Option<BroadPiece> {
    let law = CrestLaw::BroadCrested;
    let flow = ogee_piece(stations, crest, coefficient, law, false, decay, water, tail)?;
    let sill = (flow.sill[0] + flow.sill[1]) * 0.5;
    Some(BroadPiece {
        discharge: flow.discharge,
        stations: flow.stations,
        water: flow.water,
        tail: flow.tail,
        sill: flow.sill,
        submergence: ((flow.mean_tail - sill) / flow.mean_head).clamp(0.0, 1.0),
    })
}

/// Discharge of one ogee piece with its wetted stations, end stages and mean heads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OgeeFlow {
    pub(crate) discharge: f32,
    pub(crate) stations: [f32; 2],
    pub(crate) water: [f32; 2],
    pub(crate) mean_head: f32,
    pub(crate) mean_tail: f32,
    pub(crate) tail: [f32; 2],
    pub(crate) sill: [f32; 2],
}

impl OgeeFlow {
    /// Flow area, from the two end heads.
    pub(crate) fn area(&self) -> f32 {
        let [start, end] = [0, 1].map(|k| self.water[k] - self.sill[k]);
        (self.stations[1] - self.stations[0]) * ((start + end) * 0.5)
    }
}

/// Assumption: the submergence ratio above which the relative head is taken from the ratio.
const RATIO_HEAD_ABOVE: f32 = 0.95;
/// Assumption: the least design head (ft) that takes the free ogee correction.
const LEAST_DESIGN_HEAD_FT: f32 = 0.01;

/// Crest piece discharge with its wetted stations and mean head.
///
/// A partly wet piece is first clipped at the station where its water line meets the crest.
/// The discharge then uses the head at the clipped start, so a piece wetted only
/// towards its end carries no flow, as native reports. The submergence factor is raised to
/// `decay`, the plan's weir submergence decay exponent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ogee_piece(
    stations: [f32; 2],
    crest: [f32; 2],
    coefficient: f32,
    law: CrestLaw,
    native_ties: bool,
    decay: f32,
    water: [f32; 2],
    tail: [f32; 2],
) -> Option<OgeeFlow> {
    let line = crest_line(stations, crest);
    crest_line_flow(
        stations,
        line,
        coefficient,
        law,
        native_ties,
        decay,
        water,
        tail,
    )
}

/// The line `[slope, intercept]` through the crest elevations at two stations.
pub(crate) fn crest_line([start, end]: [f32; 2], [left, right]: [f32; 2]) -> [f32; 2] {
    let slope = (left - right) / (start - end);
    [slope, left - start * slope]
}

/// [`ogee_piece`] with the crest given as a line, which may run on past the piece.
#[allow(clippy::too_many_arguments)]
pub(crate) fn crest_line_flow(
    [start, end]: [f32; 2],
    [crest_slope, crest_intercept]: [f32; 2],
    coefficient: f32,
    law: CrestLaw,
    native_ties: bool,
    decay: f32,
    [water_slope, water_intercept]: [f32; 2],
    [tail_slope, tail_intercept]: [f32; 2],
) -> Option<OgeeFlow> {
    if end <= start {
        return None;
    }
    let mut x = [start, end];
    let mut water = x.map(|x| water_slope * x + water_intercept);
    let mut sill = x.map(|x| x * crest_slope + crest_intercept);
    if water[0] <= sill[0] && water[1] <= sill[1] {
        return None;
    }
    if (water[0] < sill[0] || water[1] < sill[1])
        && let Some((station, stage)) = crest_intersection(x, water, sill)
    {
        let dry = usize::from(sill[0] <= water[0]);
        x[dry] = station;
        water[dry] = stage;
        // A level crest keeps its stored value bit for bit.
        if crest_slope != 0.0 {
            sill[dry] = stage;
        }
    }
    // The tail water is read at the ends of the whole piece, also where a dry end is cut away,
    // as HEC-RAS 7.0.2 does on every crest piece.
    let tail = [start, end].map(|x| tail_slope * x + tail_intercept);
    let pow = crate::native_pow::pow32;
    // Native forms the mean head from the mean water stage, not from the two end heads.
    let mean_water = (water[0] + water[1]) * 0.5;
    let crest = (sill[0] + sill[1]) * 0.5;
    let mean_head = mean_water - crest;
    // The head along the piece is the water line less the crest line.
    let slope = water_slope - crest_slope;
    let mut discharge = if slope.abs() <= 0.0001 {
        (coefficient * (x[1] - x[0])) * pow((water[0] - sill[0]).max(0.0), 1.5)
    } else {
        // Sloped line: integrate the head along the piece from the line itself.
        let offset = water_intercept - crest_intercept;
        let [h0, h1] = [0, 1].map(|k| {
            if (water[k] - sill[k]).abs() <= 0.0001 {
                0.0
            } else {
                (x[k] * slope + offset).max(0.0)
            }
        });
        (0.4 * coefficient * (pow(h1, 2.5) - pow(h0, 2.5))) / slope
    };
    let mean_tail = (tail[0] + tail[1]) * 0.5;
    match law {
        CrestLaw::Ogee { design_head } => {
            if mean_tail > crest {
                // Behind the switch, a high submergence ratio gives the relative head from
                // the ratio.
                let ratio = ((mean_tail - crest) / mean_head).min(1.0);
                discharge *= decayed(
                    ogee_submergence(if native_ties && ratio > RATIO_HEAD_ABOVE {
                        1.0 - ratio
                    } else {
                        (mean_water - mean_tail) / mean_head
                    }),
                    decay,
                );
            }
            // Behind the switch a very small design head takes no correction.
            if !native_ties || design_head >= LEAST_DESIGN_HEAD_FT {
                discharge *= ogee_ratio(mean_head / design_head);
            }
        }
        CrestLaw::BroadCrested => {
            discharge *= decayed(
                fast_unsteady_fd1d::weir_submergence::broad_crest_factor(
                    ((mean_tail - crest) / mean_head).min(1.0),
                ),
                decay,
            );
        }
    }
    Some(OgeeFlow {
        discharge,
        stations: x,
        water,
        mean_head,
        mean_tail,
        tail,
        sill,
    })
}

#[cfg(test)]
mod tests {
    use super::{ConnectionSide, MeshConnection, ogee_piece_discharge};
    use fast_unsteady_bundle::ruleset::RuleSet;

    /// One perimeter face per 100 ft of station, each with its own cell of the given minimum.
    fn side(area: usize, inverts: &[f32]) -> ConnectionSide {
        let n = inverts.len();
        let cell = |point: usize| point.min(n - 1);
        ConnectionSide {
            area,
            face_points: (0..=n).collect(),
            stations: (0..=n).map(|i| 100.0 * i as f32).collect(),
            faces: (0..n).collect(),
            cells: (0..n).collect(),
            cell_inverts: inverts.to_vec(),
            point_faces: (0..=n).map(Some).collect(),
            point_face_cells: (0..=n).map(|j| vec![cell(j)]).collect(),
            point_face_inverts: (0..=n).map(|j| inverts[cell(j)]).collect(),
            point_face_cell_inverts: (0..=n).map(|j| vec![inverts[cell(j)]]).collect(),
        }
    }

    /// An ogee crest at 20 ft with one saved segment per face.
    fn connection(headwater: &[f32], tailwater: &[f32]) -> MeshConnection {
        let n = headwater.len();
        MeshConnection {
            name: "test".into(),
            node_pointer: 0,
            ruleset: RuleSet::Hecras70,
            headwater: side(0, headwater),
            tailwater: side(1, tailwater),
            crest: (0..=n).map(|i| [100.0 * i as f32, 20.0]).collect(),
            weir_coefficient: 3.0,
            weir_shape: "Ogee".into(),
            design_head: 5.0,
            maximum_submergence: 0.95,
            weir_decay_exponent: 1.0,
            segment_stations: (0..=n).map(|i| 100.0 * i as f32).collect(),
            segment_cells: (0..n).map(|i| [i, i]).collect(),
            gates: Vec::new(),
            culverts: None,
            crest_laws: false,
            dry_head_stop: false,
        }
    }

    #[test]
    fn flow_back_over_a_dry_head_water_piece_stops_only_behind_its_switch() {
        let mut link = connection(&[10.0], &[10.0]);
        let pieces = link.crest_pieces().unwrap();
        let run = |link: &MeshConnection, head: f64, tail: f64| {
            link.exchange(&pieces, 0.0, &[head], &[tail], [&[head], &[tail]], None)
        };
        // Head water under the crest, tail water over it: zero flow by default.
        assert_eq!(run(&link, 18.0, 22.0).unwrap().weir_cfs, 0.0);
        link.dry_head_stop = true;
        let error = run(&link, 18.0, 22.0).unwrap_err();
        assert!(error.contains("reverse crest flow"), "{error}");
        // Both under the crest, or the head water alone over it, are not stopped.
        assert_eq!(run(&link, 18.0, 19.0).unwrap().weir_cfs, 0.0);
        assert!(run(&link, 22.0, 19.0).unwrap().weir_cfs > 0.0);
    }

    /// A connection without gates (derived BaldEagle p18, HEC-RAS 7.0.2) writes no gate output,
    /// refers its stages to the middle of the lowest run of the crest and may have a broad crest
    /// with sloping spans; an ogee crest with a sloping span stays refused.
    #[test]
    fn an_ungated_connection_has_a_weir_only_layout() {
        let mut link = connection(&[10.0; 3], &[10.0; 3]);
        link.crest = vec![[0.0, 30.0], [100.0, 20.0], [200.0, 20.0], [300.0, 30.0]];
        let error = link.crest_pieces().unwrap_err();
        assert!(error.contains("sloped crest spans"), "{error}");
        link.weir_shape = super::BROAD_CRESTED.into();
        let pieces = link.crest_pieces().unwrap();
        assert_eq!(pieces.first().unwrap().crest[0], 30.0);

        let geometry = link.output_geometry(None).unwrap();
        assert_eq!(geometry.gate_name, "");
        assert!(geometry.gate_cells.iter().all(Vec::is_empty));
        assert!(geometry.culvert.is_none());
        assert_eq!(geometry.reference_station, 150.0);

        let (head, tail) = ([24.0, 25.0, 24.0], [12.0, 13.0, 12.0]);
        let exchange = link
            .exchange(&pieces, 0.0, &head, &tail, [&head, &tail], None)
            .unwrap();
        assert!(exchange.weir_cfs > 0.0);
        assert_eq!(exchange.outlet_cfs(), 0.0);
        let sample = link.result_sample(&exchange);
        assert!(sample.culvert.is_none());
        assert_eq!(
            sample.structure[..4],
            [exchange.weir_cfs, exchange.weir_cfs, 25.0, 13.0]
        );
        assert_eq!(sample.gate[0], 0.0);
    }

    /// A broad crest with a gate group is not among the compared forms.
    #[test]
    fn only_an_ungated_broad_crest_is_compared() {
        let mut link = connection(&[10.0], &[10.0]);
        assert!(!link.is_ungated_broad_crest());
        link.weir_shape = super::BROAD_CRESTED.into();
        assert!(link.is_ungated_broad_crest());
    }

    #[test]
    fn a_partly_wet_piece_reads_the_tail_water_at_both_ends_of_the_whole_piece() {
        use super::{CrestLaw, ogee_piece};
        // The crest falls from 40 ft to 0 over 40 ft; water at 10 ft wets the last 10 ft.
        // `tail` holds the tail water at the dry and at the wet end.
        let flow = |tail: [f32; 2]| {
            ogee_piece(
                [0.0, 40.0],
                [40.0, 0.0],
                2.6,
                CrestLaw::Ogee { design_head: 5.0 },
                false,
                1.0,
                [0.0, 10.0],
                [(tail[1] - tail[0]) / 40.0, tail[0]],
            )
            .unwrap()
        };
        let level = flow([8.0, 8.0]);
        assert_eq!(level.stations, [30.0, 40.0]);
        // Only the mean of the two ends counts, and the dry end counts as much as the wet one.
        for tail in [[6.0, 10.0], [10.0, 6.0]] {
            let sloped = flow(tail);
            assert_eq!(sloped.stations, level.stations);
            assert!((sloped.mean_tail - 8.0).abs() < 1e-5);
            assert!((sloped.discharge / level.discharge - 1.0).abs() < 1e-5);
        }
        assert!(flow([9.0, 8.0]).discharge < level.discharge);
    }

    #[test]
    fn the_weir_decay_exponent_raises_only_the_submergence_factor() {
        use super::{CrestLaw, decayed, ogee_piece, ogee_submergence};
        let piece = |law, decay, tail: f32| {
            ogee_piece(
                [0.0, 100.0],
                [20.0, 20.0],
                3.0,
                law,
                false,
                decay,
                [0.0, 25.0],
                [0.0, tail],
            )
            .unwrap()
            .discharge
        };
        let ogee = CrestLaw::Ogee { design_head: 5.0 };
        // Free flow: no factor, so the exponent has nothing to act on.
        assert_eq!(
            piece(ogee, 3.0, 10.0).to_bits(),
            piece(ogee, 1.0, 10.0).to_bits()
        );
        // Submerged: relative head (25 - 24) / 5 takes the Small Dams factor, cubed at 3.
        let free = piece(ogee, 1.0, 10.0);
        let factor = ogee_submergence(0.2);
        assert!(factor < 1.0);
        let relative = |q: f32, expected: f32| ((q / free) / expected - 1.0).abs();
        assert!(relative(piece(ogee, 1.0, 24.0), factor) < 1e-6);
        assert!(relative(piece(ogee, 3.0, 24.0), factor.powi(3)) < 1e-5);
        // A broad-crested crest decays the same way.
        let broad = |decay| piece(CrestLaw::BroadCrested, decay, 24.5);
        let free_broad = piece(CrestLaw::BroadCrested, 1.0, 10.0);
        let f = broad(1.0) / free_broad;
        assert!(f < 1.0);
        assert!(((broad(3.0) / free_broad) / f.powi(3) - 1.0).abs() < 1e-5);
        // The default exponent keeps the factor bit for bit.
        for x in [0.0_f32, 0.37, 0.999_9, 1.0] {
            assert_eq!(decayed(x, 1.0).to_bits(), x.to_bits());
        }
    }

    #[test]
    fn a_crest_below_the_cells_of_a_saved_segment_is_found_and_raised_with_a_step() {
        assert_eq!(connection(&[10.0], &[20.004]).crest_below_cells(), None);
        assert_eq!(
            connection(&[10.0], &[20.5]).crest_below_cells(),
            Some((0.0, 20.0, 20.5))
        );
        // Only the second segment lies under its cells; the shared station takes both.
        let link = connection(&[10.0, 10.0], &[10.0, 20.5]);
        assert_eq!(link.crest_below_cells(), Some((100.0, 20.0, 20.5)));
        assert_eq!(
            link.raised_crest(),
            [[0.0, 20.0], [100.0, 20.0], [100.0, 20.5], [200.0, 20.5]]
        );
    }

    /// The breach record of a structure at `station`: 40 ft wide at the bottom, down to 12 ft,
    /// with a pipe centre at 14 ft and a trigger at 18 ft, formed in an hour.
    fn breach_input(station: &str) -> crate::breach::Input {
        let row = |fields: &[&str]| fields.iter().map(|f| format!("{f:>8}")).collect::<String>();
        let lines = [
            "Breach Data".to_owned(),
            row(&["1"]),
            row(&[
                "1", station, ".5", "T", "F", "", "", "", "2.6", "0", "T", "T", "", "0",
            ]),
            row(&["40", "12", "", ".5", ".5", "T", "T", "1"]),
            row(&["18", "0.", "1", "14", "T", "F", "F", "", "", "F", "F"]),
            row(&["2"]),
            row(&["0", "0", "1", "1"]),
            "Hydrograph Data".to_owned(),
        ];
        crate::breach::read(&lines.join("\n"), 64.3481)
            .unwrap()
            .remove(0)
    }

    #[test]
    fn a_breach_moves_water_as_a_pipe_and_then_over_its_cut() {
        use super::MeshBreach;
        use crate::breach::Progress;
        let link = connection(&[10.0; 3], &[10.0; 3]);
        let pieces = link.crest_pieces().unwrap();
        let breach = MeshBreach::new(breach_input("150"), &link).unwrap();
        // Head water over the trigger and under the 20 ft crest, tail water under the opening.
        let (head, tail) = ([19.0; 3], [11.0; 3]);
        let step = |progress, start: f64| {
            let span = [start, start + 20.0];
            link.exchange(
                &pieces,
                0.0,
                &head,
                &tail,
                [&head, &tail],
                Some((&breach, progress, span)),
            )
            .unwrap()
        };
        let first = step(Progress::default(), 0.0);
        let pipe = first.pipe_cfs();
        assert!(pipe > 0.0);
        assert_eq!(first.weir_cfs, 0.0);
        assert_eq!(first.headwater, [(1, -f64::from(pipe))]);
        assert_eq!(first.tailwater, [(1, f64::from(pipe))]);
        assert_eq!(first.headwater_cfs, pipe);
        // The pipe grows until its top reaches the head water; then the cut carries the flow.
        let mut progress = first.breach.unwrap().progress;
        let mut start = 20.0;
        let open = loop {
            let next = step(progress, start);
            progress = next.breach.unwrap().progress;
            start += 20.0;
            if next.breach.unwrap().opening.unwrap().top.is_none() {
                break next;
            }
        };
        let cut = open.breach.unwrap();
        assert_eq!(open.pipe_cfs(), 0.0);
        assert!(open.weir_cfs > 0.0);
        assert_eq!(open.weir_cfs, cut.discharge);
        assert!(open.pieces.iter().all(|wet| wet.coefficient == 2.6));
        let opening = cut.opening.unwrap();
        let expected = opening.width * (19.0 - opening.bottom);
        assert!((cut.area - expected).abs() < 1e-3, "{cut:?}");
        // Water over the crest beside the open breach, or flow back through it, stops.
        let refused = |head: f64, tail: f64| {
            let (head, tail) = ([head; 3], [tail; 3]);
            link.exchange(
                &pieces,
                0.0,
                &head,
                &tail,
                [&head, &tail],
                Some((&breach, progress, [start, start + 20.0])),
            )
            .unwrap_err()
        };
        assert!(refused(21.0, 11.0).contains("beside an open breach"));
        assert!(refused(18.0, 19.0).contains("reverse flow through a breach"));
        // The full cut is 40 + 2 x 4 ft wide: it needs 24 ft of level crest on both sides.
        assert!(MeshBreach::new(breach_input("24"), &link).is_ok());
        assert!(MeshBreach::new(breach_input("23"), &link).is_err());

        // Unequal slopes (left 0.25 -> 22 ft reach, right 0.75 -> 26 ft reach) enforce asymmetric
        // crest extents and place the wider wing on the high-station side.
        let asym_input = |station: &str| {
            let row =
                |fields: &[&str]| fields.iter().map(|f| format!("{f:>8}")).collect::<String>();
            let lines = [
                "Breach Data".to_owned(),
                row(&["1"]),
                row(&[
                    "1", station, ".5", "T", "F", "", "", "", "2.6", "0", "T", "T", "", "0",
                ]),
                row(&["40", "12", "", ".25", ".75", "T", "T", "1"]),
                row(&["18", "0.", "1", "14", "T", "F", "F", "", "", "F", "F"]),
                row(&["2"]),
                row(&["0", "0", "1", "1"]),
                "Hydrograph Data".to_owned(),
            ];
            crate::breach::read(&lines.join("\n"), 64.3481)
                .unwrap()
                .remove(0)
        };
        assert!(MeshBreach::new(asym_input("22"), &link).is_ok());
        assert!(MeshBreach::new(asym_input("21"), &link).is_err());
        assert!(MeshBreach::new(asym_input("274"), &link).is_ok());
        assert!(MeshBreach::new(asym_input("275"), &link).is_err());
        let asym_breach = MeshBreach::new(asym_input("150"), &link).unwrap();
        let pieces = link.breach_pieces(
            &asym_breach,
            crate::breach::Opening {
                width: 40.0,
                bottom: 12.0,
                left_slope: 0.25,
                right_slope: 0.75,
                top: None,
            },
        );
        assert_eq!(pieces.first().unwrap().start, 128.0);
        assert_eq!(pieces.last().unwrap().end, 176.0);
    }

    #[test]
    fn bald_eagle_p18_spillway_pieces_match_native() {
        // Linux 7.0.1 one-core p18, steps 12392-12396: retained piece stations, headwater and
        // tailwater lines and discharges. The first two pieces are submerged.
        const CALLS: [[u32; 7]; 9] = [
            [
                0x45096a66, 0x451a4e66, 0xb7b5e044, 0x4425f5ea, 0x3758979f, 0x4424ea65, 0x46782125,
            ],
            [
                0x451a4e66, 0x4529fa8f, 0xb82904ef, 0x4425f8db, 0x3758979f, 0x4424ea65, 0x4665e503,
            ],
            [
                0x4529fa8f, 0x45322000, 0xb82904ef, 0x4425f8db, 0xbd5b96a0, 0x4447f74d, 0x45f33d0c,
            ],
            [
                0x45096a66, 0x451a4e66, 0xb7b5e044, 0x4425f64a, 0x375b4429, 0x4424eab1, 0x4678750a,
            ],
            [
                0x451a4e66, 0x4529fa8f, 0xb829a1b5, 0x4425f941, 0x375b4429, 0x4424eab1, 0x466632dd,
            ],
            [
                0x4529fa8f, 0x45322000, 0xb829a1b5, 0x4425f941, 0xbd5b9d7a, 0x4447f8f4, 0x45f391ec,
            ],
            [
                0x45096a66, 0x451a4e66, 0xb7b3fb43, 0x4425f6a1, 0x375b4429, 0x4424eb03, 0x4678c81c,
            ],
            [
                0x451a4e66, 0x4529fa8f, 0xb82a3e7a, 0x4425f9a7, 0x375b4429, 0x4424eb03, 0x466680c0,
            ],
            [
                0x4529fa8f, 0x45322000, 0xb82a3e7a, 0x4425f9a7, 0xbd5ba496, 0x4447faa7, 0x45f3e5f6,
            ],
        ];
        for call in CALLS {
            let v = call.map(f32::from_bits);
            let q =
                ogee_piece_discharge([v[0], v[1]], 657.0, 3.82, 20.0, [v[2], v[3]], [v[4], v[5]])
                    .unwrap();
            assert_eq!(q.to_bits(), call[6], "{q} vs native {}", v[6]);
        }
    }
}
