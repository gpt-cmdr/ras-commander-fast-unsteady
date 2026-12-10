//! Geometry-completed layout of an SA/2D connection between two 2D flow areas.
//!
//! Native keeps an independent perimeter face-point map on each side. The saved segment axis
//! merges both maps' interior stations inside the centerline profile, and each segment and gate
//! opening reports the perimeter cell that holds its start on each side.

use crate::geometry::{FlowArea, Geometry};
use crate::regime::RegimeExit;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_results::twod::{MeshLinkGeometry, MeshLinkSample};

const STRUCTURES: &str = "Geometry/Structures";
const PROFILE: &str = "Geometry/Structures/Profile Data";
const TABLES: &str = "Geometry/Structures/Table Info";
const GATES: &str = "Geometry/Structures/Gate Groups/Attributes";
const OPENINGS: &str = "Geometry/Structures/Gate Groups/Openings/Attributes";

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
    /// cells, or at a map end the perimeter face outside the map.
    pub point_faces: Vec<usize>,
    /// Physical cells of each point face.
    pub point_face_cells: Vec<Vec<usize>>,
    /// Minimum elevation of each point face.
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
    pub openings: Vec<GateOpening>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeshConnection {
    pub name: String,
    pub node_pointer: i32,
    pub headwater: ConnectionSide,
    pub tailwater: ConnectionSide,
    /// Centerline crest profile `[station, elevation]`.
    pub crest: Vec<[f32; 2]>,
    pub weir_coefficient: f32,
    pub weir_shape: String,
    pub design_head: f32,
    pub maximum_submergence: f32,
    /// Saved `HW TW Segments/HW TW Station`.
    pub segment_stations: Vec<f32>,
    /// Headwater and tailwater cell of each saved segment.
    pub segment_cells: Vec<[usize; 2]>,
    pub gates: Vec<GateGroup>,
}

impl MeshConnection {
    /// Read every Weir/Gate/Culverts connection whose two sides are different 2D areas.
    pub fn read_all(bundle: &Bundle, geometry: &Geometry) -> Result<Vec<Self>, String> {
        let h = &bundle.h5;
        let attributes = format!("{STRUCTURES}/Attributes");
        if !h.exists(&attributes)? {
            return Ok(Vec::new());
        }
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
        let ids = h.compound_number(&format!("{STRUCTURES}/Default Weir Connectivity"), "SID")?;
        let tags = h.compound_strings(
            &format!("{STRUCTURES}/Default Weir Connectivity"),
            &["HW/TW", "RS/FP"],
        )?;
        let point_stations = h.compound_f32(
            &format!("{STRUCTURES}/Default Weir Connectivity"),
            "Station",
        )?;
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
        let [widths, heights, inverts, sluice] =
            ["Width", "Height", "Invert", "Sluice Coef"].map(gate_field);
        let (widths, heights, inverts, sluice) = (widths?, heights?, inverts?, sluice?);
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
                let rows: Vec<_> = tags
                    .iter()
                    .zip(&ids)
                    .zip(&point_stations)
                    .filter(|&((row, &sid), _)| sid == id as f64 && row[0] == tag)
                    .map(|((row, _), &station)| (row[1].clone(), station))
                    .collect();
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
                    openings,
                });
            }
            result.push(MeshConnection {
                name,
                node_pointer: i32::try_from(nodes[id] as i64)
                    .map_err(|_| "connection node pointer exceeds int32")?,
                headwater,
                tailwater,
                crest,
                weir_coefficient: coefficients[id],
                weir_shape: item[6].clone(),
                design_head: design_heads[id],
                maximum_submergence: submergence[id],
                segment_stations,
                segment_cells,
                gates,
            });
        }
        Ok(result)
    }
}

/// One crest piece in native job-initialisation order.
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
    pub discharge: f32,
    /// Wetted start and end stations.
    pub stations: [f32; 2],
    /// Headwater stage at the wetted start and end.
    pub water: [f32; 2],
    pub mean_head: f32,
    pub mean_tail: f32,
    /// Tailwater line at the wetted start and end.
    pub tail: [f32; 2],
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
    pub weir_cfs: f32,
    /// Transfer the headwater area books as outflow: native sums the
    /// crest transfers of the headwater faces in float32, in face order, then adds the gate
    /// flow (BaldEagle p18 Upper, 12,480 of 12,480 recorded Windows 7.0.2 steps).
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
}

impl MeshExchange {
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
    /// face transfers in face order.
    fn flush(&mut self, groups: Vec<(usize, usize, f32, f32)>) -> f32 {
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
            for (areas, face) in [
                (&mut self.headwater_areas, hw),
                (&mut self.tailwater_areas, tw),
            ] {
                match areas.iter_mut().find(|(f, _)| *f == face) {
                    Some((_, total)) => *total += area,
                    None => areas.push((face, area)),
                }
            }
        }
        headwater_sum
    }
}

impl MeshConnection {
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
        if crest
            .windows(2)
            .any(|pair| pair[0][0] != pair[1][0] && pair[0][1] != pair[1][1])
        {
            return Err(format!(
                "{}: sloped crest spans are not qualified for two-mesh routing",
                self.name
            ));
        }
        let [first, last] = [crest[0][0], crest[crest.len() - 1][0]];
        let breaks_of = |side: &ConnectionSide| {
            let mut breaks = Vec::new();
            for pair in side.stations.windows(2) {
                breaks.push(pair[0]);
                breaks.push((pair[0] + pair[1]) * 0.5);
            }
            breaks.push(side.stations[side.stations.len() - 1]);
            breaks
        };
        let headwater_breaks = breaks_of(&self.headwater);
        let mut breaks: Vec<f32> = headwater_breaks
            .iter()
            .chain(&breaks_of(&self.tailwater))
            .copied()
            .filter(|&x| first < x && x < last)
            .collect();
        breaks.sort_unstable_by(f32::total_cmp);
        breaks.dedup();
        let piece = |start: f32, end: f32, level: [f32; 2]| CrestPiece {
            start,
            end,
            crest: level,
            headwater: self.headwater.interval(start),
            tailwater: self.tailwater.interval(start),
        };
        let mut pieces = Vec::new();
        let mut after_step = false;
        for pair in crest.windows(2) {
            let [[x0, z0], [x1, z1]] = [pair[0], pair[1]];
            if x0 == x1 {
                pieces.push(piece(x0, x1, [z0, z1]));
                after_step = true;
                continue;
            }
            let mut x = x0;
            if after_step {
                let side = &self.headwater;
                let i = side.interval(x0);
                let middle = (side.stations[i] + side.stations[i + 1]) * 0.5;
                if middle < x0 {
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
                pieces.push(piece(x, b, [z0, z0]));
                x = b;
            }
            pieces.push(piece(x, x1, [z0, z1]));
        }
        Ok(pieces)
    }

    /// Native face-point stages `[left, right]` of one side.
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
    fn half_lines(side: &ConnectionSide, stage: &[f64], previous: &[f64]) -> Vec<[[f32; 2]; 2]> {
        let points = Self::face_point_stages(side, stage, previous);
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

    /// The half line that native applies to a piece: the first half when the
    /// piece centre lies before the first midpoint of the side after the start of the saved
    /// segment holding the piece, the second half otherwise.
    fn piece_line(
        &self,
        side: &ConnectionSide,
        lines: &[[[f32; 2]; 2]],
        piece: &CrestPiece,
        interval: usize,
    ) -> [f32; 2] {
        let k = self
            .segment_stations
            .partition_point(|&station| station <= piece.start)
            .clamp(1, self.segment_stations.len())
            - 1;
        let key = self.segment_stations[k];
        let split = side
            .stations
            .windows(2)
            .map(|pair| (pair[0] + pair[1]) * 0.5)
            .find(|&middle| middle > key)
            .unwrap_or(f32::INFINITY);
        lines[interval][usize::from((piece.start + piece.end) * 0.5 >= split)]
    }

    /// Explicit exchange from the start-of-step stages of both meshes: free sluice openings
    /// and wetted ogee crest pieces. Each transfer leaves the headwater perimeter face and
    /// enters the tailwater perimeter face that hold its station.
    pub fn exchange(
        &self,
        pieces: &[CrestPiece],
        opening: f32,
        headwater_stage: &[f64],
        tailwater_stage: &[f64],
        previous: [&[f64]; 2],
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
        for group in &self.gates {
            if opening > group.height {
                return Err(RegimeExit::new(
                    &self.name,
                    "gate opening",
                    "gate opening exceeds the group height",
                )
                .head(opening)
                .margin(group.height - opening)
                .to_string());
            }
            for gate in &group.openings {
                let head = headwater_stage[gate.headwater_cell] as f32 - group.invert;
                let tail = tailwater_stage[gate.tailwater_cell] as f32;
                if gate_flows.is_empty() {
                    result.gate_stages = [headwater_stage[gate.headwater_cell] as f32, tail];
                }
                if opening > 0.0 && (head <= 1.25 * opening || tail - group.invert >= 0.67 * head) {
                    // Free flow needs head > 1.25 opening and tailwater depth < 0.67 head.
                    let margin = (head - 1.25 * opening).min(0.67 * head - (tail - group.invert));
                    return Err(RegimeExit::new(
                        &self.name,
                        "free sluice",
                        "gate left the free sluice range",
                    )
                    .head(head)
                    .margin(margin)
                    .to_string());
                }
                let q = crate::native_pow::pow32(64.3481, 0.5)
                    * group.sluice_coefficient
                    * group.width
                    * opening
                    * crate::native_pow::pow32(head.max(0.0), 0.5);
                result.gate_cfs += q;
                result.openings.push((gate.station, q));
                let hw = self.headwater.faces[self.headwater.interval(gate.station)];
                let tw = self.tailwater.faces[self.tailwater.interval(gate.station)];
                let area = ((group.invert + opening) - group.invert) * group.width;
                // Native reports the area of one opening, not the group total.
                result.gate_area = area;
                MeshExchange::push(&mut gate_flows, hw, tw, q, area);
            }
        }
        let _ = result.flush(gate_flows);
        // Native evaluates the crest by connection segment: it sums the discharge
        // of the segment's pieces in float32, keeps one running float32 total of the crest flow
        // area, and gives each segment the change of that total. the native routine then adds the
        // segments to their perimeter faces in segment order (BaldEagle p18 face 58 at 28.83 h).
        let mut crest_flows: Vec<(usize, usize, f32, f32)> = Vec::new();
        // Segment index and the running area total where each segment starts.
        let mut crest_segments: Vec<(usize, f32)> = Vec::new();
        let mut total_area = 0.0_f32;
        for piece in pieces {
            if piece.end <= piece.start || piece.crest[0] != piece.crest[1] {
                continue;
            }
            let water = self.piece_line(&self.headwater, &hw_lines, piece, piece.headwater);
            let tail = self.piece_line(&self.tailwater, &tw_lines, piece, piece.tailwater);
            let crest = piece.crest[0];
            let at = |[a, b]: [f32; 2], x: f32| a * x + b;
            if at(water, piece.start) <= crest && at(water, piece.end) <= crest {
                continue;
            }
            if at(tail, piece.start) > at(water, piece.start)
                || at(tail, piece.end) > at(water, piece.end)
            {
                let margin = (at(water, piece.start) - at(tail, piece.start))
                    .min(at(water, piece.end) - at(tail, piece.end));
                return Err(RegimeExit::new(
                    &self.name,
                    "free ogee crest",
                    "reverse crest flow is not qualified",
                )
                .head(at(water, piece.start) - crest)
                .margin(margin)
                .to_string());
            }
            let OgeeFlow {
                discharge: q,
                stations: wet,
                water: wet_water,
                mean_head,
                mean_tail,
                tail: wet_tail,
            } = ogee_piece(
                [piece.start, piece.end],
                crest,
                self.weir_coefficient,
                self.design_head,
                water,
                tail,
            )
            .ok_or_else(|| {
                RegimeExit::new(
                    &self.name,
                    "free ogee crest",
                    format!(
                        "unqualified water line on crest piece [{}, {}]",
                        piece.start, piece.end
                    ),
                )
                .head(at(water, piece.start) - crest)
                .to_string()
            })?;
            let hw = self.headwater.faces[piece.headwater];
            let tw = self.tailwater.faces[piece.tailwater];
            result.weir_cfs += q;
            result.pieces.push(WetPiece {
                piece: *piece,
                discharge: q,
                stations: wet,
                water: wet_water,
                mean_head,
                mean_tail,
                tail: wet_tail,
            });
            // The connection area averages the two end heads, as the reported flow area does.
            let before = total_area;
            total_area += (wet[1] - wet[0])
                * (((wet_water[0] - crest) + (wet_water[1] - crest)) * 0.5).max(0.0);
            let segment = self
                .segment_stations
                .partition_point(|&station| station <= piece.start)
                .clamp(1, self.segment_stations.len())
                - 1;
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
        result.headwater_cfs = result.flush(crest_flows) + result.gate_cfs;
        Ok(result)
    }

    /// Native `SA 2D Area Conn` geometry of this connection.
    pub fn output_geometry(&self) -> Result<MeshLinkGeometry, String> {
        let [group] = self.gates.as_slice() else {
            return Err(format!("{}: output requires one gate group", self.name));
        };
        if group.openings.is_empty() {
            return Err(format!("{}: gate group without openings", self.name));
        }
        let ids = |values: &[usize]| values.iter().map(|&v| v as i32).collect::<Vec<_>>();
        let sides = [&self.headwater, &self.tailwater];
        let stations: Vec<f32> = group.openings.iter().map(|o| o.station).collect();
        Ok(MeshLinkGeometry {
            connection_name: self.name.clone(),
            gate_name: group.name.clone(),
            node_pointer: self.node_pointer,
            starting_station: self.segment_stations[0],
            reference_station: stations.iter().sum::<f32>() / stations.len() as f32,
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
                group
                    .openings
                    .iter()
                    .map(|o| o.headwater_cell as i32)
                    .collect(),
                group
                    .openings
                    .iter()
                    .map(|o| o.tailwater_cell as i32)
                    .collect(),
            ],
        })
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
            .map(|&x| {
                let i = side.interval(x);
                let [x0, x1] = [side.stations[i], side.stations[i + 1]];
                let [z0, z1] = [points[i], points[i + 1]];
                z1 + ((x1 - x) * (z1 - z0)) / (x0 - x1)
            })
            .collect()
    }

    /// One output row of the connection from the exchange evaluated for that step.
    pub fn result_sample(&self, exchange: &MeshExchange) -> MeshLinkSample {
        let group = &self.gates[0];
        let [stage, tail] = exchange.gate_stages;
        let gate_submergence = if exchange.gate_cfs > 0.0 {
            let ratio = (tail - group.invert).max(0.0) / (stage - group.invert);
            ratio * exchange.gate_cfs / exchange.gate_cfs
        } else {
            0.0
        };
        let mut weir = [
            exchange.weir_cfs,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            0.0,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ];
        if !exchange.pieces.is_empty() {
            let mut width = 0.0_f32;
            let mut area = 0.0_f32;
            let mut depth = 0.0_f32;
            let mut submerged = 0.0_f32;
            let mut weighted = 0.0_f32;
            let [mut start, mut end] = [f32::INFINITY, f32::NEG_INFINITY];
            for wet in &exchange.pieces {
                let crest = wet.piece.crest[0];
                let length = wet.stations[1] - wet.stations[0];
                width += length;
                // Native forms the flow area from the two end heads, not the mean stage.
                area += length * (((wet.water[0] - crest) + (wet.water[1] - crest)) * 0.5);
                weighted += wet.discharge * self.weir_coefficient;
                // Native's maximum depth is the headwater above the higher of the crest and the
                // tailwater line, at either wetted end (qualified on p18 rows 375-431, where the
                // tailwater line rises over the crest at a piece start).
                for k in 0..2 {
                    depth = depth.max(wet.water[k] - crest.max(wet.tail[k]));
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
        let segment = |x: f32| {
            self.segment_stations
                .partition_point(|&station| station <= x)
                .clamp(1, self.segment_stations.len())
                - 1
        };
        for &(station, q) in &exchange.openings {
            segment_flows[segment(station)] += q;
        }
        for wet in &exchange.pieces {
            segment_flows[segment(wet.piece.start)] += wet.discharge;
        }
        let cells = [&exchange.headwater_cells, &exchange.tailwater_cells]
            .map(|v| v.iter().map(|&z| z as f32).collect());
        MeshLinkSample {
            gate: [
                exchange.gate_cfs,
                exchange.gate_opening,
                stage,
                tail,
                exchange.gate_area,
                gate_submergence,
            ],
            structure: [
                exchange.gate_cfs + exchange.weir_cfs,
                exchange.weir_cfs,
                stage,
                tail,
                exchange.gate_cfs,
            ],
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

fn read_side(
    name: &str,
    tag: &str,
    index: usize,
    area: &FlowArea,
    rows: &[(String, f32)],
) -> Result<ConnectionSide, String> {
    let invalid = || format!("{name}: {tag} requires an ordered perimeter face-point map");
    if rows.len() < 2 {
        return Err(invalid());
    }
    let mut face_points = Vec::with_capacity(rows.len());
    let mut stations = Vec::with_capacity(rows.len());
    for (point, station) in rows {
        let point = point
            .parse::<usize>()
            .ok()
            .filter(|&point| point < area.mesh.face_points.len())
            .ok_or_else(invalid)?;
        if !station.is_finite() || stations.last().is_some_and(|&last| *station < last) {
            return Err(invalid());
        }
        face_points.push(point);
        stations.push(*station);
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
            .ok_or_else(|| format!("{name}: {tag} face point {j} has no stage face"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let point_face_cells: Vec<Vec<usize>> = point_faces
        .iter()
        .map(|&face| {
            mesh.faces[face]
                .cells
                .iter()
                .copied()
                .filter(|&cell| mesh.is_physical_cell(cell))
                .collect()
        })
        .collect();
    let point_face_inverts = point_faces
        .iter()
        .map(|&face| mesh.faces[face].minimum_elevation)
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

/// Native free ogee correction for the qualified approach-height ratio 0.6.
fn ogee_ratio(head_ratio: f32) -> f32 {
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
fn ogee_submergence(relative_head: f32) -> f32 {
    const HEAD: [f32; 8] = [0.0, 0.052, 0.086, 0.23, 0.34, 0.495, 0.705, 0.85];
    const LOSS: [f32; 8] = [100.0, 60.0, 40.0, 10.0, 6.0, 3.0, 1.0, 0.0];
    let x = relative_head.clamp(0.0001, 0.85);
    let i = HEAD.partition_point(|&v| v <= x).min(HEAD.len() - 1);
    let fraction = (x - HEAD[i - 1]) / (HEAD[i] - HEAD[i - 1]);
    let loss = LOSS[i - 1] - fraction * (LOSS[i - 1] - LOSS[i]);
    (100.0 - loss) * 0.01
}

fn interpolate([left, right]: [f32; 2], x: f32, [low, high]: [f32; 2]) -> f32 {
    (high - low) * (right - x) / (left - right) + high
}

/// Discharge of one level ogee crest piece between two meshes, as native returns
/// it for a water line within 0.0001 ft/ft of the crest grade.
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
        crest,
        coefficient,
        design_head,
        water_line,
        tail_line,
    )
    .map(|flow| flow.discharge)
}

/// Native for a level crest: where the water line falls to the crest elevation.
///
/// Differences are formed in float32 relative to `(x0, w0)` and the intersection in higher
/// precision; float64 reproduces it because the products are exact.
fn crest_intersection(x: [f32; 2], water: [f32; 2], crest: f32) -> Option<(f32, f32)> {
    let run = f64::from(x[1] - x[0]);
    let rise = f64::from(water[1] - water[0]);
    let below = f64::from(crest - water[0]);
    if rise == 0.0 {
        return None;
    }
    let along = if run == 0.0 {
        0.0
    } else {
        ((run * below) / rise) as f32
    };
    let up = ((rise * below) / rise) as f32;
    Some((along + x[0], up + water[0]))
}

/// Discharge of one ogee piece with its wetted stations, end stages and mean heads.
struct OgeeFlow {
    discharge: f32,
    stations: [f32; 2],
    water: [f32; 2],
    mean_head: f32,
    mean_tail: f32,
    tail: [f32; 2],
}

/// Ogee piece discharge with its wetted stations and mean head.
///
/// A partly wet piece is first clipped at the station where its water line meets the crest
///. The discharge then uses the head at the clipped start, so a piece wetted only
/// towards its end carries no flow, as native reports.
fn ogee_piece(
    [start, end]: [f32; 2],
    crest: f32,
    coefficient: f32,
    design_head: f32,
    [water_slope, water_intercept]: [f32; 2],
    [tail_slope, tail_intercept]: [f32; 2],
) -> Option<OgeeFlow> {
    if end <= start {
        return None;
    }
    let mut x = [start, end];
    let mut water = x.map(|x| water_slope * x + water_intercept);
    if water[0] <= crest && water[1] <= crest {
        return None;
    }
    if (water[0] < crest || water[1] < crest)
        && let Some((station, stage)) = crest_intersection(x, water, crest)
    {
        let dry = usize::from(crest <= water[0]);
        x[dry] = station;
        water[dry] = stage;
    }
    let tail = x.map(|x| tail_slope * x + tail_intercept);
    let pow = crate::native_pow::pow32;
    // Native forms the mean head from the mean water stage, not from the two end heads.
    let mean_water = (water[0] + water[1]) * 0.5;
    let mean_head = mean_water - crest;
    let mut discharge = if water_slope.abs() <= 0.0001 {
        (coefficient * (x[1] - x[0])) * pow((water[0] - crest).max(0.0), 1.5)
    } else {
        // Sloped line: integrate the head along the piece from the line itself.
        let offset = water_intercept - crest;
        let [h0, h1] = [0, 1].map(|k| {
            if (water[k] - crest).abs() <= 0.0001 {
                0.0
            } else {
                (x[k] * water_slope + offset).max(0.0)
            }
        });
        (0.4 * coefficient * (pow(h1, 2.5) - pow(h0, 2.5))) / water_slope
    };
    let mean_tail = (tail[0] + tail[1]) * 0.5;
    if mean_tail > crest {
        discharge *= ogee_submergence((mean_water - mean_tail) / mean_head);
    }
    Some(OgeeFlow {
        discharge: discharge * ogee_ratio(mean_head / design_head),
        stations: x,
        water,
        mean_head,
        mean_tail,
        tail,
    })
}

#[cfg(test)]
mod tests {
    use super::ogee_piece_discharge;

    #[test]
    fn bald_eagle_p18_spillway_pieces_match_native() {
        // BaldEagle p18, steps 12392-12396: stations, headwater and tailwater lines, and the
        // piece discharges. The first two pieces are submerged.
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

#[cfg(test)]
mod ogee_tests {
    use super::ogee_ratio;

    /// The mesh-connection table carries the correction past the design head (knots 1.35 and
    /// 1.6) and holds its last value beyond; the storage-connection table in `coupling.rs`
    /// stops at 1.0 and refuses above it. Both pass through (1.0, 1.0). Pinned, not endorsed:
    /// whether native extends the curve for a storage connection awaits a native case.
    #[test]
    fn ratio_continues_smoothly_past_the_design_head() {
        assert_eq!(ogee_ratio(1.0), 1.0);
        let above = ogee_ratio(1.0001);
        assert!(above > 1.0 && above < 1.0001, "{above}");
        // Between the 1.0 and 1.35 knots the slope is (1.04 - 1.0) / 0.35.
        assert!(
            (above - (1.0 + 0.0001 * (0.04 / 0.35))).abs() < 1e-6,
            "{above}"
        );
        assert_eq!(ogee_ratio(1.6), 1.07);
        assert_eq!(ogee_ratio(5.0), 1.07, "held at the last knot");
    }
}
