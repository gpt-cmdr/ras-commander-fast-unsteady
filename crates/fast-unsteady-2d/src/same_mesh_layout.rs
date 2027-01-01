//! Geometry-completed layout of an SA/2D connection inside one 2D area (design C, gate C1).
//!
//! Native preprocessing writes each same-mesh connection into the execution sidecar (`.x##`) as
//! one `Conn` record of 8-character fields:
//!
//! - the headwater face-point map: (face point, weir station) pairs along the centerline;
//! - the headwater cell of each face between consecutive face points;
//! - the tailwater map (the same face points and stations) and the tailwater cells;
//! - the crest profile on the weir axis, clipped to the face-point stations.
//!
//! The reader takes the layout from that record, because native's own connection outputs use
//! its printed values: the saved stations are the printed stations less the printed first
//! station (`Starting Weir Sta`). It cross-checks the record against the geometry HDF:
//!
//! - the face points equal `Geometry/Structures/Default Weir Connectivity` on both sides (a
//!   HEC-RAS 6.6 plan HDF has no such table, so this check is 7.0's only);
//! - each printed station agrees with the HDF station to the print precision;
//! - consecutive face points bound one interior mesh face;
//! - the headwater cell is the face's cell to the right of the centerline direction (first to
//!   last face point), and the tailwater cell the one to its left.
//!
//! Gate openings report the headwater and tailwater cells of the face interval that holds the
//! opening station. The per-face crest rule (how the solver applies the printed crest profile to
//! each face) is decided against native outputs at gate C2.

use crate::geometry::{FlowArea, Geometry};
use crate::weir_connectivity::WeirConnectivityTable;
use fast_unsteady_bundle::Bundle;

const STRUCTURES: &str = "Geometry/Structures";
const GATES: &str = "Geometry/Structures/Gate Groups/Attributes";
const OPENINGS: &str = "Geometry/Structures/Gate Groups/Openings/Attributes";

/// One gate opening and the face interval cells that hold its station.
#[derive(Debug, Clone, PartialEq)]
pub struct SameMeshOpening {
    pub name: String,
    pub station: f32,
    pub headwater_cell: usize,
    pub tailwater_cell: usize,
}

/// One gate group of a same-mesh connection.
#[derive(Debug, Clone, PartialEq)]
pub struct SameMeshGate {
    pub name: String,
    pub openings: Vec<SameMeshOpening>,
}

/// The layout of one same-mesh connection.
#[derive(Debug, Clone, PartialEq)]
pub struct SameMeshLayout {
    pub name: String,
    /// Row in `Geometry/Structures/Attributes`.
    pub structure: usize,
    /// Index of the 2D area in [`Geometry::areas`].
    pub area: usize,
    /// `SNN ID` of the structure (native `Node Pointer`).
    pub node_pointer: i32,
    /// Ordered face points along the centerline.
    pub face_points: Vec<usize>,
    /// Weir stations of the face points as native printed them (weir axis).
    pub stations: Vec<f32>,
    /// Mesh face between consecutive face points (one fewer than the face points).
    pub faces: Vec<usize>,
    /// Cell right of the centerline direction across each face.
    pub headwater_cells: Vec<usize>,
    /// Cell left of the centerline direction across each face.
    pub tailwater_cells: Vec<usize>,
    /// Crest profile (station, elevation) on the weir axis as native printed it: clipped to the
    /// face-point stations. How the solver applies it per face is decided at gate C2.
    pub crest: Vec<[f32; 2]>,
    pub gates: Vec<SameMeshGate>,
}

impl SameMeshLayout {
    /// `Starting Weir Sta`: the printed first station.
    pub fn starting_station(&self) -> f32 {
        self.stations[0]
    }

    /// Face-point stations as native saves them: printed station less the printed first station.
    pub fn output_stations(&self) -> Vec<f32> {
        let start = self.starting_station();
        self.stations.iter().map(|&s| s - start).collect()
    }

    /// Index of the face interval that holds `station`, clamped to the map.
    pub fn interval(&self, station: f32) -> usize {
        self.stations
            .partition_point(|&value| value <= station)
            .clamp(1, self.stations.len() - 1)
            - 1
    }

    /// Read every same-mesh connection of the bundle, in structure-table order.
    pub fn read_all(bundle: &Bundle, geometry: &Geometry) -> Result<Vec<Self>, String> {
        crate::same_mesh::collect_reads(
            "same-mesh connections",
            Self::read_each(bundle, geometry)?.into_iter(),
        )
    }

    /// A bad layout must not hide placement errors on other connections.
    pub(crate) fn read_each(
        bundle: &Bundle,
        geometry: &Geometry,
    ) -> Result<Vec<Result<Self, String>>, String> {
        let h = &bundle.h5;
        let attributes = format!("{STRUCTURES}/Attributes");
        if !h.exists(&attributes)? {
            return Ok(Vec::new());
        }
        let fields = h.compound_strings(
            &attributes,
            &[
                "Type",
                "US Type",
                "US SA/2D",
                "DS Type",
                "DS SA/2D",
                "Connection",
                "Mode",
            ],
        )?;
        // A mode-32 bridge is read by `crate::bridge`, beside these connections.
        let same: Vec<usize> = (0..fields.len())
            .filter(|&i| {
                let f = &fields[i];
                f[0] == "Connection"
                    && f[1] == "2D"
                    && f[3] == "2D"
                    && f[2] == f[4]
                    && f[6] != crate::bridge::MODE
            })
            .collect();
        if same.is_empty() {
            return Ok(Vec::new());
        }
        let nodes = h.compound_number(&attributes, "SNN ID")?;
        // A 6.6 plan HDF has no such table: the map is the sidecar's own there, and the mesh
        // checks below (interior faces, right/left cells) are what cross-checks the record.
        let connectivity = WeirConnectivityTable::read(bundle)?;
        let (gate_names, gate_ids) = if h.exists(GATES)? {
            (
                h.compound_strings(GATES, &["Name"])?,
                h.compound_number(GATES, "Structure ID")?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let (opening_names, opening_ids, opening_groups, opening_stations) =
            if h.exists(OPENINGS)? {
                (
                    h.compound_strings(OPENINGS, &["Name"])?,
                    h.compound_number(OPENINGS, "Structure ID")?,
                    h.compound_number(OPENINGS, "Gate Group ID")?,
                    h.compound_f32(OPENINGS, "Station")?,
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
        let sidecar = &bundle.summary.execution_sidecar.path;
        let text = std::fs::read(sidecar).map_err(|e| format!("{}: {e}", sidecar.display()))?;
        let text = String::from_utf8_lossy(&text);
        let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();

        let read = |id: usize| {
            let name = fields[id][5].clone();
            let area = geometry
                .areas
                .iter()
                .position(|a| a.name == fields[id][2])
                .ok_or_else(|| format!("{name}: unknown 2D area {:?}", fields[id][2]))?;
            let record = Record::find(&lines, &name)?;
            let hw_map = connectivity.side(id, &name, "HW")?;
            let tw_map = connectivity.side(id, &name, "TW")?;
            for (side, map, points, stations) in [
                ("HW", &hw_map, &record.hw_points, &record.hw_stations),
                ("TW", &tw_map, &record.tw_points, &record.tw_stations),
            ] {
                if map.len() != points.len()
                    || map.iter().zip(points).any(|(m, p)| m.0 != *p)
                    || map
                        .iter()
                        .zip(stations)
                        .any(|(m, &s)| !print_agrees(m.1, s))
                {
                    return Err(format!(
                        "{name}: {side} face-point map differs between {} and Default Weir Connectivity",
                        sidecar.display()
                    ));
                }
            }
            if record.hw_points != record.tw_points || record.hw_stations != record.tw_stations {
                return Err(format!("{name}: same-mesh HW and TW face maps differ"));
            }
            let flow_area = &geometry.areas[area];
            let (faces, right, left) = faces_and_sides(&name, flow_area, &record.hw_points)?;
            if right != record.hw_cells || left != record.tw_cells {
                return Err(format!(
                    "{name}: headwater/tailwater cells differ from the right/left rule"
                ));
            }
            let mut layout = SameMeshLayout {
                name: name.clone(),
                structure: id,
                area,
                node_pointer: i32::try_from(nodes[id] as i64)
                    .map_err(|_| format!("{name}: node pointer exceeds int32"))?,
                face_points: record.hw_points,
                stations: record.hw_stations,
                faces,
                headwater_cells: right,
                tailwater_cells: left,
                crest: record.crest,
                gates: Vec::new(),
            };
            for (group, gate) in gate_names.iter().enumerate() {
                if gate_ids[group] != id as f64 {
                    continue;
                }
                let group_index = layout.gates.len() as f64;
                let openings: Vec<_> = (0..opening_names.len())
                    .filter(|&k| opening_ids[k] == id as f64 && opening_groups[k] == group_index)
                    .map(|k| {
                        let i = layout.interval(opening_stations[k]);
                        SameMeshOpening {
                            name: opening_names[k][0].clone(),
                            station: opening_stations[k],
                            headwater_cell: layout.headwater_cells[i],
                            tailwater_cell: layout.tailwater_cells[i],
                        }
                    })
                    .collect();
                if openings.is_empty() {
                    return Err(format!("{name}: gate group {} has no openings", gate[0]));
                }
                layout.gates.push(SameMeshGate {
                    name: gate[0].clone(),
                    openings,
                });
            }
            Ok(layout)
        };
        Ok(same.into_iter().map(read).collect())
    }
}

/// A printed 8-character station agrees with the stored float32 to its print precision.
fn print_agrees(stored: f32, printed: f32) -> bool {
    let magnitude = f64::from(stored.abs().max(printed.abs()));
    (f64::from(stored) - f64::from(printed)).abs() <= 5e-4 + magnitude * 1e-6
}

/// Faces between consecutive face points and the cells right and left of the centerline.
type FacesAndSides = (Vec<usize>, Vec<usize>, Vec<usize>);

/// The interior face between each pair of consecutive face points, and the cells right and left
/// of the centerline direction across it.
fn faces_and_sides(name: &str, area: &FlowArea, points: &[usize]) -> Result<FacesAndSides, String> {
    let mesh = &area.mesh;
    let mut by_points = std::collections::HashMap::with_capacity(mesh.faces.len());
    for (index, face) in mesh.faces.iter().enumerate() {
        let mut key = face.points;
        key.sort_unstable();
        by_points.insert(key, index);
    }
    let (mut faces, mut right, mut left) = (Vec::new(), Vec::new(), Vec::new());
    for pair in points.windows(2) {
        let [a, b] = [pair[0], pair[1]];
        if a >= mesh.face_points.len() || b >= mesh.face_points.len() {
            return Err(format!("{name}: face point outside {:?}", area.name));
        }
        let mut key = [a, b];
        key.sort_unstable();
        let &face = by_points
            .get(&key)
            .ok_or_else(|| format!("{name}: face points {a} and {b} bound no face"))?;
        let cells = mesh.faces[face].cells;
        if !cells.iter().all(|&c| mesh.is_physical_cell(c)) {
            return Err(format!("{name}: face {face} is not an interior face"));
        }
        let [pa, pb] = [mesh.face_points[a], mesh.face_points[b]];
        let center = mesh.cells[cells[0]].center;
        let cross = (pb[0] - pa[0]) * (center[1] - pa[1]) - (pb[1] - pa[1]) * (center[0] - pa[0]);
        if cross == 0.0 {
            return Err(format!("{name}: cell {} lies on face {face}", cells[0]));
        }
        let (r, l) = if cross < 0.0 {
            (cells[0], cells[1])
        } else {
            (cells[1], cells[0])
        };
        faces.push(face);
        right.push(r);
        left.push(l);
    }
    Ok((faces, right, left))
}

/// Read the very same side lists used to place a link, before hydraulic checks
/// (for example, an unsupported remote outlet) can stop the model read.
pub(crate) fn boundary_cells(
    lines: &[&str],
    name: &str,
) -> Result<impl Iterator<Item = usize>, String> {
    let record = Record::find(lines, name)?;
    Ok(record.hw_cells.into_iter().chain(record.tw_cells))
}

/// One `Conn` record of the execution sidecar.
#[derive(Debug, PartialEq)]
struct Record {
    hw_points: Vec<usize>,
    hw_stations: Vec<f32>,
    hw_cells: Vec<usize>,
    tw_points: Vec<usize>,
    tw_stations: Vec<f32>,
    tw_cells: Vec<usize>,
    crest: Vec<[f32; 2]>,
}

/// Reads consecutive 8-character fields across lines.
struct Fields<'a> {
    lines: &'a [&'a str],
    line: usize,
    column: usize,
}

impl Fields<'_> {
    fn next(&mut self) -> Option<&str> {
        loop {
            let line = self.lines.get(self.line)?;
            if self.column < line.len() {
                let end = (self.column + 8).min(line.len());
                let field = line.get(self.column..end)?;
                self.column = end;
                return Some(field.trim());
            }
            self.line += 1;
            self.column = 0;
        }
    }

    fn take<T: std::str::FromStr>(&mut self, n: usize) -> Option<Vec<T>> {
        (0..n).map(|_| self.next()?.parse().ok()).collect()
    }

    fn pairs(&mut self, n: usize) -> Option<(Vec<usize>, Vec<f32>)> {
        let mut points = Vec::with_capacity(n);
        let mut stations = Vec::with_capacity(n);
        for _ in 0..n {
            points.push(self.next()?.parse().ok()?);
            stations.push(self.next()?.parse().ok()?);
        }
        Some((points, stations))
    }

    /// Finish the current line; the next block starts on a new line.
    fn end_line(&mut self) {
        if self.column > 0 {
            self.line += 1;
            self.column = 0;
        }
    }
}

impl Record {
    fn find(lines: &[&str], name: &str) -> Result<Self, String> {
        let invalid = || format!("{name}: invalid connection record in the execution sidecar");
        let mut found = lines.iter().enumerate().filter(|(_, l)| {
            l.starts_with("Conn ") && l.get(64..).is_some_and(|n| n.trim() == name)
        });
        let (header, _) = found
            .next()
            .ok_or_else(|| format!("{name}: no connection record in the execution sidecar"))?;
        if found.next().is_some() {
            return Err(format!(
                "{name}: more than one connection record in the execution sidecar"
            ));
        }
        let crest_count: usize = lines
            .get(header + 2)
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|t| t.parse().ok())
            .ok_or_else(invalid)?;
        let counts: Vec<&str> = lines
            .get(header + 3)
            .ok_or_else(invalid)?
            .split_whitespace()
            .collect();
        let [.., hw, tw, _] = counts.as_slice() else {
            return Err(invalid());
        };
        let (hw, tw): (usize, usize) = (
            hw.parse().map_err(|_| invalid())?,
            tw.parse().map_err(|_| invalid())?,
        );
        if hw < 2 || tw < 2 || crest_count < 2 {
            return Err(invalid());
        }
        let mut fields = Fields {
            lines,
            line: header + 4,
            column: 0,
        };
        let (hw_points, hw_stations) = fields.pairs(hw).ok_or_else(invalid)?;
        fields.end_line();
        let hw_cells = fields.take(hw - 1).ok_or_else(invalid)?;
        fields.end_line();
        let (tw_points, tw_stations) = fields.pairs(tw).ok_or_else(invalid)?;
        fields.end_line();
        let tw_cells = fields.take(tw - 1).ok_or_else(invalid)?;
        fields.end_line();
        let flat: Vec<f32> = fields.take(2 * crest_count).ok_or_else(invalid)?;
        fields.end_line();
        if fields.next() != Some("3.4E+38") {
            return Err(invalid());
        }
        let crest: Vec<[f32; 2]> = flat.as_chunks::<2>().0.to_vec();
        let ordered =
            |s: &[f32]| s.iter().all(|v| v.is_finite()) && s.windows(2).all(|w| w[0] <= w[1]);
        if !ordered(&hw_stations)
            || !ordered(&crest.iter().map(|p| p[0]).collect::<Vec<_>>())
            || crest.iter().any(|p| !p[1].is_finite())
        {
            return Err(invalid());
        }
        Ok(Self {
            hw_points,
            hw_stations,
            hw_cells,
            tw_points,
            tw_stations,
            tw_cells,
            crest,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic record in the native field layout (two faces, three crest points).
    const RECORD: &str = "\
Conn   6                                                        Test Weir
       T     3.1     .98       F              20       F       F       F       F
     3.1       3       T       4               T       1       F     .02       F
       T       1       F       0       F       F       F       0       0       F       3       3       T
      10-8.0E-02      11 100.125      12     200
       5       7
      10-8.0E-02      11 100.125      12     200
       4       6
-8.0E-02     683     150     657     200     683
 3.4E+38";

    #[test]
    fn reads_the_native_field_layout() {
        let lines: Vec<&str> = RECORD.lines().collect();
        let r = Record::find(&lines, "Test Weir").unwrap();
        assert_eq!(r.hw_points, [10, 11, 12]);
        assert_eq!(r.hw_stations, [-0.08, 100.125, 200.0]);
        assert_eq!(r.hw_cells, [5, 7]);
        assert_eq!(r.tw_points, r.hw_points);
        assert_eq!(r.tw_cells, [4, 6]);
        assert_eq!(r.crest, [[-0.08, 683.0], [150.0, 657.0], [200.0, 683.0]]);
        assert!(Record::find(&lines, "Other").is_err());
    }

    #[test]
    fn rejects_a_truncated_record() {
        let truncated: Vec<&str> = RECORD.lines().take(8).collect();
        assert!(Record::find(&truncated, "Test Weir").is_err());
    }

    #[test]
    fn print_precision_check() {
        assert!(print_agrees(-0.080_472_656, -0.08));
        assert!(print_agrees(262.239_4, 262.2394));
        assert!(!print_agrees(262.26, 262.2394));
    }
}
