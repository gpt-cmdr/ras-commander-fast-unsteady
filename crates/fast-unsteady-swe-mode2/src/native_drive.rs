//! Reads what drives a HEC-RAS 2D plan: its boundary lines, storage areas, connections, gates,
//! breaches and eddy viscosity coefficients.
//!
//! The lines, structures and storage areas come from the plan or result HDF file. Gate openings,
//! breaches and the lateral inflow of a storage area are only in the executable `.b##` file, so a plan
//! that has any of them needs it. Whatever this module does not run is a refusal that names it.

use std::collections::BTreeMap;
use std::path::Path;

use fast_unsteady_bundle::hdf::{H5, Value};

use crate::breach::read_records;
use crate::drive::{Drive, Driven, GateGroup, Line, LineLaw, MeshLink, Pool, PoolLink, Series};
use crate::hecras::Loaded;
use crate::lts::Eddy;
use crate::mesh::EdgeFace;
use crate::quarantine::Mode2Error;
use crate::structures::NO_FACE;

const UNSTEADY: &str = "Event Conditions/Unsteady";
const SERIES: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
/// An acre-foot in cubic feet.
const ACRE_FOOT: f64 = 43_560.0;

type Attributes = BTreeMap<String, Value>;

fn refuse(e: impl Into<String>) -> Mode2Error {
    Mode2Error::Input(e.into())
}

/// What a plan asks of Mode 2 besides its mesh and rain.
pub struct NativeDrive {
    pub driven: Driven,
    /// The plan's computation step, which paces a growing breach.
    pub step_s: f64,
    /// What the native run saved, by row, for grading: inflow of each line, flow of each connection
    /// from a storage area and inside the area, stage of each storage area. Empty where it saved none.
    pub line_flow: Vec<Vec<f64>>,
    pub link_flow: Vec<Vec<f64>>,
    pub mesh_link_flow: Vec<Vec<f64>>,
    pub pool_stage: Vec<Vec<f64>>,
}

/// Column `k` of a saved table of the base output; empty when there is none.
fn column(h: &H5, name: &str, k: usize) -> Result<Vec<f64>, Mode2Error> {
    let at = format!("{SERIES}/{name}");
    if !h.exists(&at).map_err(refuse)? {
        return Ok(Vec::new());
    }
    let (shape, v) = h.f32_array(&at).map_err(refuse)?;
    let width = shape.get(1).map_or(1, |w| *w as usize);
    Ok(v.iter()
        .skip(k)
        .step_by(width.max(1))
        .map(|x| f64::from(*x))
        .collect())
}

fn number(a: &Attributes, key: &str) -> Option<f64> {
    match a.get(key)? {
        Value::Floats(v) => v.first().copied(),
        Value::Ints(v) => v.first().map(|v| *v as f64),
        v => v.as_f64(),
    }
}

fn text<'a>(a: &'a Attributes, key: &str) -> &'a str {
    match a.get(key) {
        Some(Value::Text(s)) => s.trim(),
        Some(Value::Texts(v)) => v.first().map_or("", |s| s.trim()),
        _ => "",
    }
}

fn numbers(a: &Attributes, key: &str) -> Vec<f64> {
    match a.get(key) {
        Some(Value::Floats(v)) => v.clone(),
        Some(Value::Ints(v)) => v.iter().map(|v| *v as f64).collect(),
        Some(v) => v.as_f64().into_iter().collect(),
        None => Vec::new(),
    }
}

/// The eddy viscosity the plan asks for; none when it is off or every coefficient is zero. Mode 2 has
/// the conservative form only, so a plan with the other one and a coefficient is refused.
pub fn plan_eddy(path: &Path) -> Result<Option<Eddy>, Mode2Error> {
    let h = H5::open(path).map_err(refuse)?;
    let a = h.attrs("Plan Data/Plan Parameters").map_err(refuse)?;
    let of = |k: &str| number(&a, &format!("2D {k} Mixing Coefficient")).unwrap_or(0.0);
    let eddy = Eddy {
        longitudinal: of("Longitudinal"),
        transverse: of("Transverse"),
        smagorinsky: of("Smagorinsky"),
    };
    let form = text(&a, "2D Turbulence Formulation");
    h.verify_source().map_err(refuse)?;
    match (eddy.some(), form) {
        (None, _) | (_, "None" | "") => Ok(None),
        (some, "Conservative") => Ok(some),
        (Some(_), other) => Err(refuse(format!(
            "turbulence formulation {other:?}: Mode 2 has the conservative one"
        ))),
    }
}

/// Seconds of `01Apr2019 2400` or `02Apr2019 00:00:00` from a fixed day.
fn clock(date: &str) -> Option<f64> {
    let (day, time) = date.trim().split_once(' ')?;
    if !day.is_ascii() || day.len() != 9 {
        return None;
    }
    let d: i64 = day[..2].parse().ok()?;
    let month = [
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    ]
    .iter()
    .position(|m| day[2..5].eq_ignore_ascii_case(m))? as i64
        + 1;
    let year: i64 = day[5..].parse().ok()?;
    // Days of the civil calendar, the year beginning in March.
    let y = if month <= 2 { year - 1 } else { year };
    let from_march = (month + 9) % 12;
    let days = 365 * y + y / 4 - y / 100 + y / 400 + (153 * from_march + 2) / 5 + d;
    let digits: Vec<u8> = time.bytes().filter(u8::is_ascii_digit).collect();
    let two = |k: usize| -> Option<f64> {
        let pair = digits.get(k..k + 2)?;
        Some(f64::from(pair[0] - b'0') * 10.0 + f64::from(pair[1] - b'0'))
    };
    let seconds = two(0)? * 3600.0 + two(2)? * 60.0 + two(4).unwrap_or(0.0);
    Some(days as f64 * 86_400.0 + seconds)
}

/// Seconds of an interval such as `5SEC` or `1MIN`.
fn interval(s: &str) -> Option<f64> {
    let at = s.find(|c: char| c.is_ascii_alphabetic())?;
    let n: f64 = s[..at].trim().parse().ok()?;
    let unit = match s[at..].to_ascii_uppercase().as_str() {
        "SEC" => 1.0,
        "MIN" => 60.0,
        "HOUR" => 3600.0,
        _ => return None,
    };
    (n > 0.0).then_some(n * unit)
}

/// The parts of the `.b##` file read here.
struct Sidecar<'a> {
    lines: Vec<&'a str>,
}

impl Sidecar<'_> {
    /// `count` pairs of hours and values in fields of 8 characters from line `at` on.
    fn pairs(&self, at: usize, count: usize) -> Result<Series, Mode2Error> {
        let mut v = Vec::new();
        let mut at = at;
        while v.len() < 2 * count {
            let line = self
                .lines
                .get(at)
                .filter(|l| l.is_ascii() && !l.trim().is_empty())
                .ok_or_else(|| refuse("the .b## file ends inside a table"))?;
            for k in 0..line.trim_end().len().div_ceil(8) {
                let field = &line[8 * k..line.len().min(8 * k + 8)];
                let x: f64 = field
                    .trim()
                    .parse()
                    .map_err(|_| refuse(format!(".b## line {}: {field:?}", at + 1)))?;
                v.push(x);
            }
            at += 1;
        }
        if v.len() != 2 * count {
            return Err(refuse(format!(".b## line {at}: more values than asked")));
        }
        let (t, y) = v
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| (p[0] * 3600.0, p[1]))
            .unzip();
        Series::new(t, y)
    }

    fn count(&self, at: usize) -> Result<usize, Mode2Error> {
        self.lines
            .get(at)
            .and_then(|l| l.trim().parse().ok())
            .ok_or_else(|| refuse(format!(".b## line {}: no count", at + 1)))
    }

    /// The opening of one gate group of a connection.
    fn gate(&self, connection: &str, group: &str) -> Result<Series, Mode2Error> {
        let head = format!("Time Series of Gate Opening Data for:{connection}");
        let none = || refuse(format!("no openings of gate {group} of {connection}"));
        let start = self
            .lines
            .iter()
            .position(|l| l.trim_end() == head)
            .ok_or_else(none)?;
        let control: Vec<&str> = self
            .lines
            .get(start + 1)
            .ok_or_else(none)?
            .split_whitespace()
            .collect();
        if control.len() != 5 || control[2..] != ["T", "F", "F"] {
            return Err(refuse(format!(
                "gates of {connection}: {control:?}, only a time series of openings is run"
            )));
        }
        let name = format!("Gate:{group}");
        let at = (start + 2..self.lines.len())
            .take_while(|&k| !self.lines[k].starts_with("Time Series of Gate"))
            .find(|&k| self.lines[k].trim_end() == name)
            .ok_or_else(none)?;
        self.pairs(at + 2, self.count(at + 1)?)
    }

    /// The lateral inflows of a storage area.
    fn inflows(&self, area: &str) -> Result<Vec<Series>, Mode2Error> {
        let head = format!("Lateral Inflow Time Series - SA: {area} BCLine:");
        let mut all = Vec::new();
        for (k, l) in self.lines.iter().enumerate() {
            if l.starts_with(&head) {
                all.push(self.pairs(k + 2, self.count(k + 1)?)?);
            }
        }
        Ok(all)
    }
}

/// The interior face of the mesh and the native cells on either side, by native face points.
struct Topology {
    points: Vec<i32>,
    cells: Vec<i32>,
    /// Mesh face of each native face, or [`NO_FACE`].
    mesh_face: Vec<u32>,
    /// Faces at each face point.
    at_point: BTreeMap<i32, Vec<u32>>,
}

impl Topology {
    /// Looks at the faces that end at one of the `wanted` face points.
    fn new(points: Vec<i32>, cells: Vec<i32>, loaded: &Loaded, wanted: &[i32]) -> Self {
        let mut mesh_face = vec![NO_FACE; cells.len() / 2];
        for (k, &f) in loaded.mesh.face_of_input.iter().enumerate() {
            mesh_face[f as usize] = k as u32;
        }
        let mut at_point: BTreeMap<i32, Vec<u32>> =
            wanted.iter().map(|p| (*p, Vec::new())).collect();
        for (f, p) in points.as_chunks::<2>().0.iter().enumerate() {
            for q in p {
                if let Some(list) = at_point.get_mut(q) {
                    list.push(f as u32);
                }
            }
        }
        Self {
            points,
            cells,
            mesh_face,
            at_point,
        }
    }

    fn between(&self, a: i32, b: i32) -> Option<usize> {
        let ends = |f: &&u32| {
            let f = **f as usize;
            let p = [self.points[2 * f], self.points[2 * f + 1]];
            p == [a, b] || p == [b, a]
        };
        self.at_point
            .get(&a)?
            .iter()
            .find(ends)
            .map(|f| *f as usize)
    }

    /// The interior face at face point `p` between two cells.
    fn spoke(&self, p: i32, x: u32, y: u32) -> u32 {
        let pair = [x as i32, y as i32];
        let list = self.at_point.get(&p).map_or(&[][..], |v| &v[..]);
        list.iter()
            .map(|f| *f as usize)
            .find(|&f| {
                let c = [self.cells[2 * f], self.cells[2 * f + 1]];
                self.mesh_face[f] != NO_FACE && (c == pair || c == [pair[1], pair[0]])
            })
            .map_or(NO_FACE, |f| self.mesh_face[f])
    }
}

fn edge(loaded: &Loaded, face: usize, what: &str) -> Result<EdgeFace, Mode2Error> {
    loaded.edge(face as u32).cloned().ok_or_else(|| {
        refuse(format!(
            "{what}: face {face} is not on the edge of the area"
        ))
    })
}

/// The boundary lines of the 2D area.
fn lines(h: &H5, loaded: &Loaded, begin: f64) -> Result<Vec<Line>, Mode2Error> {
    let base = format!("{UNSTEADY}/Boundary Conditions");
    let mut out = Vec::new();
    if !h.exists(&base).map_err(refuse)? {
        return Ok(out);
    }
    for kind in h.members(&base).map_err(refuse)?.0 {
        let group = format!("{base}/{kind}");
        for name in h.members(&group).map_err(refuse)?.1 {
            let at = format!("{group}/{name}");
            let a = h.attrs(&at).map_err(refuse)?;
            let (shape, v) = h.f32_array(&at).map_err(refuse)?;
            let wide: Vec<f64> = v.iter().map(|x| f64::from(*x)).collect();
            if text(&a, "Check TW Stage") == "True" {
                return Err(refuse(format!("{name}: a line that checks its tail water")));
            }
            let series = || -> Result<Series, Mode2Error> {
                let starts = clock(text(&a, "Start Date"));
                if shape.len() != 2
                    || shape[1] != 2
                    || text(&a, "Interval") != "Days"
                    || text(&a, "Data Type") != "INST-VAL"
                {
                    return Err(refuse(format!(
                        "{name}: its hydrograph is stored another way"
                    )));
                }
                let from = starts.ok_or_else(|| refuse(format!("{name}: no start date")))? - begin;
                // Days in single precision: whole tenths of a second again.
                let at = |days: f64| from + (days * 864_000.0).round() / 10.0;
                let (t, y) = wide
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| (at(p[0]), p[1]))
                    .unzip();
                Series::new(t, y)
            };
            let law = match kind.as_str() {
                "Flow Hydrographs" => LineLaw::Flow {
                    flow: series()?,
                    slope: number(&a, "EG Slope For Distributing Flow").unwrap_or(0.0),
                },
                "Stage Hydrographs" => LineLaw::Stage(series()?),
                "Normal Depths" if wide.len() == 1 => LineLaw::Slope(wide[0]),
                other => return Err(refuse(format!("{name}: boundary condition {other:?}"))),
            };
            let faces: Vec<EdgeFace> = numbers(&a, "Face Indexes")
                .iter()
                .map(|f| edge(loaded, *f as usize, &name))
                .collect::<Result<_, _>>()?;
            let mut share = numbers(&a, "Face Fraction");
            if share.is_empty() {
                share = vec![1.0; faces.len()];
            }
            out.push(Line {
                name: text(&a, "BC Line").to_string(),
                law,
                faces,
                share,
            });
        }
    }
    Ok(out)
}

/// The storage areas, their stages at saved row `row`.
fn pools(
    h: &H5,
    loaded: &Loaded,
    side: Option<&Sidecar>,
    row: usize,
) -> Result<Vec<Pool>, Mode2Error> {
    let g = "Geometry/Storage Areas";
    let mut out = Vec::new();
    if !h.exists(&format!("{g}/Attributes")).map_err(refuse)? {
        return Ok(out);
    }
    let names = h
        .compound_strings(&format!("{g}/Attributes"), &["Name", "Mode"])
        .map_err(refuse)?;
    if names.is_empty() {
        return Ok(out);
    }
    if loaded.report.units != "US Customary" {
        return Err(refuse("storage areas are read in US Customary units only"));
    }
    let (_, info) = h
        .i32_array(&format!("{g}/Volume Elevation Info"))
        .map_err(refuse)?;
    let (_, values) = h
        .f32_array(&format!("{g}/Volume Elevation Values"))
        .map_err(refuse)?;
    let (shape, stage) = h
        .f32_array(&format!("{SERIES}/Storage Areas/Water Surface"))
        .map_err(refuse)?;
    let side = side.ok_or_else(|| {
        refuse("the plan has a storage area: its inflow is in the .b## file, which is needed")
    })?;
    for (k, name) in names.iter().enumerate() {
        let part = info
            .get(2 * k..2 * k + 2)
            .map(|p| [p[0] as usize, p[1] as usize]);
        let rows = part.and_then(|[from, n]| values.get(2 * from..2 * (from + n)));
        let held = stage.get(row * names.len() + k);
        let (Some(rows), Some(held), "Elev Vol RC") = (rows, held, name[1].as_str()) else {
            return Err(refuse(format!(
                "storage area {}: {:?}, stages {shape:?}",
                name[0], name[1]
            )));
        };
        let (v, z) = rows
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| ((f64::from(p[0]) * ACRE_FOOT) as f32, p[1]))
            .unzip();
        out.push(Pool {
            name: name[0].clone(),
            z,
            v,
            stage: f64::from(*held),
            inflow: side.inflows(&name[0])?,
        });
    }
    Ok(out)
}

/// The connections: those from a storage area, and those inside the 2D area.
fn connections(
    h: &H5,
    loaded: &Loaded,
    side: Option<(&Sidecar, &str)>,
    pools: &[Pool],
    row: usize,
) -> Result<(Vec<PoolLink>, Vec<MeshLink>), Mode2Error> {
    let g = "Geometry/Structures";
    let mut out = (Vec::new(), Vec::new());
    if !h.exists(&format!("{g}/Attributes")).map_err(refuse)? {
        return Ok(out);
    }
    let base = format!("{g}/Attributes");
    let names = h
        .compound_strings(
            &base,
            &[
                "Type",
                "Mode",
                "Connection",
                "US Type",
                "US SA/2D",
                "DS Type",
                "DS SA/2D",
                "Weir Shape",
            ],
        )
        .map_err(refuse)?;
    if names.is_empty() {
        return Ok(out);
    }
    let column = |f: &str| h.compound_number(&base, f).map_err(refuse);
    let [coefficient, head, height, by_mesh] = [
        "Weir Coef",
        "Weir Design EG Head",
        "Weir Design Spillway HT",
        "Use 2D for Overflow",
    ]
    .map(column);
    let (coefficient, head, height, by_mesh) = (coefficient?, head?, height?, by_mesh?);
    let [culverts, groups, momentum, surface, node] = [
        "Culvert Groups",
        "Gate Groups",
        "Use Velocity into 2D",
        "Use WS for Weir Reference",
        "SNN ID",
    ]
    .map(column);
    let (culverts, groups, momentum, surface, node) =
        (culverts?, groups?, momentum?, surface?, node?);
    let table = format!("{g}/Table Info");
    let first = h
        .compound_number(&table, "Centerline Profile (Index)")
        .map_err(refuse)?;
    let count = h
        .compound_number(&table, "Centerline Profile (Count)")
        .map_err(refuse)?;
    let (_, profile) = h.f32_array(&format!("{g}/Profile Data")).map_err(refuse)?;
    let links = format!("{g}/Default Weir Connectivity");
    let owner = h.compound_number(&links, "SID").map_err(refuse)?;
    let ends = h
        .compound_strings(&links, &["HW/TW", "RS/FP"])
        .map_err(refuse)?;
    let station = h.compound_f32(&links, "Station").map_err(refuse)?;
    let side_of = |s: usize, which: &str| -> Result<(Vec<i32>, Vec<f32>), Mode2Error> {
        let mut out = (Vec::new(), Vec::new());
        for (k, e) in ends.iter().enumerate() {
            if owner[k] as usize == s && e[0] == which {
                let p = e[1].trim().parse();
                out.0
                    .push(p.map_err(|_| refuse(format!("face point {:?}", e[1])))?);
                out.1.push(station[k]);
            }
        }
        Ok(out)
    };
    let area = format!("Geometry/2D Flow Areas/{}", loaded.report.area);
    let (_, face_points) = h
        .i32_array(&format!("{area}/Faces FacePoint Indexes"))
        .map_err(refuse)?;
    let (_, face_cells) = h
        .i32_array(&format!("{area}/Faces Cell Indexes"))
        .map_err(refuse)?;
    let wanted: Vec<i32> = ends
        .iter()
        .filter_map(|e| e[1].trim().parse().ok())
        .collect();
    let topology = Topology::new(face_points, face_cells, loaded, &wanted);
    let plan = h.attrs("Plan Data/Plan Parameters").map_err(refuse)?;
    let decay = number(&plan, "1D-2D Weir Flow Submergence Decay Exponent").unwrap_or(1.0);
    let breaches = read_records(side.map_or("", |s| s.1)).map_err(refuse)?;
    let now = {
        let (_, days) = h.f64_array(&format!("{SERIES}/Time")).map_err(refuse)?;
        *days
            .get(row)
            .ok_or_else(|| refuse(format!("no saved row {row}")))?
    };
    for (s, name) in names.iter().enumerate() {
        let title = name[2].clone();
        let no = |why: &str| refuse(format!("connection {title}: {why}"));
        if name[0] != "Connection" || name[1] != "Weir/Gate/Culverts" {
            return Err(no(&format!("{:?}, {:?}", name[0], name[1])));
        }
        if culverts[s] != 0.0 {
            return Err(no("culverts are not run"));
        }
        let inside = name[3] == "2D" && name[5] == "2D" && name[4] == name[6];
        let breach = breaches
            .iter()
            .find(|b| b.node == node[s] as usize)
            .cloned();
        let result = if inside {
            format!("{SERIES}/SA 2D Area Conn/{} {title}", loaded.report.area)
        } else {
            format!("{SERIES}/SA 2D Area Conn/{title}")
        };
        let growing = format!("{result}/Breaching Variables");
        if h.exists(&growing).map_err(refuse)? {
            if breach.is_none() {
                return Err(no("it breaches: the .b## file with its record is needed"));
            }
            let a = h.attrs(&growing).map_err(refuse)?;
            // Not a number when it never breached.
            if number(&a, "Breach at Time (Days)").is_some_and(|t| t <= now) {
                return Err(no("its breach has begun before the first row"));
            }
        }
        let range = first[s] as usize..(first[s] + count[s]) as usize;
        let crest: Vec<[f32; 2]> = profile
            .as_chunks::<2>()
            .0
            .get(range)
            .ok_or_else(|| no("its crest line"))?
            .to_vec();
        if inside {
            let (points, stations) = side_of(s, "HW")?;
            if by_mesh[s] != 1.0 || groups[s] != 0.0 || points.len() < 2 {
                return Err(no(
                    "inside the area only overflow by the 2D equations is run",
                ));
            }
            let (mut faces, mut head_cells) = (Vec::new(), Vec::new());
            for p in points.windows(2) {
                let f = topology
                    .between(p[0], p[1])
                    .filter(|f| topology.mesh_face[*f] != NO_FACE)
                    .ok_or_else(|| no("no face between two of its face points"))?;
                faces.push(topology.mesh_face[f]);
                // The first cell of a face lies left of it; the head water right of the crest.
                let along = topology.points[2 * f] == p[0];
                head_cells.push(topology.cells[2 * f + usize::from(along)] as u32);
            }
            out.1.push(MeshLink {
                name: title,
                crest,
                stations,
                faces,
                head_cells,
                breach,
            });
            continue;
        }
        let pool = pools.iter().position(|p| p.name == name[4]);
        let (Some(pool), "SA", "2D") = (pool, name[3].as_str(), name[5].as_str()) else {
            return Err(no("only a storage area above the 2D area is run"));
        };
        let design_head = match name[7].as_str() {
            "Ogee" if (height[s] / head[s] - 0.6).abs() < 1.0e-6 => head[s],
            "Broad Crested" => 0.0,
            other => return Err(no(&format!("crest {other:?} with its approach height"))),
        };
        if momentum[s] != 0.0 || surface[s] != 1.0 {
            return Err(no("velocity into the 2D area, or energy as its reference"));
        }
        let (points, stations) = side_of(s, "TW")?;
        let faces: Vec<EdgeFace> = points
            .windows(2)
            .map(|p| {
                let f = topology
                    .between(p[0], p[1])
                    .ok_or_else(|| no("no face between two of its face points"))?;
                edge(loaded, f, &title)
            })
            .collect::<Result<_, _>>()?;
        let mut spokes = vec![NO_FACE; points.len()];
        for k in 1..faces.len() {
            spokes[k] = topology.spoke(points[k], faces[k - 1].inner, faces[k].inner);
        }
        let gates = if groups[s] > 0.0 {
            let (side, _) = side.ok_or_else(|| no("its gate openings are in the .b## file"))?;
            gates(h, side, s, &title)?
        } else {
            Vec::new()
        };
        out.0.push(PoolLink {
            name: title,
            pool,
            coefficient: coefficient[s],
            design_head,
            decay,
            crest: crest.iter().map(|p| p.map(f64::from)).collect(),
            stations: stations.iter().map(|x| f64::from(*x)).collect(),
            faces,
            points: spokes,
            gates,
            breach,
        });
    }
    if let Some(b) = breaches
        .iter()
        .find(|b| !node.iter().any(|n| *n as usize == b.node))
    {
        return Err(refuse(format!(
            "the breach of node {} has no connection",
            b.node
        )));
    }
    Ok(out)
}

/// The gate groups of structure `s`.
fn gates(h: &H5, side: &Sidecar, s: usize, title: &str) -> Result<Vec<GateGroup>, Mode2Error> {
    let g = "Geometry/Structures/Gate Groups";
    let base = format!("{g}/Attributes");
    let names = h
        .compound_strings(&base, &["Name", "Spillway Shape"])
        .map_err(refuse)?;
    let column = |f: &str| h.compound_number(&base, f).map_err(refuse);
    let owner = column("Structure ID")?;
    let (method, reference) = (column("Method")?, column("Head Reference")?);
    let mut values = Vec::new();
    for f in [
        "Invert",
        "Width",
        "Height",
        "Sluice Coef",
        "Orifice Coef",
        "Weir Coef",
    ] {
        values.push(column(f)?);
    }
    let openings = format!("{g}/Openings/Attributes");
    let of = h
        .compound_number(&openings, "Structure ID")
        .map_err(refuse)?;
    let group = h
        .compound_number(&openings, "Gate Group ID")
        .map_err(refuse)?;
    let station = h.compound_number(&openings, "Station").map_err(refuse)?;
    let mut out = Vec::new();
    for k in (0..names.len()).filter(|k| owner[*k] as usize == s) {
        if method[k] != 0.0 || reference[k] != 0.0 || names[k][1] != "Broad Crested" {
            return Err(refuse(format!(
                "gate {} of {title}: only sluice gates on a broad crest are run",
                names[k][0]
            )));
        }
        // Groups are numbered inside their structure.
        let id = out.len();
        out.push(GateGroup {
            name: names[k][0].clone(),
            values: std::array::from_fn(|i| values[i][k]),
            stations: (0..of.len())
                .filter(|i| of[*i] as usize == s && group[*i] as usize == id)
                .map(|i| station[i])
                .collect(),
            opening: side.gate(title, &names[k][0])?,
        });
    }
    Ok(out)
}

/// Builds the drive of the plan in `path` into the mesh of `loaded`, the storage areas at their stages
/// of saved row `row`. `sidecar` is the plan's `.b##` file.
pub fn read(
    path: &Path,
    sidecar: Option<&Path>,
    loaded: &Loaded,
    row: usize,
) -> Result<NativeDrive, Mode2Error> {
    let h = H5::open(path).map_err(refuse)?;
    let written = match sidecar {
        Some(p) => std::fs::read(p)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .map_err(|e| refuse(format!("{}: {e}", p.display())))?,
        None => String::new(),
    };
    let side = Sidecar {
        lines: written.lines().collect(),
    };
    let side = sidecar.map(|_| &side);
    let a = h.attrs("Plan Data/Plan Information").map_err(refuse)?;
    let begin = clock(text(&a, "Simulation Start Time"))
        .ok_or_else(|| refuse("the plan has no start time"))?;
    let step = text(&a, "Computation Time Step Base");
    let step_s = interval(step).ok_or_else(|| refuse(format!("computation step {step:?}")))?;
    let pools = pools(&h, loaded, side, row)?;
    let (links, mesh_links) =
        connections(&h, loaded, side.map(|s| (s, written.as_str())), &pools, row)?;
    let drive = Drive {
        lines: lines(&h, loaded, begin)?,
        pools,
        links,
        mesh_links,
    };
    let saved = |names: Vec<String>, k: usize| -> Result<Vec<Vec<f64>>, Mode2Error> {
        names.iter().map(|n| column(&h, n, k)).collect()
    };
    let flows = |prefix: &str, names: Vec<&String>| {
        let at = |n: &&String| format!("SA 2D Area Conn/{prefix}{n}/Structure Variables");
        saved(names.iter().map(at).collect(), 0)
    };
    let mut line_flow = saved(
        drive
            .lines
            .iter()
            .map(|l| format!("Boundary Conditions/{}", l.name))
            .collect(),
        1,
    )?;
    for (l, q) in drive.lines.iter().zip(&mut line_flow) {
        // Native counts the flow the way the line is meant to go: out, but for a hydrograph.
        if !matches!(l.law, LineLaw::Flow { .. }) {
            q.iter_mut().for_each(|q| *q = -*q);
        }
    }
    let pool_stage = (0..drive.pools.len())
        .map(|k| column(&h, "Storage Areas/Water Surface", k))
        .collect::<Result<_, _>>()?;
    let link_flow = flows("", drive.links.iter().map(|l| &l.name).collect())?;
    let area = format!("{} ", loaded.report.area);
    let mesh_link_flow = flows(&area, drive.mesh_links.iter().map(|l| &l.name).collect())?;
    h.verify_source().map_err(refuse)?;
    Ok(NativeDrive {
        driven: drive.install(loaded.mesh.clone())?,
        step_s,
        line_flow,
        link_flow,
        mesh_link_flow,
        pool_stage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_and_intervals_are_seconds() {
        let at = |s: &str| clock(s).unwrap();
        assert_eq!(at("01Apr2019 2400"), at("02Apr2019 00:00:00"));
        assert_eq!(at("01Mar2020 0000") - at("28Feb2020 0000"), 2.0 * 86_400.0);
        assert_eq!(at("01Jan2000 00:00:05") - at("31Dec1999 2400"), 5.0);
        assert_eq!(clock("yesterday"), None);
        assert_eq!(interval("5SEC"), Some(5.0));
        assert_eq!(interval("0.1MIN"), Some(6.0));
        assert_eq!(interval("SEC"), None);
    }

    #[test]
    fn the_sidecar_gives_openings_and_inflows() {
        let text = "Time Series of Gate Opening Data for:Dam             \n       3       1       T       F       F\n\
                    Gate:Gate #1     \n       3\n       0       2       1       3       2       4\n\
                    Lateral Inflow Time Series - SA: Pool BCLine: Upstream\n       2\n       0 1000.25     1.5 3000.50\n";
        let s = Sidecar {
            lines: text.lines().collect(),
        };
        let gate = s.gate("Dam", "Gate #1").unwrap();
        assert_eq!(
            [gate.at(0.0), gate.at(1800.0), gate.at(9000.0)],
            [2.0, 2.5, 4.0]
        );
        let flow = &s.inflows("Pool").unwrap()[0];
        assert_eq!([flow.at(0.0), flow.at(5400.0)], [1000.25, 3000.5]);
        assert!(s.gate("Dam", "Gate #2").is_err());
        assert!(s.inflows("Other").unwrap().is_empty());
    }
}
