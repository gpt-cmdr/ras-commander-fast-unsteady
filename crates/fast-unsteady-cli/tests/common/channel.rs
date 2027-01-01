//! A small sloping channel, built from numbers alone: an inflow line `In`, a normal-depth outlet
//! `Out` and a reference line `Mid`. It is a plan the whole solver runs, in a few milliseconds.
//!
//! A test file that needs it declares `#[path = "common/channel.rs"] mod channel;`, also from the
//! tests of another crate.

#![allow(dead_code)]

use fast_unsteady_h5::build::{
    F32, I32, attr_f32, attr_i32, attr_str, attr_str_array, compound_strings_dataset,
    compound_type, contiguous, f32_dataset, f64_dataset, i32_dataset,
};
use fast_unsteady_h5::{Attr, Dataset, File, H5Type, write_new};
use std::path::{Path, PathBuf};

const RELEASE: &str = "HEC-RAS 7.0.2 October 2026";
const AREA: &str = "Mesh";
const FLOWS: &str = "Event Conditions/Unsteady/Boundary Conditions/Flow Hydrographs";
/// The groups of the plan's settings.
pub const INFORMATION: &str = "Plan Data/Plan Information";
pub const PARAMETERS: &str = "Plan Data/Plan Parameters";
pub const STARTUP: &str = "Event Conditions/Unsteady/Initial Conditions";
/// The opt-in of the normal-depth outlet of a [`swe`] plan.
pub const SWE_KEY: &str = "bc.2d_normal_depth.swe_elm";
/// Hydrograph rows of the two-hour window, and the seconds between them.
pub const ROWS: usize = 25;
pub const INTERVAL: f64 = 300.0;

/// Cells along and across the channel, and their size in feet.
pub const LONG: usize = 10;
pub const WIDE: usize = 2;
const SIZE: f64 = 100.0;

/// Cells along and across a channel of another size.
#[derive(Clone, Copy)]
struct Grid {
    long: usize,
    wide: usize,
}

/// A folder of its own for the files of a test, removed with its contents.
pub struct Scratch(PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("fu-channel-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn numbers(name: &str, dtype: H5Type, values: usize, bytes: Vec<u8>) -> Attr {
    Attr::numbers(name, dtype, values, bytes)
}

pub fn f32_attr(name: &str, values: &[f32]) -> Attr {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    numbers(name, F32, values.len(), bytes)
}

pub fn i32_attr(name: &str, values: &[i32]) -> Attr {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    numbers(name, I32, values.len(), bytes)
}

pub fn text_attr(name: &str, value: &str) -> Attr {
    attr_str_array(name, value.len() as u32, &[1], &[value])
}

/// A dataset of records with one text column of 16 characters and further numeric columns.
fn records(
    path: &str,
    texts: &[&str],
    columns: &[(&str, H5Type)],
    rows: &[Vec<Vec<u8>>],
) -> Dataset {
    let mut fields: Vec<(&str, H5Type)> = texts
        .iter()
        .map(|name| (*name, H5Type::Str { len: 16 }))
        .collect();
    fields.extend(columns.iter().cloned());
    let data = rows.iter().flatten().flatten().copied().collect();
    contiguous(path, compound_type(&fields), &[rows.len() as u64], data)
}

fn padded(text: &str) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.resize(16, 0);
    bytes
}

/// The faces of the channel mesh: cells, face points and normal of each.
struct Faces {
    cells: Vec<[i32; 2]>,
    points: Vec<[i32; 2]>,
    normals: Vec<[f32; 3]>,
    /// The faces across the channel at each cell boundary along it, left to right.
    across: Vec<Vec<i32>>,
    ghosts: usize,
}

#[allow(clippy::needless_range_loop)]
fn faces(grid: Grid) -> Faces {
    let Grid { long, wide } = grid;
    let cell = |i: usize, j: usize| (i + long * j) as i32;
    let point = |i: usize, j: usize| (i + (long + 1) * j) as i32;
    let mut out = Faces {
        cells: Vec::new(),
        points: Vec::new(),
        normals: Vec::new(),
        across: vec![Vec::new(); long + 1],
        ghosts: 0,
    };
    let mut add = |a: Option<i32>, b: Option<i32>, points, normal: [f32; 2]| {
        let mut side = |cell: Option<i32>| {
            cell.unwrap_or_else(|| {
                out.ghosts += 1;
                (long * wide + out.ghosts - 1) as i32
            })
        };
        out.cells.push([side(a), side(b)]);
        out.points.push(points);
        out.normals.push([normal[0], normal[1], SIZE as f32]);
        out.cells.len() as i32 - 1
    };
    for i in 0..=long {
        for j in 0..wide {
            let left = (i > 0).then(|| cell(i - 1, j));
            let right = (i < long).then(|| cell(i, j));
            let id = add(left, right, [point(i, j), point(i, j + 1)], [1.0, 0.0]);
            out.across[i].push(id);
        }
    }
    let mut add = |a: Option<i32>, b: Option<i32>, points| {
        let mut side = |cell: Option<i32>| {
            cell.unwrap_or_else(|| {
                out.ghosts += 1;
                (long * wide + out.ghosts - 1) as i32
            })
        };
        out.cells.push([side(a), side(b)]);
        out.points.push(points);
        out.normals.push([0.0, 1.0, SIZE as f32]);
    };
    for j in 0..=wide {
        for i in 0..long {
            let below = (j > 0).then(|| cell(i, j - 1));
            let above = (j < wide).then(|| cell(i, j));
            add(below, above, [point(i + 1, j), point(i, j)]);
        }
    }
    out
}

/// The bed of a cell column.
fn bed(i: usize) -> f32 {
    100.0 - 0.3 * i as f32
}

fn mesh(file: &mut File, grid: Grid) -> Faces {
    let Grid { long, wide } = grid;
    let faces = faces(grid);
    let physical = long * wide;
    let cells = physical + faces.ghosts;
    let root = format!("Geometry/2D Flow Areas/{AREA}");
    let path = |name: &str| format!("{root}/{name}");
    let bed_of = |cell: i32| (cell < physical as i32).then(|| bed(cell as usize % long));

    let mut centers = Vec::new();
    for j in 0..wide {
        for i in 0..long {
            centers.extend([(i as f64 + 0.5) * SIZE, (j as f64 + 0.5) * SIZE]);
        }
    }
    let points: Vec<f64> = (0..=wide)
        .flat_map(|j| (0..=long).flat_map(move |i| [i as f64 * SIZE, j as f64 * SIZE]))
        .collect();
    // A ghost sits on its face.
    for ghost in physical..cells {
        let face = faces.cells.iter().position(|c| c.contains(&(ghost as i32)));
        let [a, b] = faces.points[face.unwrap()].map(|p| p as usize);
        centers.extend([0, 1].map(|d| (points[2 * a + d] + points[2 * b + d]) / 2.0));
    }
    let count = |n: usize| n as u64;
    file.datasets.extend([
        records(
            "Geometry/2D Flow Areas/Attributes",
            &["Name"],
            &[("Cell Count", I32)],
            &[vec![padded(AREA), (physical as i32).to_le_bytes().to_vec()]],
        ),
        f64_dataset(
            &path("Cells Center Coordinate"),
            &[count(cells), 2],
            &centers,
            Vec::new(),
        ),
        f64_dataset(
            &path("FacePoints Coordinate"),
            &[count(points.len() / 2), 2],
            &points,
            Vec::new(),
        ),
        i32_dataset(
            &path("Faces Cell Indexes"),
            &[count(faces.cells.len()), 2],
            faces.cells.as_flattened(),
            Vec::new(),
        ),
        i32_dataset(
            &path("Faces FacePoint Indexes"),
            &[count(faces.cells.len()), 2],
            faces.points.as_flattened(),
            Vec::new(),
        ),
        f32_dataset(
            &path("Faces NormalUnitVector and Length"),
            &[count(faces.cells.len()), 3],
            faces.normals.as_flattened(),
            Vec::new(),
        ),
    ]);

    let (mut low, mut size) = (Vec::new(), Vec::new());
    let (mut face_info, mut face_rows) = (Vec::new(), Vec::new());
    let (mut volume_info, mut volumes) = (Vec::new(), Vec::new());
    for cell in 0..cells as i32 {
        let bottom = bed_of(cell);
        low.push(bottom.unwrap_or(f32::NAN));
        size.push(bottom.map_or(0.0, |_| (SIZE * SIZE) as f32));
        let start = face_rows.len() as i32 / 2;
        for (id, sides) in faces.cells.iter().enumerate() {
            for (side, orientation) in [(0, 1), (1, -1)] {
                if sides[side] == cell {
                    face_rows.extend([id as i32, orientation]);
                }
            }
        }
        face_info.extend([start, face_rows.len() as i32 / 2 - start]);
        let start = volumes.len() as i32 / 2;
        if let Some(z) = bottom {
            volumes.extend([z, 0.0, z + 40.0, 40.0 * (SIZE * SIZE) as f32]);
        }
        volume_info.extend([start, volumes.len() as i32 / 2 - start]);
    }
    let (mut crest, mut area_info, mut areas) = (Vec::new(), Vec::new(), Vec::new());
    let width = SIZE as f32;
    for sides in &faces.cells {
        let z = sides
            .iter()
            .filter_map(|&c| bed_of(c))
            .fold(f32::MIN, f32::max);
        crest.push(z);
        area_info.extend([areas.len() as i32 / 4, 3]);
        for (depth, perimeter) in [(0.0, 0.0), (0.01, width), (40.0, width + 0.1)] {
            areas.extend([z + depth, depth * width, perimeter, 0.05]);
        }
    }
    let ints = |name: &str, values: &[i32]| {
        i32_dataset(
            &path(name),
            &[count(values.len() / 2), 2],
            values,
            Vec::new(),
        )
    };
    let column = |name: &str, values: &[f32]| {
        f32_dataset(&path(name), &[count(values.len())], values, vec![])
    };
    file.datasets.extend([
        column("Cells Minimum Elevation", &low),
        column("Cells Surface Area", &size),
        column("Faces Minimum Elevation", &crest),
        ints("Cells Face and Orientation Info", &face_info),
        ints("Cells Face and Orientation Values", &face_rows),
        ints("Cells Volume Elevation Info", &volume_info),
        ints("Faces Area Elevation Info", &area_info),
        f32_dataset(
            &path("Cells Volume Elevation Values"),
            &[count(volumes.len() / 2), 2],
            &volumes,
            Vec::new(),
        ),
        f32_dataset(
            &path("Faces Area Elevation Values"),
            &[count(areas.len() / 4), 4],
            &areas,
            Vec::new(),
        ),
    ]);
    // The faces and cells around each face point, in turn; SWE-ELM reads them. A point on the
    // edge of the mesh has a ghost cell at either end of its row.
    let (mut face_ring_info, mut face_ring) = (Vec::new(), Vec::new());
    let (mut cell_ring_info, mut cell_ring) = (Vec::new(), Vec::new());
    let mut perimeter = Vec::new();
    for point in 0..points.len() as i32 / 2 {
        let mut around: Vec<usize> = (0..faces.points.len())
            .filter(|&id| faces.points[id].contains(&point))
            .collect();
        let count = around.len() as i32;
        let ghost = |cell: i32| cell >= physical as i32;
        let edge = around
            .iter()
            .flat_map(|&id| faces.cells[id])
            .find(|&cell| ghost(cell));
        let mut cell = edge.unwrap_or(faces.cells[around[0]][0]);
        face_ring_info.extend([face_ring.len() as i32 / 2, count]);
        cell_ring_info.extend([cell_ring.len() as i32, count + i32::from(edge.is_some())]);
        perimeter.push(if edge.is_some() { -1 } else { 0 });
        cell_ring.push(cell);
        while let Some(k) = around
            .iter()
            .position(|&id| faces.cells[id].contains(&cell))
        {
            let id = around.remove(k);
            let next = usize::from(faces.cells[id][0] == cell);
            cell = faces.cells[id][next];
            face_ring.extend([id as i32, if next == 1 { 1 } else { -1 }]);
            if edge.is_some() || !around.is_empty() {
                cell_ring.push(cell);
            }
        }
        assert!(around.is_empty());
    }
    file.datasets.extend([
        ints("FacePoints Face and Orientation Info", &face_ring_info),
        ints("FacePoints Face and Orientation Values", &face_ring),
        ints("FacePoints Cell Info", &cell_ring_info),
        i32_dataset(
            &path("FacePoints Cell Index Values"),
            &[count(cell_ring.len())],
            &cell_ring,
            Vec::new(),
        ),
        i32_dataset(
            &path("FacePoints Is Perimeter"),
            &[count(perimeter.len())],
            &perimeter,
            Vec::new(),
        ),
    ]);
    faces
}

/// The boundary lines and the reference line, as the geometry lists them.
fn lines(file: &mut File, faces: &Faces, grid: Grid) {
    let external = |name: &str| vec![name.into(), AREA.into(), "External".into()];
    file.datasets.push(compound_strings_dataset(
        "Geometry/Boundary Condition Lines/Attributes",
        &[("Name", 32), ("SA-2D", 16), ("Type", 8)],
        &[external("In"), external("Out")],
    ));
    file.datasets.push(records(
        "Geometry/Reference Lines/Attributes",
        &["Name", "SA-2D"],
        &[],
        &[vec![padded("Mid"), padded(AREA)]],
    ));
    let rows: Vec<Vec<Vec<u8>>> = faces.across[grid.long / 2]
        .iter()
        .enumerate()
        .map(|(k, &face)| {
            let [a, b] = faces.points[face as usize];
            let stations = [k as f32 * SIZE as f32, (k + 1) as f32 * SIZE as f32];
            // The end point first gives the line the direction of the channel.
            let mut row: Vec<_> = [0, face, b, a]
                .map(|v: i32| v.to_le_bytes().to_vec())
                .into();
            row.extend(stations.map(|v| v.to_le_bytes().to_vec()));
            row
        })
        .collect();
    file.datasets.push(records(
        "Geometry/Reference Lines/Internal Faces",
        &[],
        &[
            ("Reference Line ID", I32),
            ("Face Index", I32),
            ("FP Start Index", I32),
            ("FP End Index", I32),
            ("Station Start", F32),
            ("Station End", F32),
        ],
        &rows,
    ));
}

fn days(row: usize) -> f32 {
    (row as f64 * INTERVAL / 86400.0) as f32
}

/// A plan whose inflow line carries `flow`, one value per hydrograph interval.
pub fn plan(flow: &[f32]) -> File {
    plan_on(LONG, WIDE, flow)
}

/// The same on a mesh of `long` by `wide` cells. The window ends with the last row of the inflow.
pub fn plan_on(long: usize, wide: usize, flow: &[f32]) -> File {
    let grid = Grid { long, wide };
    let minutes = (flow.len() - 1) * (INTERVAL / 60.0) as usize;
    let (day, hour, minute) = (1 + minutes / 1440, minutes / 60 % 24, minutes % 60);
    let mut file = File {
        attrs: vec![
            attr_str("File Type", "HEC-RAS Results"),
            attr_str("File Version", RELEASE),
            attr_str("Units System", "US Customary"),
        ],
        ..File::default()
    };
    let group = |file: &mut File, path: &str, attrs: Vec<Attr>| {
        file.group_attrs.push((path.into(), attrs));
    };
    group(
        &mut file,
        INFORMATION,
        vec![
            attr_str("Plan Name", "Channel"),
            attr_str("Plan ShortID", "CHANNEL"),
            attr_str("Geometry Filename", "Channel.g01"),
            attr_str("Simulation Start Time", "01Jan2020 00:00:00"),
            attr_str(
                "Simulation End Time",
                &format!("{day:02}Jan2020 {hour:02}:{minute:02}:00"),
            ),
            attr_str("Computation Time Step Base", "30SEC"),
            attr_str("Base Output Interval", "10MIN"),
        ],
    );
    group(
        &mut file,
        PARAMETERS,
        vec![
            attr_str("1D Methodology", "Finite Difference"),
            attr_f32("1D Theta", 1.0),
            attr_i32("1D Cores", 1),
            attr_i32("1D-2D Number of Warmup Steps", 0),
            attr_f32("1D-2D Warmup Time Step (hours)", 0.0),
            attr_f32("Gravity", 32.17405),
            attr_str("2D Only", "True"),
            attr_str("2D Coriolis", "False"),
            text_attr("2D Names", AREA),
            text_attr("2D Equation Set", "Diffusion Wave"),
            text_attr("2D Matrix Solver", "PARDISO"),
            text_attr("2D Turbulence Formulation", "None"),
            i32_attr("2D Number of Time Slices", &[1]),
            i32_attr("2D Maximum Iterations", &[20]),
            i32_attr("2D Cores (per mesh)", &[1]),
            f32_attr("2D Water Surface Tolerance", &[0.001]),
            f32_attr("2D Volume Tolerance", &[0.001]),
            f32_attr("2D Theta", &[1.0]),
            f32_attr("2D Theta Warmup", &[1.0]),
            f32_attr("2D Boundary Condition Ramp Up Fraction", &[0.1]),
            f32_attr("2D Initial Conditions Ramp Up Time (hrs)", &[0.0]),
        ],
    );
    group(
        &mut file,
        "Geometry",
        vec![attr_str("Complete Geometry", "True")],
    );
    group(&mut file, "Geometry/GeomPreprocess", Vec::new());
    group(
        &mut file,
        "Event Conditions",
        vec![attr_str("Completed Successfully", "True")],
    );
    group(
        &mut file,
        STARTUP,
        vec![attr_str("Startup Mode", "Computed")],
    );
    // No 1D reach stands beside the mesh.
    let reach = "Geometry/GeomPreprocess/Reach Connections/ICSU";
    file.datasets
        .push(i32_dataset(reach, &[1], &[0], Vec::new()));
    let faces = mesh(&mut file, grid);
    lines(&mut file, &faces, grid);
    let line = |name: &str, ids: &[i32]| {
        vec![
            attr_str("2D Flow Area", AREA),
            attr_str("BC Line", name),
            attr_str("Check TW Stage", "False"),
            i32_attr("Face Indexes", ids),
            f32_attr("Face Fraction", &vec![1.0; ids.len()]),
        ]
    };
    let mut inflow = line("In", &faces.across[0]);
    inflow.extend([
        attr_str("Data Type", "INST-VAL"),
        attr_str("Interval", "Days"),
        attr_f32("EG Slope For Distributing Flow", 0.003),
        attr_str("Start Date", "31Dec2019 2400"),
        attr_str("End Date", &format!("{day:02}Jan2020 {hour:02}{minute:02}")),
    ]);
    let table: Vec<f32> = flow
        .iter()
        .enumerate()
        .flat_map(|(row, &q)| [days(row), q])
        .collect();
    file.datasets.push(f32_dataset(
        &format!("{FLOWS}/2D: Mesh BCLine: In"),
        &[flow.len() as u64, 2],
        &table,
        inflow,
    ));
    file.datasets.push(f32_dataset(
        "Event Conditions/Unsteady/Boundary Conditions/Normal Depths/2D: Mesh BCLine: Out",
        &[1],
        &[0.003],
        line("Out", &faces.across[long]),
    ));
    file
}

/// A bridge with a rating table but no upstream or downstream cell samples.
pub fn bridge_without_samples(file: &mut File) {
    let fields = [
        ("Type", "Connection"),
        ("Mode", "Bridge Opening"),
        ("Connection", "Crossing"),
        ("US Type", "2D"),
        ("US SA/2D", AREA),
        ("DS Type", "2D"),
        ("DS SA/2D", AREA),
        ("Weir Shape", ""),
    ];
    let mut row = fields.map(|(_, value)| padded(value)).to_vec();
    row.push(1_i32.to_le_bytes().to_vec());
    file.datasets.push(records(
        "Geometry/Structures/Attributes",
        &fields.map(|(name, _)| name),
        &[("SNN ID", I32)],
        &[row],
    ));
    let table = format!("Geometry/Structures/Property Tables/{AREA}, Crossing");
    file.group_attrs.push((
        table.clone(),
        vec![attr_i32("SSN ID", 1), attr_i32("IB Curve Number", 1)],
    ));
    file.datasets.extend([
        i32_dataset(&format!("{table}/Info"), &[1, 2], &[0, 2], vec![]),
        f32_dataset(
            &format!("{table}/Values"),
            &[2, 2],
            &[0.0, 10.0, 100.0, 11.0],
            vec![],
        ),
    ]);
}

/// The opt-in of a plan with an [`internal_line`].
pub const INTERNAL_LINE_KEY: &str = "bc.2d_internal_line";

/// Adds an internal boundary line `Mid` over the first two cells, with a steady flow of 5 cfs.
pub fn internal_line(file: &mut File) {
    internal_lines(file, &[("Mid", 5.0, 200.0)]);
}

/// Each line supplies a name, flow in cfs and surveyed length in feet.
/// Its two cell intervals cover 200 ft, including in malformed test cases.
pub fn internal_lines(file: &mut File, lines: &[(&str, f32, f32)]) {
    internal_lines_with_intervals(file, lines, &[(0, 0., 100.), (1, 100., 200.)]);
}

/// Give each line the same ordered (cell, start, end) intervals in feet.
pub fn internal_lines_with_intervals(
    file: &mut File,
    lines: &[(&str, f32, f32)],
    intervals: &[(i32, f32, f32)],
) {
    let float = |v: f32| v.to_le_bytes().to_vec();
    let int = |v: i32| v.to_le_bytes().to_vec();
    let attributes = "Geometry/Boundary Condition Lines/Attributes";
    file.datasets.retain(|d| d.name != attributes);
    let row = |name: &str, kind: &str, length| {
        vec![padded(name), padded(AREA), padded(kind), float(length)]
    };
    let mut rows = vec![row("In", "External", 200.0), row("Out", "External", 200.0)];
    let mut cells = Vec::new();
    for &(name, _, length) in lines {
        let id = rows.len() as i32;
        rows.push(row(name, "Internal", length));
        for &(cell, start, end) in intervals {
            cells.push(vec![int(id), int(cell), float(start), float(end)]);
        }
    }
    file.datasets.push(records(
        attributes,
        &["Name", "SA-2D", "Type"],
        &[("Length", F32)],
        &rows,
    ));
    file.datasets.push(records(
        "Geometry/Boundary Condition Lines/Internal Cells",
        &[],
        &[
            ("BC Line ID", I32),
            ("Cell Index", I32),
            ("Station Start", F32),
            ("Station End", F32),
        ],
        &cells,
    ));
    for &(name, flow, _) in lines {
        file.datasets.push(f32_dataset(
            &format!("{FLOWS}/2D: Mesh BCLine: {name}"),
            &[2, 2],
            &[0.0, flow, days(ROWS - 1), flow],
            vec![
                attr_str("2D Flow Area", AREA),
                attr_str("BC Line", name),
                attr_str("Check TW Stage", "False"),
                attr_str("Data Type", "INST-VAL"),
                attr_str("Interval", "Days"),
                attr_str("Start Date", "31Dec2019 2400"),
                attr_str("End Date", "01Jan2020 0200"),
            ],
        ));
    }
}

const SERIES: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
/// The group of the plan's gridded rain, and of the volume account of the mesh.
pub const RAIN: &str = "Event Conditions/Meteorology/Precipitation";
pub const ACCOUNT: &str = "Results/Unsteady/Summary/Volume Accounting/Volume Accounting 2D/Mesh";

fn rows_of(file: &File, name: &str) -> u64 {
    let path = format!("Geometry/2D Flow Areas/{AREA}/{name}");
    let table = file.datasets.iter().find(|d| d.name == path).unwrap();
    table.shape.as_ref().unwrap()[0]
}

/// Adds saved rows at the given minutes, as a finished run has them: water at rest 2 ft above the
/// upper end of the channel.
pub fn saved_rows(file: &mut File, minutes: &[f64]) {
    let count = minutes.len() as u64;
    let (cells, faces) = (
        rows_of(file, "Cells Minimum Elevation"),
        rows_of(file, "Faces Minimum Elevation"),
    );
    let days: Vec<f64> = minutes.iter().map(|m| m / 1440.0).collect();
    let at = |name: &str| format!("{SERIES}/2D Flow Areas/{AREA}/{name}");
    file.datasets.extend([
        f64_dataset(&format!("{SERIES}/Time"), &[count], &days, Vec::new()),
        f32_dataset(
            &at("Water Surface"),
            &[count, cells],
            &vec![102.0; (count * cells) as usize],
            Vec::new(),
        ),
        f32_dataset(
            &at("Face Velocity"),
            &[count, faces],
            &vec![0.0; (count * faces) as usize],
            Vec::new(),
        ),
    ]);
}

/// Adds a cumulative depth (`Cell Cumulative ... Depth`), one value in inches for each saved row.
pub fn saved_depth(file: &mut File, name: &str, inches: &[f32]) {
    let cells = rows_of(file, "Cells Minimum Elevation");
    let values: Vec<f32> = inches
        .iter()
        .flat_map(|v| vec![*v; cells as usize])
        .collect();
    file.datasets.push(f32_dataset(
        &format!("{SERIES}/2D Flow Areas/{AREA}/{name}"),
        &[inches.len() as u64, cells],
        &values,
        vec![attr_str("Units", "in")],
    ));
}

/// Replaces an attribute of a group, or adds it.
pub fn set(file: &mut File, group: &str, attr: Attr) {
    let attrs = file.group_attrs.iter_mut().find(|(path, _)| path == group);
    let attrs = &mut attrs.unwrap().1;
    attrs.retain(|a| a.name != attr.name);
    attrs.push(attr);
}

/// Switches the plan to SWE-ELM. Its normal-depth outlet then needs the opt-in [`SWE_KEY`].
pub fn swe(file: &mut File) {
    set(file, PARAMETERS, text_attr("2D Equation Set", "SWE-ELM"));
    set(file, PARAMETERS, i32_attr("2D Advanced Convergence", &[0]));
    let check = text_attr("2D Boundary Condition Volume Check", "False");
    set(file, PARAMETERS, check);
}

/// Gives each cell terraces at 0.25, 0.5 and 1 ft, where its storage area doubles up to the whole
/// cell. A solve that rises past one is not the last of its step.
pub fn terraces(file: &mut File) {
    let path = |name: &str| format!("Geometry/2D Flow Areas/{AREA}/{name}");
    let low = path("Cells Minimum Elevation");
    let low = file.datasets.iter().find(|d| d.name == low).unwrap();
    let area = (SIZE * SIZE) as f32;
    let (mut info, mut values) = (Vec::new(), Vec::new());
    for bottom in low.data.as_chunks::<4>().0 {
        let bottom = f32::from_le_bytes(*bottom);
        let start = values.len() as i32 / 2;
        if bottom.is_finite() {
            let (mut depth, mut volume) = (0.0, 0.0);
            values.extend([bottom, volume]);
            for (top, share) in [(0.25, 0.125), (0.5, 0.25), (1.0, 0.5), (40.0, 1.0)] {
                volume += (top - depth) * share * area;
                depth = top;
                values.extend([bottom + depth, volume]);
            }
        }
        info.extend([start, values.len() as i32 / 2 - start]);
    }
    let shape = |n: usize| [n as u64 / 2, 2];
    let (rows, table) = (
        path("Cells Volume Elevation Info"),
        path("Cells Volume Elevation Values"),
    );
    file.datasets.retain(|d| d.name != rows && d.name != table);
    file.datasets.extend([
        i32_dataset(&rows, &shape(info.len()), &info, Vec::new()),
        f32_dataset(&table, &shape(values.len()), &values, Vec::new()),
    ]);
}

/// Two hours of area-wide rain, 3 inches in the first hour and 1.5 in the second.
pub fn area_rain(file: &mut File) {
    file.datasets.push(f32_dataset(
        "Event Conditions/Unsteady/Boundary Conditions/Precipitation Hydrographs/2D: Mesh",
        &[3, 2],
        &[0., 0., 1. / 24., 3., 2. / 24., 1.5],
        vec![
            attr_str("Data Type", "PER-CUM"),
            attr_str("2D Flow Area", "Mesh"),
            attr_str("Interval", "Days"),
            attr_str("Start Date", "01JAN2020 00:00:00"),
        ],
    ));
}

/// Lets the Courant number choose the time step.
pub fn courant(file: &mut File) {
    let method = "Representative Length/Velocity";
    for attr in [
        attr_str("Computation Time Courant Method", method),
        attr_f32("Computation Time Step Min Courant", 0.4),
        attr_f32("Computation Time Step Max Courant", 1.0),
        attr_i32("Computation Time Step Count To Double", 4),
        attr_i32("Computation Time Step Max Doubling", 2),
        attr_i32("Computation Time Step Max Halving", 3),
    ] {
        set(file, INFORMATION, attr);
    }
}

/// Writes the plan and the text files HEC-RAS keeps beside it.
pub fn write_plan(dir: &Path, file: &File) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let hdf = dir.join("Channel.p01.tmp.hdf");
    write_new(file, &hdf).unwrap();
    let header = format!(
        "{RELEASE}\r\nInitial Conditions Flow Information\r\n1\r\n\
         Flow and Seasonal Roughness Flag (plan)\r\nF F\r\n2 0 0\r\n3.1E+38\r\n1 1 0 0\r\n\
         Project Title, Plan Title and Plan ShortID\r\nChannel\r\nChannel\r\nCHANNEL\r\n\
         Job Control Information\r\n  Computation Interval  = 30SEC\r\n\
         \x20 Instantaneous Profile = 10MIN\r\n  Hydrograph Interval   = 5MIN\r\n"
    );
    std::fs::write(dir.join("Channel.b01"), header).unwrap();
    std::fs::write(
        dir.join("Channel.x01"),
        format!("{RELEASE}\r\nSection - Arrays Sizes\r\nCHANNEL\r\n 1 2\r\n"),
    )
    .unwrap();
    hdf
}

/// A flood wave of the given peak.
pub fn wave(peak: f32) -> Vec<f32> {
    (0..ROWS)
        .map(|k| {
            let x = (k as f32 - 8.0) / 4.0;
            20.0 + peak / (1.0 + x * x)
        })
        .collect()
}

pub fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}
