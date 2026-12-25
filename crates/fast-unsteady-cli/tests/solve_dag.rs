//! `solve-dag` on synthetic linked plans, against the same chain run through files.
//!
//! Every plan is a small sloping channel built here from numbers alone: an inflow line `In`, a
//! normal-depth outlet `Out` and a reference line `Mid`. The baseline solves the upstream plan,
//! reads the outlet flow from its result file, builds the downstream plan with that flow as its
//! table, and solves it: the hand-off HEC-RAS makes through a DSS file. Its `Results` and those of
//! `solve-dag` must be identical, dataset by dataset and attribute by attribute.

#![cfg(feature = "faer")]

mod common;

use fast_unsteady_2d::multirate::ScreeningConfig;
use fast_unsteady_2d::route::{self, Backend, Engine, Switches};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{
    F32, I32, attr_f32, attr_i32, attr_str, attr_str_array, compound_strings_dataset,
    compound_type, contiguous, f32_dataset, f64_dataset, i32_dataset,
};
use fast_unsteady_h5::{Attr, Dataset, File, H5Type, write_new};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const RELEASE: &str = "HEC-RAS 7.0.2 October 2026";
const AREA: &str = "Mesh";
const FLOWS: &str = "Event Conditions/Unsteady/Boundary Conditions/Flow Hydrographs";
const HYDROGRAPHS: &str = "Results/Unsteady/Output/Output Blocks/DSS Hydrograph Output/Unsteady Time Series/2D Flow Areas/Mesh";
/// Hydrograph rows of the two-hour window.
const ROWS: usize = 25;
const INTERVAL: f64 = 300.0;

/// Cells along and across the channel, and their size in feet.
const LONG: usize = 10;
const WIDE: usize = 2;
const SIZE: f64 = 100.0;

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("fu-solve-dag-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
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

fn f32_attr(name: &str, values: &[f32]) -> Attr {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    numbers(name, F32, values.len(), bytes)
}

fn i32_attr(name: &str, values: &[i32]) -> Attr {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    numbers(name, I32, values.len(), bytes)
}

fn text_attr(name: &str, value: &str) -> Attr {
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

fn faces() -> Faces {
    let cell = |i: usize, j: usize| (i + LONG * j) as i32;
    let point = |i: usize, j: usize| (i + (LONG + 1) * j) as i32;
    let mut out = Faces {
        cells: Vec::new(),
        points: Vec::new(),
        normals: Vec::new(),
        across: vec![Vec::new(); LONG + 1],
        ghosts: 0,
    };
    let mut add = |a: Option<i32>, b: Option<i32>, points, normal: [f32; 2]| {
        let mut side = |cell: Option<i32>| {
            cell.unwrap_or_else(|| {
                out.ghosts += 1;
                (LONG * WIDE + out.ghosts - 1) as i32
            })
        };
        out.cells.push([side(a), side(b)]);
        out.points.push(points);
        out.normals.push([normal[0], normal[1], SIZE as f32]);
        out.cells.len() as i32 - 1
    };
    for i in 0..=LONG {
        for j in 0..WIDE {
            let left = (i > 0).then(|| cell(i - 1, j));
            let right = (i < LONG).then(|| cell(i, j));
            let id = add(left, right, [point(i, j), point(i, j + 1)], [1.0, 0.0]);
            out.across[i].push(id);
        }
    }
    let mut add = |a: Option<i32>, b: Option<i32>, points| {
        let mut side = |cell: Option<i32>| {
            cell.unwrap_or_else(|| {
                out.ghosts += 1;
                (LONG * WIDE + out.ghosts - 1) as i32
            })
        };
        out.cells.push([side(a), side(b)]);
        out.points.push(points);
        out.normals.push([0.0, 1.0, SIZE as f32]);
    };
    for j in 0..=WIDE {
        for i in 0..LONG {
            let below = (j > 0).then(|| cell(i, j - 1));
            let above = (j < WIDE).then(|| cell(i, j));
            add(below, above, [point(i + 1, j), point(i, j)]);
        }
    }
    out
}

/// The bed of a cell column.
fn bed(i: usize) -> f32 {
    100.0 - 0.3 * i as f32
}

fn mesh(file: &mut File) -> Faces {
    let faces = faces();
    let physical = LONG * WIDE;
    let cells = physical + faces.ghosts;
    let root = format!("Geometry/2D Flow Areas/{AREA}");
    let path = |name: &str| format!("{root}/{name}");
    let bed_of = |cell: i32| (cell < physical as i32).then(|| bed(cell as usize % LONG));

    let mut centers = Vec::new();
    for j in 0..WIDE {
        for i in 0..LONG {
            centers.extend([(i as f64 + 0.5) * SIZE, (j as f64 + 0.5) * SIZE]);
        }
    }
    let points: Vec<f64> = (0..=WIDE)
        .flat_map(|j| (0..=LONG).flat_map(move |i| [i as f64 * SIZE, j as f64 * SIZE]))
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
fn lines(file: &mut File, faces: &Faces) {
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
    let rows: Vec<Vec<Vec<u8>>> = faces.across[LONG / 2]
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
fn plan(flow: &[f32]) -> File {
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
        "Plan Data/Plan Information",
        vec![
            attr_str("Plan Name", "Channel"),
            attr_str("Plan ShortID", "CHANNEL"),
            attr_str("Geometry Filename", "Channel.g01"),
            attr_str("Simulation Start Time", "01Jan2020 00:00:00"),
            attr_str("Simulation End Time", "01Jan2020 02:00:00"),
            attr_str("Computation Time Step Base", "30SEC"),
            attr_str("Base Output Interval", "10MIN"),
        ],
    );
    group(
        &mut file,
        "Plan Data/Plan Parameters",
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
        "Event Conditions/Unsteady/Initial Conditions",
        vec![attr_str("Startup Mode", "Computed")],
    );
    // No 1D reach stands beside the mesh.
    let reach = "Geometry/GeomPreprocess/Reach Connections/ICSU";
    file.datasets
        .push(i32_dataset(reach, &[1], &[0], Vec::new()));
    let faces = mesh(&mut file);
    lines(&mut file, &faces);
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
        attr_str("End Date", "01Jan2020 0200"),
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
        line("Out", &faces.across[LONG]),
    ));
    file
}

fn write_plan(dir: &Path, file: &File) -> PathBuf {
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
fn wave(peak: f32) -> Vec<f32> {
    (0..ROWS)
        .map(|k| {
            let x = (k as f32 - 8.0) / 4.0;
            20.0 + peak / (1.0 + x * x)
        })
        .collect()
}

fn command(args: &[&str]) -> Output {
    common::cli().args(args).output().unwrap()
}

fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn solve(plan: &Path, out: &Path) {
    solve_with(plan, out, &[]);
}

fn solve_with(plan: &Path, out: &Path, more: &[&str]) {
    let args = ["solve", text(plan), "--out", text(out), "--solver", "faer"];
    let done = command(&[&args, more].concat());
    let code = done.status.code();
    assert!(
        matches!(code, Some(0 | 4)),
        "{code:?}\n{}\n{}",
        String::from_utf8_lossy(&done.stdout),
        String::from_utf8_lossy(&done.stderr)
    );
}

/// Runs a graph and returns its exit code and the last JSON document it printed.
fn dag(graph: &Path, out: &Path, more: &[&str]) -> (Option<i32>, Value) {
    let mut args = vec!["solve-dag", "--graph", text(graph), "--out-dir", text(out)];
    args.extend(["--solver", "faer"]);
    args.extend(more);
    let done = command(&args);
    let stdout = String::from_utf8(done.stdout).unwrap();
    let report = serde_json::Deserializer::from_str(&stdout)
        .into_iter::<Value>()
        .last();
    let Some(Ok(report)) = report else {
        panic!("{stdout}\n{}", String::from_utf8_lossy(&done.stderr));
    };
    (done.status.code(), report)
}

/// The flow of a line in the hydrograph block of a result file.
fn flow(result: &Path, dataset: &str, columns: usize, column: usize) -> Vec<f32> {
    let h5 = H5::open(result).unwrap();
    let (shape, values) = h5.f32_array(&format!("{HYDROGRAPHS}/{dataset}")).unwrap();
    assert_eq!(shape, [ROWS as u64, columns as u64]);
    values.into_iter().skip(column).step_by(columns).collect()
}

fn outlet(result: &Path) -> Vec<f32> {
    flow(result, "Boundary Conditions/Out", 2, 1)
}

/// The two results hold the same results, bit for bit, and document the same inflow.
fn assert_same(a: &Path, b: &Path) {
    let (x, y) = (H5::open(a).unwrap(), H5::open(b).unwrap());
    for group in ["Results", "Event Conditions"] {
        let difference = x.difference(&y, group).unwrap();
        assert_eq!(difference, None, "{} {}", a.display(), b.display());
    }
}

/// The result of the plan with `inflow` as its table, solved on its own.
fn from_file(scratch: &Scratch, name: &str, inflow: &[f32]) -> PathBuf {
    let plan = write_plan(&scratch.path(&format!("file-{name}")), &plan(inflow));
    let out = scratch.path(&format!("file-{name}.hdf"));
    solve(&plan, &out);
    out
}

fn graph(scratch: &Scratch, name: &str, text: &str) -> PathBuf {
    let path = scratch.path(name);
    std::fs::write(&path, text).unwrap();
    path
}

fn node(name: &str) -> String {
    format!("[nodes.{name}]\nplan = \"{name}/Channel.p01.tmp.hdf\"\n")
}

fn edge(from: &str, to: &str, more: &str) -> String {
    format!(
        "[[edges]]\nfrom = \"{from}\"\nline = \"Out\"\nto = \"{to}\"\nto_line = \"In\"\n{more}\n"
    )
}

const MODES: [&str; 3] = ["wave", "stream", "sequential"];

/// Two and three plans in a row. The plans' own tables downstream are never read.
#[test]
fn a_chain_gives_the_results_of_a_chain_through_files() {
    let scratch = Scratch::new("chain");
    let own = wave(1.0);
    write_plan(&scratch.path("a"), &plan(&wave(900.0)));
    write_plan(&scratch.path("b"), &plan(&own));
    write_plan(&scratch.path("c"), &plan(&own));
    let first = from_file(&scratch, "a", &wave(900.0));
    let second = from_file(&scratch, "b", &outlet(&first));
    let third = from_file(&scratch, "c", &outlet(&second));
    let peak = |q: &[f32]| q.iter().copied().fold(0.0, f32::max);
    assert!(peak(&outlet(&third)) > 300.0, "the wave runs through");

    let nodes = [node("a"), node("b"), node("c")].concat();
    let two = [&nodes, &*edge("a", "b", "")].concat();
    let three = [two.clone(), edge("b", "c", "")].concat();
    let two = graph(&scratch, "two.toml", &two);
    let three = graph(&scratch, "three.toml", &three);
    for mode in MODES {
        let out = scratch.path(&format!("three-{mode}"));
        let (code, report) = dag(&three, &out, &["--dag-mode", mode]);
        let report = &report["solve_dag"];
        assert_eq!(code, Some(0), "{report:#}");
        assert_eq!(report["order"], serde_json::json!(["a", "b", "c"]));
        for hand_off in report["hand_offs"].as_array().unwrap() {
            assert_eq!(hand_off["checked"], true);
            assert_eq!(hand_off["rows_handed_on"], ROWS);
        }
        assert_same(&out.join("a/storm-0.hdf"), &first);
        assert_same(&out.join("b/storm-0.hdf"), &second);
        assert_same(&out.join("c/storm-0.hdf"), &third);
    }
    // One job is enough for either mode, and an unlinked node keeps its own table.
    let out = scratch.path("two-stream");
    let more = ["--dag-mode", "stream", "--jobs", "1"];
    assert_eq!(dag(&two, &out, &more).0, Some(0));
    assert_same(&out.join("b/storm-0.hdf"), &second);
    let unlinked = from_file(&scratch, "own", &own);
    assert_same(&out.join("c/storm-0.hdf"), &unlinked);
    assert_ne!(outlet(&unlinked), outlet(&second));
}

/// Diffusion wave and SWE-ELM, on a fixed and on a Courant step, hand on the same rows while they
/// run as after they are done.
#[test]
fn every_time_loop_hands_on_its_flows() {
    let scratch = Scratch::new("loops");
    let keys = ["bc.2d_normal_depth.swe_elm"];
    let allow: Vec<&str> = keys
        .iter()
        .flat_map(|key| ["--allow-unqualified-feature", key])
        .collect();
    for (equation, courant) in [
        ("Diffusion Wave", true),
        ("SWE-ELM", false),
        ("SWE-ELM", true),
    ] {
        let name = format!("{}-{courant}", &equation[..3]);
        let variant = |flow: &[f32]| {
            let mut file = plan(flow);
            for (path, attrs) in &mut file.group_attrs {
                if path == "Plan Data/Plan Parameters" {
                    attrs.retain(|a| a.name != "2D Equation Set");
                    attrs.push(text_attr("2D Equation Set", equation));
                    attrs.push(i32_attr("2D Advanced Convergence", &[0]));
                    attrs.push(text_attr("2D Boundary Condition Volume Check", "False"));
                } else if path == "Plan Data/Plan Information" && courant {
                    attrs.extend([
                        attr_str(
                            "Computation Time Courant Method",
                            "Representative Length/Velocity",
                        ),
                        attr_f32("Computation Time Step Min Courant", 0.4),
                        attr_f32("Computation Time Step Max Courant", 1.0),
                        attr_i32("Computation Time Step Count To Double", 4),
                        attr_i32("Computation Time Step Max Doubling", 2),
                        attr_i32("Computation Time Step Max Halving", 3),
                    ]);
                }
            }
            file
        };
        let alone = |label: &str, flow: &[f32]| {
            let plan = write_plan(&scratch.path(&format!("{name}-{label}")), &variant(flow));
            let out = scratch.path(&format!("{name}-{label}.hdf"));
            solve_with(&plan, &out, &allow);
            out
        };
        let first = alone("a", &wave(300.0));
        let second = alone("file", &outlet(&first));
        write_plan(&scratch.path(&format!("{name}-b")), &variant(&wave(1.0)));
        let (a, b) = (format!("{name}-a"), format!("{name}-b"));
        let text = [node(&a), node(&b), edge(&a, &b, "")].concat();
        let file = graph(&scratch, &format!("{name}.toml"), &text);
        for mode in ["wave", "stream"] {
            let out = scratch.path(&format!("{name}-{mode}"));
            let more = [&["--dag-mode", mode], &*allow].concat();
            let (code, report) = dag(&file, &out, &more);
            assert_eq!(code, Some(0), "{name}: {report:#}");
            let hand_off = &report["solve_dag"]["hand_offs"][0];
            let at = |key: &str| hand_off[key].as_f64().unwrap();
            assert!(at("first_row_seconds") < at("complete_seconds"));
            assert_same(&out.join(format!("{a}/storm-0.hdf")), &first);
            assert_same(&out.join(format!("{b}/storm-0.hdf")), &second);
        }
    }
}

/// Two plans feed one line: their flows are added in float64 and stored in float32, one scaled
/// and shifted by two rows.
#[test]
fn a_fan_in_adds_the_upstream_flows() {
    let scratch = Scratch::new("fan-in");
    for (name, peak) in [("a", 900.0), ("b", 500.0), ("c", 1.0)] {
        write_plan(&scratch.path(name), &plan(&wave(peak)));
    }
    let qa = outlet(&from_file(&scratch, "a", &wave(900.0)));
    let qb = outlet(&from_file(&scratch, "b", &wave(500.0)));
    let sum: Vec<f32> = (0..ROWS)
        .map(|k| (f64::from(qa[k]) + 0.5 * f64::from(qb[k.saturating_sub(2)])) as f32)
        .collect();
    let expected = from_file(&scratch, "c", &sum);
    let text = [
        node("a"),
        node("b"),
        node("c"),
        edge("a", "c", "aggregate = \"sum\""),
        edge(
            "b",
            "c",
            "aggregate = \"sum\"\nscale = 0.5\ntime_shift_seconds = 600",
        ),
    ]
    .concat();
    let tree = graph(&scratch, "tree.toml", &text);
    for mode in MODES {
        let out = scratch.path(mode);
        let (code, report) = dag(&tree, &out, &["--dag-mode", mode]);
        assert_eq!(code, Some(0), "{report:#}");
        assert_same(&out.join("c/storm-0.hdf"), &expected);
    }
    // The float64 mode routes nearly the same flow; its file documents it in float32.
    let native = text.replace("aggregate", "transfer = \"f64_native\"\naggregate");
    let native = graph(&scratch, "native.toml", &native);
    let out = scratch.path("native");
    assert_eq!(dag(&native, &out, &[]).0, Some(0));
    let (got, want) = (outlet(&out.join("c/storm-0.hdf")), outlet(&expected));
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-3 * w.abs().max(1.0), "{g} {w}");
    }
    // Without the word "sum" the second edge is refused.
    let unmarked = text.replace("aggregate = \"sum\"", "");
    let unmarked = graph(&scratch, "unmarked.toml", &unmarked);
    let (code, report) = dag(&unmarked, &scratch.path("unmarked"), &[]);
    assert_eq!(code, Some(3));
    assert_eq!(report["refusals"][0]["key"], "dag.duplicate_target");
}

/// Two and four storms, each with its own hydrograph, go through the whole chain at once.
#[test]
fn storms_keep_their_own_flows_through_the_graph() {
    let scratch = Scratch::new("storms");
    let peaks = [300.0, 600.0, 900.0, 1200.0];
    write_plan(&scratch.path("b"), &plan(&wave(1.0)));
    let mut expected = Vec::new();
    for (k, &peak) in peaks.iter().enumerate() {
        write_plan(&scratch.path(&format!("a{k}")), &plan(&wave(peak)));
        let up = from_file(&scratch, &format!("up{k}"), &wave(peak));
        expected.push(from_file(&scratch, &format!("down{k}"), &outlet(&up)));
    }
    for storms in [2, 4] {
        let mut nodes = serde_json::json!({
            "a": {"plans": {}},
            "b": {"plan": "b/Channel.p01.tmp.hdf"},
        });
        let mut listed = Vec::new();
        for k in 0..storms {
            nodes["a"]["plans"][format!("s{k}")] = format!("a{k}/Channel.p01.tmp.hdf").into();
            listed.push(serde_json::json!({"name": format!("s{k}")}));
        }
        let json = serde_json::json!({
            "storms": listed,
            "nodes": nodes,
            "edges": [{"from": "a", "line": "Out", "to": "b", "to_line": "In"}],
        });
        let file = graph(&scratch, &format!("s{storms}.json"), &json.to_string());
        for mode in ["wave", "stream"] {
            let out = scratch.path(&format!("{mode}{storms}"));
            let (code, report) = dag(&file, &out, &["--dag-mode", mode]);
            assert_eq!(code, Some(0), "{report:#}");
            assert_eq!(report["solve_dag"]["solves"], 2 * storms);
            for (k, expected) in expected.iter().take(storms).enumerate() {
                assert_same(&out.join(format!("b/s{k}.hdf")), expected);
            }
        }
    }
}

/// The flow of a reference line inside the upstream area feeds the downstream plan.
#[test]
fn a_reference_line_can_feed_a_plan() {
    let scratch = Scratch::new("reference");
    write_plan(&scratch.path("a"), &plan(&wave(900.0)));
    write_plan(&scratch.path("b"), &plan(&wave(1.0)));
    let edge = edge("a", "b", "from_kind = \"reference\"").replace("\"Out\"", "\"Mid\"");
    let file = graph(&scratch, "g.toml", &[node("a"), node("b"), edge].concat());
    for mode in ["wave", "stream"] {
        let out = scratch.path(mode);
        let (code, report) = dag(&file, &out, &["--dag-mode", mode]);
        assert_eq!(code, Some(0), "{report:#}");
        let mid = flow(&out.join("a/storm-0.hdf"), "Reference Lines/Flow", 1, 0);
        assert!(mid.iter().copied().fold(0.0, f32::max) > 300.0, "{mid:?}");
        let expected = from_file(&scratch, mode, &mid);
        assert_same(&out.join("b/storm-0.hdf"), &expected);
    }
    let vram = ["--solver", "gpu-amg-vram"];
    let (code, report) = dag(&file, &scratch.path("vram"), &vram);
    assert_eq!(code, Some(3));
    assert_eq!(report["refusals"][0]["key"], "dag.reference_line_on_vram");
}

/// Two models that feed each other are refused before anything runs.
#[test]
fn a_cycle_is_refused_and_nothing_is_written() {
    let scratch = Scratch::new("cycle");
    // The plans do not exist: the graph is refused before they are opened.
    let text = [
        node("east"),
        node("west"),
        edge("east", "west", ""),
        edge("west", "east", ""),
    ]
    .concat();
    let file = graph(&scratch, "loop.toml", &text);
    let out = scratch.path("out");
    let (code, report) = dag(&file, &out, &[]);
    assert_eq!(code, Some(3));
    assert_eq!(report["verdict"], "refused");
    assert_eq!(report["output_written"], false);
    let refusal = &report["refusals"][0];
    assert_eq!(refusal["key"], "dag.cycle_unsupported");
    assert_eq!(refusal["edges"].as_array().unwrap().len(), 2);
    let detail = refusal["detail"].as_str().unwrap();
    assert!(detail.contains("east (Out) -> west (In)"), "{detail}");
    assert!(detail.contains("west (Out) -> east (In)"), "{detail}");
    assert!(!out.exists());
}

/// Lines and windows are checked before any solve, and `--check` solves nothing.
#[test]
fn a_graph_is_checked_against_its_plans() {
    let scratch = Scratch::new("check");
    write_plan(&scratch.path("a"), &plan(&wave(900.0)));
    write_plan(&scratch.path("b"), &plan(&wave(1.0)));
    let mut long = plan(&wave(1.0));
    let info = &mut long.group_attrs[0].1;
    info.retain(|a| a.name != "Simulation End Time");
    info.push(attr_str("Simulation End Time", "01Jan2020 03:00:00"));
    write_plan(&scratch.path("late"), &long);
    let nodes = [node("a"), node("b"), node("late")].concat();
    let out = scratch.path("out");
    let refused = |name: &str, edge: String| {
        let file = graph(&scratch, name, &[&nodes, &*edge].concat());
        let (code, report) = dag(&file, &out, &[]);
        assert_eq!(code, Some(3), "{report:#}");
        assert!(!out.exists());
        report["refusals"][0].clone()
    };
    let missing = refused(
        "1.toml",
        edge("a", "b", "").replace("\"Out\"", "\"Outlet\""),
    );
    assert_eq!(missing["key"], "dag.unknown_outflow_line");
    assert!(missing["detail"].as_str().unwrap().contains("Out"));
    let not_a_flow = refused("2.toml", edge("a", "b", "").replace("\"In\"", "\"Out\""));
    assert_eq!(not_a_flow["key"], "dag.unknown_inflow_line");
    let window = refused("3.toml", edge("a", "late", ""));
    assert_eq!(window["key"], "dag.window_not_covered");

    let good = graph(
        &scratch,
        "good.toml",
        &[&nodes, &*edge("a", "b", "")].concat(),
    );
    let (code, report) = dag(&good, &out, &["--check"]);
    assert_eq!((code, &report["verdict"]), (Some(0), &"accepted".into()));
    assert_eq!(report["hand_offs"][0]["rows"], ROWS);
    assert!(!out.exists());
}

/// A plan the solver refuses takes the plans downstream of it with it; the others are solved.
#[test]
fn a_failed_node_stops_its_branch_only() {
    let scratch = Scratch::new("failure");
    let mut refused = plan(&wave(900.0));
    for (path, attrs) in &mut refused.group_attrs {
        if path.ends_with("Initial Conditions") {
            *attrs = vec![attr_str("Startup Mode", "Restart File")];
        }
    }
    write_plan(&scratch.path("a"), &refused);
    write_plan(&scratch.path("b"), &plan(&wave(1.0)));
    write_plan(&scratch.path("c"), &plan(&wave(1.0)));
    let text = [node("a"), node("b"), node("c"), edge("a", "b", "")].concat();
    let file = graph(&scratch, "g.toml", &text);
    for mode in ["wave", "stream"] {
        let out = scratch.path(mode);
        let (code, report) = dag(&file, &out, &["--dag-mode", mode]);
        assert_eq!(code, Some(1), "{report:#}");
        let status: Vec<&str> = report["solve_dag"]["per_solve"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["status"].as_str().unwrap())
            .collect();
        // In flow order: the two sources, then b.
        assert_eq!(status, ["failed", "solved", "skipped"], "{report:#}");
        assert!(!out.join("b/storm-0.hdf").exists());
        assert!(out.join("c/storm-0.hdf").exists());
    }
}

// The warning about the multirate mode, on both ways into a solve. The tests are here because this
// file builds whole plans.

/// A plan the multirate mode takes: diffusion wave with Courant steps.
fn courant_plan() -> File {
    let mut file = plan(&wave(900.0));
    for (path, attrs) in &mut file.group_attrs {
        if path == "Plan Data/Plan Parameters" {
            attrs.push(i32_attr("2D Advanced Convergence", &[0]));
            attrs.push(text_attr("2D Boundary Condition Volume Check", "False"));
        } else if path == "Plan Data/Plan Information" {
            let method = "Representative Length/Velocity";
            attrs.extend([
                attr_str("Computation Time Courant Method", method),
                attr_f32("Computation Time Step Min Courant", 0.4),
                attr_f32("Computation Time Step Max Courant", 1.0),
                attr_i32("Computation Time Step Count To Double", 4),
                attr_i32("Computation Time Step Max Doubling", 2),
                attr_i32("Computation Time Step Max Halving", 3),
            ]);
        }
    }
    file
}

/// How often a run that ended well printed the warning about the multirate mode.
fn warnings(done: &Output) -> usize {
    let stderr = String::from_utf8_lossy(&done.stderr);
    assert!(matches!(done.status.code(), Some(0 | 4)), "{stderr}");
    stderr.matches("WARNING: multirate stepping is on").count()
}

/// The command line prints the warning before it reads the plan; the solve does not repeat it.
/// The key alone only permits the mode.
#[test]
fn a_multirate_solve_on_the_command_line_warns_once() {
    let scratch = Scratch::new("multirate-command");
    let plan = &write_plan(&scratch.path("a"), &courant_plan());
    let key = ["--allow-unqualified-feature", "solver.multirate_screening"];
    let ratio = [&key[..], &["--screening-ratio", "4"]].concat();
    for (more, on) in [(&[][..], false), (&key, false), (&ratio, true)] {
        let out = &scratch.path(&format!("{}-options.hdf", more.len()));
        let args = ["solve", text(plan), "--out", text(out), "--solver", "faer"];
        let done = command(&[&args, more].concat());
        assert_eq!(warnings(&done), usize::from(on), "{more:?}");
        let report = String::from_utf8_lossy(&done.stdout);
        assert_eq!(report.contains("\"screening_multirate\""), on, "{more:?}");
    }
}

/// A Rust program that switches the mode on through the library gets the same warning. To read
/// what the library prints, the test starts itself again and solves in that second process.
#[test]
fn a_multirate_solve_through_the_library_warns_once() {
    const PLAN: &str = "FU_TEST_MULTIRATE_PLAN";
    if let Some(plan) = std::env::var_os(PLAN) {
        let bundle = Bundle::open(Path::new(&plan), None).unwrap();
        let switches = Switches {
            screening_multirate: Some(ScreeningConfig::default()),
            ..Switches::default()
        };
        let (engine, backend) = (Engine::DiffusionWave, Backend::Faer);
        let (corrections, opt_ins) = Default::default();
        let solved = route::solve_with(&bundle, engine, backend, 1, corrections, opt_ins, switches);
        assert!(solved.unwrap().multirate_stats.is_some(), "the mode is off");
        return;
    }
    let scratch = Scratch::new("multirate-library");
    let plan = write_plan(&scratch.path("a"), &courant_plan());
    let name = "a_multirate_solve_through_the_library_warns_once";
    let done = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"])
        .env(PLAN, &plan)
        .output()
        .unwrap();
    assert_eq!(warnings(&done), 1);
}
