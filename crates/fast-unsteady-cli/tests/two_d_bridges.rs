//! A rating-curve bridge across the synthetic channel, under the rules of HEC-RAS 6.6 and 7.0.
//! HEC-RAS 7.0.2 stops on a bridge with a cell on both its upstream and its downstream side;
//! HEC-RAS 6.6 computes it, and the cell enters both stage averages (docs/2d-bridges.md).

#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{LONG, Scratch, WIDE, plan, text, wave, write_plan};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{
    F32, I32, attr_f32, attr_i32, attr_str, compound_type, contiguous, f32_dataset, f64_dataset,
    i32_dataset,
};
use fast_unsteady_h5::{Dataset, File, H5Type};
use serde_json::Value;
use std::path::{Path, PathBuf};

const NAME: &str = "Crossing";
const KEY: &str = "geometry.2d_bridges";
const ALLOW: [&str; 2] = ["--allow-unqualified-feature", KEY];
const ROOT: &str = "Geometry/Structures";
/// The bridge stands on the cell boundary 500 ft down the channel.
const COLUMN: usize = 5;

/// The release that wrote the geometry.
#[derive(Clone, Copy, PartialEq)]
enum Written {
    /// The execution sidecar alone describes the centerline in a 6.4.1 bundle.
    Hecras641,
    /// The four tables of 6.6, whose `2DBR Faces` are the centerline faces of a narrow deck.
    Hecras66,
    /// All six tables of 7.0.
    Hecras70,
}

fn cell(column: usize, row: usize) -> i32 {
    (column + LONG * row) as i32
}

/// The face across the channel at `column`.
fn across(column: usize, row: usize) -> i32 {
    (column * WIDE + row) as i32
}

fn point(column: usize, row: usize) -> i32 {
    (column + (LONG + 1) * row) as i32
}

/// The faces along the channel between the two rows of cells, at `column`.
fn along(column: usize) -> i32 {
    ((LONG + 1) * WIDE + LONG + column) as i32
}

enum Field<'a> {
    Text(&'a str),
    Int(i32),
    Float(f32),
}

fn table(name: &str, columns: &[&str], rows: &[Vec<Field>]) -> Dataset {
    const TEXT_WIDTH: u32 = 24; // Includes "Weir/Gate/Culverts".
    let mut types = Vec::new();
    for (column, field) in columns.iter().zip(&rows[0]) {
        types.push((
            *column,
            match field {
                Field::Text(_) => H5Type::Str { len: TEXT_WIDTH },
                Field::Int(_) => I32,
                Field::Float(_) => F32,
            },
        ));
    }
    let mut data = Vec::new();
    for field in rows.iter().flatten() {
        match field {
            Field::Text(text) => {
                data.extend(text.as_bytes());
                data.resize(data.len() + TEXT_WIDTH as usize - text.len(), 0);
            }
            Field::Int(value) => data.extend(value.to_le_bytes()),
            Field::Float(value) => data.extend(value.to_le_bytes()),
        }
    }
    let shape = [rows.len() as u64];
    contiguous(
        &format!("{ROOT}/{name}"),
        compound_type(&types),
        &shape,
        data,
    )
}

/// The row of the bridge in the structure table, with what HEC-RAS writes for a plain one.
fn attributes(name: &'static str, node: i32) -> Vec<(&'static str, Field<'static>)> {
    use Field::{Float, Int, Text};
    let mut row = vec![
        ("Type", Text("Connection")),
        ("Mode", Text("Bridge Opening")),
        ("Connection", Text(name)),
        ("US Type", Text("2D")),
        ("US SA/2D", Text("Mesh")),
        ("DS Type", Text("2D")),
        ("DS SA/2D", Text("Mesh")),
        ("Weir Shape", Text("Broad Crested")),
        ("SNN ID", Int(node)),
        ("Weir Width", Float(20.0)),
        ("Upstream Distance", Float(100.0)),
        ("Weir Max Submergence", Float(0.98)),
        ("Weir Coef", Float(2.6)),
        ("Linear Routing Positive Coef", Float(0.05)),
        ("Linear Routing Negative Coef", Float(0.05)),
    ];
    let texts = [
        "River", "Reach", "RS", "US River", "US Reach", "US RS", "DS River", "DS Reach",
    ];
    row.extend(
        texts
            .iter()
            .chain(&["DS RS", "Node Name"])
            .map(|&name| (name, Text(""))),
    );
    let counts = [
        "LW HW Position",
        "LW TW Position",
        "LW Span Multiple",
        "Use 2D for Overflow",
        "Use Velocity into 2D",
        "Use WS for Weir Reference",
        "Culvert Groups",
        "Culverts Flap Gates",
        "Gate Groups",
        "Use Override HW Connectivity",
        "Use Override TW Connectivity",
        "Use RC Family",
        "Use Override HTabIBCurves",
        "Default Centerline",
    ];
    row.extend(counts.map(|name| (name, Int(0))));
    let absent = [
        "Weir Min Elevation",
        "Weir Design EG Head",
        "Weir Design Spillway HT",
        "Weir US Slope",
        "Weir DS Slope",
        "Linear Routing Elevation",
        "LW HW Distance",
        "LW TW Distance",
        "Hagers Weir Coef",
        "Hagers Height",
        "Hagers Slope",
        "Hagers Angle",
        "Hagers Radius",
        "Pilot Flow",
    ];
    row.extend(absent.map(|name| (name, Float(f32::NAN))));
    row
}

/// Writes the channel with a bridge whose approach sections cross the given cells, 100 ft each.
fn bridge(dir: &Path, written: Written, upstream: [i32; 2], downstream: [i32; 2]) -> PathBuf {
    let one = Placed {
        name: NAME,
        column: COLUMN,
        upstream,
        downstream,
        ends: [200.0, 0.0],
        rows: &[1, 0],
    };
    bridges(dir, written, &[one])
}

/// One bridge of a plan, on the cell boundary at `column`.
struct Placed<'a> {
    name: &'static str,
    column: usize,
    /// The cells of its two approach sections, each with an equal share of the centerline.
    upstream: [i32; 2],
    downstream: [i32; 2],
    /// Where the centerline starts and ends across the channel; upstream is right of it.
    ends: [f64; 2],
    /// The rows of cells whose face at `column` is a centerline face, in its direction.
    rows: &'a [usize],
}

fn bridges(dir: &Path, written: Written, placed: &[Placed]) -> PathBuf {
    bridges_with(dir, written, placed, |_| {})
}

fn sidecar_list(values: &[i32]) -> String {
    let fields: String = values.iter().map(|v| format!("{v:>8}")).collect();
    format!("{:>8}\r\n{fields}\r\n", values.len())
}

fn bridges_with(
    dir: &Path,
    written: Written,
    placed: &[Placed],
    edit: impl FnOnce(&mut File),
) -> PathBuf {
    use Field::{Float, Int};
    let mut file: File = plan(&wave(1500.0));
    let id = |k: usize| Int(k as i32);
    let samples = |pick: fn(&Placed) -> [i32; 2]| -> Vec<Vec<Field>> {
        let mut rows = Vec::new();
        for (k, one) in placed.iter().enumerate() {
            let half = ((one.ends[0] - one.ends[1]) / 2.0) as f32;
            for (i, cell) in pick(one).into_iter().enumerate() {
                let start = half * i as f32;
                rows.push(vec![
                    id(k),
                    Int(0),
                    Int(cell),
                    Float(start),
                    Float(start + half),
                ]);
            }
        }
        rows
    };
    let section = [
        "Structure ID",
        "Mesh ID",
        "Cell Index",
        "Station Start",
        "Station End",
    ];
    let (mut deck, mut faces, mut edges) = (Vec::new(), Vec::new(), Vec::new());
    let (mut info, mut points) = (Vec::new(), Vec::new());
    for (k, one) in placed.iter().enumerate() {
        for column in [one.column - 1, one.column] {
            for &row in one.rows {
                let member = cell(column, row);
                deck.push(vec![id(k), Int(0), Int(member), Float(130.0), Float(120.0)]);
            }
        }
        for &row in one.rows {
            let face = across(one.column, row);
            faces.push(vec![id(k), Int(0), Int(face)]);
            let [a, b] = [point(one.column, row + 1), point(one.column, row)];
            edges.push(vec![id(k), Int(0), Int(face), Int(a), Int(b)]);
        }
        if written == Written::Hecras70 && one.rows.len() == WIDE {
            for face in [along(one.column - 1), along(one.column)] {
                faces.push(vec![id(k), Int(0), Int(face)]);
            }
        }
        info.extend([2 * k as i32, 2, k as i32, 1]);
        let x = 100.0 * one.column as f64;
        points.extend([x, one.ends[0], x, one.ends[1]]);
    }
    let columns: Vec<_> = attributes(NAME, 1).into_iter().map(|(c, _)| c).collect();
    let values: Vec<Vec<Field>> = (1..)
        .zip(placed)
        .map(|(node, one)| {
            attributes(one.name, node)
                .into_iter()
                .map(|(_, v)| v)
                .collect()
        })
        .collect();
    let count = placed.len() as u64;
    file.datasets.extend([
        table("Attributes", &columns, &values),
        table("2DBR US Cells", &section, &samples(|one| one.upstream)),
        table("2DBR DS Cells", &section, &samples(|one| one.downstream)),
        table(
            "2DBR Cells",
            &[
                "Structure ID",
                "Mesh ID",
                "Cell Index",
                "High Chord",
                "Low Chord",
            ],
            &deck,
        ),
        table(
            "2DBR Faces",
            &["Structure ID", "Mesh ID", "Face Index"],
            &faces,
        ),
        // Upstream is right of the centerline, which therefore runs down the page.
        i32_dataset(
            &format!("{ROOT}/Centerline Info"),
            &[count, 4],
            &info,
            Vec::new(),
        ),
        f64_dataset(
            &format!("{ROOT}/Centerline Points"),
            &[2 * count, 2],
            &points,
            Vec::new(),
        ),
    ]);
    let mesh = "Geometry/2D Flow Areas/Mesh";
    let count = ((LONG + 1) * WIDE + LONG * (WIDE + 1)) as u64;
    file.datasets.push(i32_dataset(
        &format!("{mesh}/Faces Perimeter Info"),
        &[count, 2],
        &vec![0; 2 * count as usize],
        Vec::new(),
    ));
    file.datasets.push(f64_dataset(
        &format!("{mesh}/Faces Perimeter Values"),
        &[1, 2],
        &[0.0, 0.0],
        Vec::new(),
    ));
    if written == Written::Hecras70 {
        let columns = [
            "Structure ID",
            "Mesh ID",
            "Face Index",
            "FP Start Index",
            "FP End Index",
        ];
        for name in ["2DBR BU Faces", "2DBR BD Faces"] {
            file.datasets.push(table(name, &columns, &edges));
        }
    }
    // The free-flow curve, then two of fixed tailwater, 100 and 106 ft.
    let curves = [
        [0.0, 98.6, 3000.0, 112.0],
        [0.0, 100.0, 3000.0, 113.0],
        [0.0, 106.0, 3000.0, 116.0],
    ];
    for (node, one) in (1..).zip(placed) {
        let family = format!("{ROOT}/Property Tables/Mesh, {}", one.name);
        let attrs = vec![attr_i32("IB Curve Number", node), attr_i32("SSN ID", node)];
        file.group_attrs.push((family.clone(), attrs));
        let info = [0, 2, 2, 2, 4, 2];
        file.datasets.extend([
            i32_dataset(&format!("{family}/Info"), &[3, 2], &info, Vec::new()),
            f32_dataset(
                &format!("{family}/Values"),
                &[6, 2],
                curves.as_flattened(),
                Vec::new(),
            ),
        ]);
    }

    if written == Written::Hecras641 {
        file.datasets.retain(|d| !d.name.contains("/2DBR "));
        // The shared channel fixture groups vertical faces first. Clipping a section needs
        // the physical cells' faces in ring order (left, bottom, right, top).
        let ring = file
            .datasets
            .iter_mut()
            .find(|d| d.name.ends_with("/Cells Face and Orientation Values"))
            .unwrap();
        for cell in ring
            .data
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .take(LONG * WIDE)
        {
            cell.as_chunks_mut::<8>().0.swap(1, 2);
        }
    }
    let release = match written {
        Written::Hecras641 => "HEC-RAS 6.4.1 June 2023",
        Written::Hecras66 => "HEC-RAS 6.6 September 2024",
        Written::Hecras70 => "HEC-RAS 7.0.2 October 2026",
    };
    file.attrs.retain(|attr| attr.name != "File Version");
    file.attrs.push(attr_str("File Version", release));
    edit(&mut file);
    let hdf = write_plan(dir, &file);
    let mut record = String::new();
    for one in placed {
        let length = one.ends[0] - one.ends[1];
        let lengths = format!("       2\r\n       0{length:>8}\r\n").repeat(4);
        let of = |cell: fn(usize, usize) -> i32, column: usize| -> Vec<i32> {
            one.rows.iter().map(|&row| cell(column, row)).collect()
        };
        let mut chain = vec![point(one.column, one.rows[0] + 1)];
        chain.extend(of(point, one.column));
        // Stations count from the first face point.
        let stations: Vec<i32> = (0..=one.rows.len()).map(|i| 100 * i as i32).collect();
        record += &format!(
            "{:<64}{:<16}\r\n       1\r\n\
             Mesh Connectivity - Faces, FacePoints, Cells US, Cells DS\r\n{}{}{}{}\
             Connectivity Stationing Maps - Face Stationing, XSUS Stationing\r\n{}{lengths}",
            "Conn  32",
            one.name,
            sidecar_list(&of(across, one.column)),
            sidecar_list(&chain),
            sidecar_list(&of(cell, one.column - 1)),
            sidecar_list(&of(cell, one.column)),
            sidecar_list(&stations),
        );
    }
    for (name, more) in [("Channel.b01", ""), ("Channel.x01", record.as_str())] {
        let path = dir.join(name);
        let old = std::fs::read_to_string(&path).unwrap();
        let (_, rest) = old.split_once("\r\n").unwrap();
        std::fs::write(&path, format!("{release}\r\n{rest}{more}")).unwrap();
    }
    hdf
}

struct Ended {
    code: Option<i32>,
    report: Value,
    stderr: String,
}

fn solve(plan: &Path, out: &Path, more: &[&str]) -> Ended {
    let args = ["solve", text(plan), "--out", text(out), "--solver", "faer"];
    let done = common::cli().args(args).args(more).output().unwrap();
    let reports = serde_json::Deserializer::from_slice(&done.stdout);
    Ended {
        code: done.status.code(),
        report: reports
            .into_iter()
            .last()
            .and_then(Result::ok)
            .unwrap_or_default(),
        stderr: String::from_utf8(done.stderr).unwrap(),
    }
}

/// The saved rows of the bridge: `Structure Variables` and the stages of the two sections.
struct Saved {
    variables: Vec<[f32; 6]>,
    upstream: Vec<[f32; 2]>,
    downstream: Vec<[f32; 2]>,
}

fn saved(out: &Path) -> Saved {
    let h = H5::open(out).unwrap();
    let group = format!(
        "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Bridges/\
         Mesh {NAME}"
    );
    let read = |name: &str| h.f32_array(&format!("{group}/{name}")).unwrap().1;
    Saved {
        variables: read("Structure Variables").as_chunks::<6>().0.to_vec(),
        upstream: read("Cell WS US").as_chunks::<2>().0.to_vec(),
        downstream: read("Cell WS DS").as_chunks::<2>().0.to_vec(),
    }
}

/// The volume-weighted stage of a section whose cells it crosses over equal lengths.
fn average(cells: [i32; 2], stages: [f32; 2]) -> f64 {
    let bed = |cell: i32| 100.0 - 0.3 * (cell as usize % LONG) as f64;
    let weights = [0, 1].map(|k| (f64::from(stages[k]) - bed(cells[k])).max(0.0));
    let total: f64 = weights.iter().sum();
    (0..2)
        .map(|k| weights[k] * f64::from(stages[k]))
        .sum::<f64>()
        / total
}

const UPSTREAM: [i32; 2] = [(3 + LONG) as i32, 3];
const DOWNSTREAM: [i32; 2] = [(6 + LONG) as i32, 6];
/// The first cell of the second row, upstream of the deck, on both sides.
const SHARED: i32 = 4;

fn bridge_with_lines(dir: &Path, written: Written, lines: &[(&str, f32, f32)]) -> PathBuf {
    let bridge = Placed {
        name: NAME,
        column: COLUMN,
        upstream: UPSTREAM,
        downstream: DOWNSTREAM,
        ends: [200.0, 0.0],
        rows: &[1, 0],
    };
    bridges_with(dir, written, &[bridge], |file| {
        channel::internal_lines(file, lines)
    })
}

fn matrix(plan: &Path, rules: &str, flags: &[&str]) -> Value {
    let run = common::cli()
        .args([
            "capabilities",
            text(plan),
            "--ruleset",
            rules,
            "--all-solvers",
        ])
        .args(flags)
        .output()
        .unwrap();
    serde_json::from_slice(&run.stdout)
        .unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&run.stderr)))
}

#[test]
fn bridges_and_internal_inflow_run_together_under_both_rules() {
    let scratch = Scratch::new("bridge-inflow");
    let line = channel::INTERNAL_LINE_KEY;
    for (rules, written) in [("6.6", Written::Hecras66), ("7.0", Written::Hecras70)] {
        let plan = bridge_with_lines(&scratch.path(rules), written, &[("Mid", 5.0, 200.0)]);
        let out = scratch.path(&format!("{rules}.hdf"));
        let done = solve(
            &plan,
            &out,
            &["--ruleset", rules, ALLOW[0], KEY, ALLOW[0], line],
        );
        assert!(
            matches!(done.code, Some(0 | 4)),
            "{} {}",
            done.report,
            done.stderr
        );
        assert!(saved(&out).variables.iter().any(|row| row[4] > 1.0));
        let h = H5::open(&out).unwrap();
        let root = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
        let (_, flow) = h
            .f32_array(&format!(
                "{root}/2D Flow Areas/Mesh/Boundary Conditions/Mid - Flow per Cell"
            ))
            .unwrap();
        assert_eq!(&flow[flow.len() - 2..], &[2.5, 2.5]);
        let report = matrix(&plan, rules, &["--qualified-only"]);
        let row = &report["solvers"][1];
        assert_eq!(row["solver"], "faer");
        assert_eq!(row["status"], "supported_with_opt_in", "{row}");
        assert_eq!(row["opt_in"]["verdict_with_keys"], "supported");
        let keys = row["opt_in_keys"].as_array().unwrap();
        assert_eq!(keys.len(), 2, "{row}");
        for key in [KEY, line] {
            assert!(keys.iter().any(|k| k == key), "{row}");
            assert!(
                done.report["unqualified_features_used"]
                    .to_string()
                    .contains(key)
            );
        }
        assert_eq!(row["opt_in"]["keys"], row["opt_in_keys"]);
        // Host-managed area steps carry the bridge drag and the internal sources.
        // The device need not be installed for this plan-form check.
        let gpu = report["solvers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["solver"] == "gpu-amg-vram")
            .unwrap();
        assert_eq!(gpu["status"], "supported_with_opt_in", "{gpu}");
        assert!(
            gpu["opt_in_keys"]
                .as_array()
                .unwrap()
                .iter()
                .any(|k| k == "solver.gpu_dw_vram")
        );
        let normal = matrix(&plan, rules, &[]);
        let row = &normal["solvers"][1];
        assert_eq!(row["status"], "supported_with_opt_in", "{row}");
        assert_eq!(row["opt_in_keys"], serde_json::json!([KEY]));
        let with_bridge = matrix(&plan, rules, &ALLOW);
        let row = &with_bridge["solvers"][1];
        assert_eq!(row["status"], "supported", "{row}");
        assert!(row["warnings"].to_string().contains(line));
    }
}

#[test]
fn every_bad_internal_line_survives_direct_and_warning_admission() {
    let scratch = Scratch::new("bridge-line-refusals");
    let plan = bridge_with_lines(
        &scratch.path("lines"),
        Written::Hecras70,
        &[
            ("Withdraw", -1.0, 200.0),
            ("Short", 5.0, 400.0),
            ("Invalid", 5.0, 50.0),
        ],
    );
    let out = scratch.path("refused.hdf");
    let line = channel::INTERNAL_LINE_KEY;
    let both = [ALLOW[0], KEY, ALLOW[0], line];
    let mut expected = None;
    // Neither a direct rejection nor the warning trial should depend on opt-in hints.
    for flags in [
        &both[..],
        &[
            ALLOW[0],
            KEY,
            ALLOW[0],
            line,
            "--qualified-only",
            "--no-opt-in-hints",
        ],
        &[ALLOW[0], KEY, "--no-opt-in-hints"],
        &ALLOW,
        &[],
        &[ALLOW[0], line],
    ] {
        let done = solve(&plan, &out, flags);
        assert_eq!(done.code, Some(3), "{} {}", done.report, done.stderr);
        assert!(!out.exists());
        let refusals = done.report["refusals"].as_array().unwrap();
        assert_eq!(refusals.len(), 1, "{refusals:?}");
        assert_eq!(refusals[0]["key"], line);
        let detail = refusals[0]["detail"].as_str().unwrap();
        for part in [
            "Withdraw",
            "withdrawal",
            "Short",
            "cover 0.5",
            "Invalid",
            "invalid row 4",
            "invalid row 5",
        ] {
            assert!(detail.contains(part), "{detail}");
        }
        assert_eq!(expected.get_or_insert_with(|| detail.to_owned()), detail);
    }
    for flags in [&[][..], &both, &["--qualified-only"]] {
        let report = matrix(&plan, "7.0", flags);
        for row in report["solvers"].as_array().unwrap() {
            assert_eq!(row["status"], "refused", "{row}");
            assert_eq!(row["reason_key"], line, "{row}");
            assert_eq!(
                row["refusals"][0]["detail"],
                expected.as_deref().unwrap(),
                "{row}"
            );
            assert_eq!(row["refusals"].as_array().unwrap().len(), 1, "{row}");
            assert!(!row.to_string().contains("this route was not built"));
        }
    }
}

#[test]
fn an_aligned_bridge_runs_under_the_66_rules_with_the_opt_in() {
    let scratch = Scratch::new("bridge-aligned");
    let plan = bridge(&scratch.path("66"), Written::Hecras66, UPSTREAM, DOWNSTREAM);
    let out = scratch.path("out.hdf");
    for args in [&["--ruleset", "6.6"][..], &[], &["--qualified-only"]] {
        let refused = solve(&plan, &out, args);
        assert_eq!(refused.code, Some(3), "{}", refused.stderr);
        assert!(
            refused.report.to_string().contains(KEY),
            "{}",
            refused.report
        );
        assert!(!out.exists());
    }

    // With and without naming the rules, which are those of the file.
    for (name, rules) in [("named", &["--ruleset", "6.6"][..]), ("file", &[])] {
        let out = scratch.path(name).with_extension("hdf");
        let ended = solve(&plan, &out, &[&ALLOW[..], rules].concat());
        assert!(
            matches!(ended.code, Some(0 | 4)),
            "{} {}",
            ended.report,
            ended.stderr
        );
        assert!(!ended.stderr.contains("deriving"), "{}", ended.stderr);
        let used = &ended.report["unqualified_features_used"];
        assert!(used.to_string().contains(KEY), "{}", ended.report);
        let rows = saved(&out);
        let drag = rows.variables.iter().map(|v| v[4]).fold(0.0, f32::max);
        assert!(drag > 1.5, "the bridge never engaged: drag {drag}");
        // The lookup returns a single-precision target, but the error retains the low bits
        // of the measured headwater. Rounding both operands would put every error on this grid.
        assert!(
            rows.variables
                .iter()
                .any(|v| v[4] > 1.0 && (v[5] * 131_072.0).fract() != 0.0)
        );
        for (k, row) in rows.variables.iter().enumerate().skip(1) {
            let [up, down] = [
                average(UPSTREAM, rows.upstream[k]),
                average(DOWNSTREAM, rows.downstream[k]),
            ];
            assert!(
                (up.max(down) - f64::from(row[1])).abs() < 1e-3,
                "row {k}: {row:?}"
            );
            assert!(
                (up.min(down) - f64::from(row[2])).abs() < 1e-3,
                "row {k}: {row:?}"
            );
        }
    }
}

#[test]
fn a_shared_cell_enters_both_stages_under_the_66_rules() {
    let scratch = Scratch::new("bridge-shared-66");
    let (upstream, downstream) = ([UPSTREAM[0], SHARED], [DOWNSTREAM[0], SHARED]);
    let plan = bridge(&scratch.path("66"), Written::Hecras66, upstream, downstream);
    let out = scratch.path("out.hdf");
    // Only the key runs it: without one the plan stops, and names the bridge and the cell.
    let note = format!("{NAME}: cells on both the upstream and the downstream side: {SHARED}");
    let stopped = solve(&plan, &out, &["--ruleset", "6.6"]);
    assert_eq!(stopped.code, Some(3), "{}", stopped.stderr);
    let report = stopped.report.to_string();
    assert!(
        report.contains(&note) || stopped.stderr.contains(&note),
        "{report}"
    );
    assert!(!out.exists());
    let ended = solve(&plan, &out, &[&ALLOW[..], &["--ruleset", "6.6"]].concat());
    assert!(
        matches!(ended.code, Some(0 | 4)),
        "{} {}",
        ended.report,
        ended.stderr
    );
    // The run says so, with the bridge and the cell named.
    assert!(ended.stderr.contains(&note), "{}", ended.stderr);
    let rows = saved(&out);
    let mut apart = 0.0_f64;
    for (k, row) in rows.variables.iter().enumerate().skip(1) {
        assert_eq!(rows.upstream[k][1], rows.downstream[k][1], "row {k}");
        let [up, down] = [
            average(upstream, rows.upstream[k]),
            average(downstream, rows.downstream[k]),
        ];
        assert!(
            (up.max(down) - f64::from(row[1])).abs() < 1e-3,
            "row {k}: {row:?}"
        );
        assert!(
            (up.min(down) - f64::from(row[2])).abs() < 1e-3,
            "row {k}: {row:?}"
        );
        // Without the shared cell each side is its other cell alone.
        apart = apart.max((f64::from(rows.downstream[k][0]) - down).abs());
    }
    assert!(apart > 0.05, "the shared cell made no difference: {apart}");
}

#[test]
fn a_shared_cell_is_refused_under_the_70_rules() {
    let scratch = Scratch::new("bridge-shared-70");
    let out = scratch.path("out.hdf");
    for (name, written) in [("66", Written::Hecras66), ("70", Written::Hecras70)] {
        let shared = [UPSTREAM[0], SHARED];
        let plan = bridge(
            &scratch.path(name),
            written,
            shared,
            [DOWNSTREAM[0], SHARED],
        );
        let ended = solve(&plan, &out, &[&ALLOW[..], &["--ruleset", "7.0"]].concat());
        assert_eq!(ended.code, Some(3), "{name}: {}", ended.stderr);
        let report = ended.report.to_string();
        let why = format!("{NAME}: cells on both the upstream and the downstream side: {SHARED}");
        assert!(report.contains(&why), "{name}: {report}");
        assert!(!out.exists(), "{name}");
        // The aligned bridge of the same file runs.
        let dir = scratch.path(&format!("{name}-aligned"));
        let plan = bridge(&dir, written, UPSTREAM, DOWNSTREAM);
        let out = dir.join("out.hdf");
        let ended = solve(&plan, &out, &[&ALLOW[..], &["--ruleset", "7.0"]].concat());
        assert!(
            matches!(ended.code, Some(0 | 4)),
            "{name}: {report} {}",
            ended.stderr
        );
    }
}

/// The two releases store different `2DBR Faces`, so each rule set derives its own from the
/// file of the other, and a plan gives one result whichever release wrote it.
#[test]
fn the_footprint_is_that_of_the_rules_not_of_the_file() {
    let scratch = Scratch::new("bridge-footprint");
    let plans = [("66", Written::Hecras66), ("70", Written::Hecras70)]
        .map(|(name, by)| bridge(&scratch.path(name), by, UPSTREAM, DOWNSTREAM));
    let run = |plan: &Path, rules: &str, name: &str| {
        let out = scratch.path(name);
        let ended = solve(plan, &out, &[&ALLOW[..], &["--ruleset", rules]].concat());
        assert!(
            matches!(ended.code, Some(0 | 4)),
            "{name}: {} {}",
            ended.report,
            ended.stderr
        );
        (
            saved(&out).variables,
            ended.stderr.contains("deriving the footprint faces"),
        )
    };
    for (rules, own) in [("6.6", 0), ("7.0", 1)] {
        let [a, b] = [0, 1].map(|k| run(&plans[k], rules, &format!("{rules}-{k}.hdf")));
        assert_eq!(a.0, b.0, "{rules}");
        assert_eq!([a.1, b.1], [own != 0, own != 1], "{rules}");
    }
}

/// Every bridge that fails is in the message, not only the first one.
#[test]
fn every_bridge_with_a_shared_cell_is_named_under_the_70_rules() {
    let scratch = Scratch::new("bridge-several");
    let row = LONG as i32;
    let at = |name: &'static str, column: usize, shared: bool| {
        let c = column as i32;
        Placed {
            name,
            column,
            upstream: [c - 2 + row, if shared { c - 1 } else { c - 2 }],
            downstream: [c + 1 + row, if shared { c - 1 } else { c + 1 }],
            ends: [200.0, 0.0],
            rows: &[1, 0],
        }
    };
    let placed = [
        at("First", 2, true),
        at("Sound", 5, false),
        Placed {
            upstream: [17, 7],
            downstream: [7, 17],
            ..at("Last", 8, true)
        },
    ];
    let out = scratch.path("out.hdf");
    for (name, written) in [("66", Written::Hecras66), ("70", Written::Hecras70)] {
        let plan = bridges(&scratch.path(name), written, &placed);
        let ended = solve(&plan, &out, &[&ALLOW[..], &["--ruleset", "7.0"]].concat());
        assert_eq!(ended.code, Some(3), "{name}: {}", ended.stderr);
        let report = ended.report.to_string();
        for part in [
            "2 of 3 2D bridges cannot run",
            "First: cells on both the upstream and the downstream side: 1",
            "Last: cells on both the upstream and the downstream side: 7, 17",
        ] {
            assert!(report.contains(part), "{name}: {part}: {report}");
        }
        assert!(!report.contains("Sound: "), "{name}: {report}");
        assert!(!out.exists(), "{name}");
    }
}

/// The centerline may be longer than the one face it lies on, as in HEC-RAS 6.4.1, 6.6 and 7.0.2.
#[test]
fn a_bridge_on_a_single_face_runs_under_both_rules() {
    let scratch = Scratch::new("bridge-single-face");
    let one = Placed {
        name: NAME,
        column: COLUMN,
        upstream: UPSTREAM,
        downstream: DOWNSTREAM,
        // 40 ft past the face, which runs from 200 to 100 ft.
        ends: [200.0, 60.0],
        rows: &[1],
    };
    for (name, written) in [("66", Written::Hecras66), ("641", Written::Hecras641)] {
        let plan = bridges(&scratch.path(name), written, std::slice::from_ref(&one));
        for rules in ["6.6", "7.0"] {
            let derived = written == Written::Hecras641 || rules == "7.0";
            let out = scratch.path(&format!("out-{name}-{rules}.hdf"));
            let ended = solve(&plan, &out, &[&ALLOW[..], &["--ruleset", rules]].concat());
            assert!(
                matches!(ended.code, Some(0 | 4)),
                "{rules}: {} {}",
                ended.report,
                ended.stderr
            );
            assert_eq!(ended.stderr.contains("deriving"), derived, "{rules}");
            let flow = saved(&out)
                .variables
                .iter()
                .map(|v| v[0])
                .fold(0.0, f32::max);
            assert!(flow > 100.0, "{rules}: {flow} cfs");
        }
    }
}

#[test]
fn a_bad_sidecar_reports_every_failing_derivation() {
    let scratch = Scratch::new("bridge-bad-sidecars");
    let at = |name, column| Placed {
        name,
        column,
        upstream: UPSTREAM,
        downstream: DOWNSTREAM,
        ends: [200.0, 0.0],
        rows: &[1, 0],
    };
    let placed = [at("One", 2), at("Two", 5), at("Three", 8)];
    let dir = scratch.path("641");
    let plan = bridges(&dir, Written::Hecras641, &placed);
    let path = dir.join("Channel.x01");
    let sidecar = std::fs::read_to_string(&path).unwrap();
    let bad = sidecar
        .replacen("Connectivity Stationing Maps", "Missing Maps", 1)
        .replace("Three", "Other");
    std::fs::write(path, bad).unwrap();
    for rules in ["7.0", "6.6"] {
        let out = dir.join("out.hdf");
        let ended = solve(&plan, &out, &[&ALLOW[..], &["--ruleset", rules]].concat());
        let report = ended.report.to_string();
        assert_eq!(ended.code, Some(3), "{rules}: {report}");
        for part in [
            "2 of 3 2D bridges cannot run",
            "One:",
            "invalid Connectivity Stationing Maps",
            "Three: invalid mode-32 centerline",
        ] {
            assert!(report.contains(part), "{rules}: {part}: {report}");
        }
        assert!(!report.contains("Two: "), "{rules}: {report}");
        assert!(!out.exists());
    }
}

#[test]
fn overlapping_footprints_name_both_owners() {
    let scratch = Scratch::new("bridge-overlap");
    let at = |name| Placed {
        name,
        column: COLUMN,
        upstream: UPSTREAM,
        downstream: DOWNSTREAM,
        ends: [200.0, 0.0],
        rows: &[1, 0],
    };
    let plan = bridges(
        &scratch.path("66"),
        Written::Hecras66,
        &[at("West"), at("East")],
    );
    let out = scratch.path("out.hdf");
    let ended = solve(&plan, &out, &ALLOW);
    let report = ended.report.to_string();
    assert_eq!(ended.code, Some(3), "{report}");
    for part in [
        "2 of 2 2D bridges cannot run",
        "West: bridge face",
        "East: bridge face",
    ] {
        assert!(report.contains(part), "{part}: {report}");
    }
    assert!(!out.exists());
}

#[test]
fn bad_rating_tables_do_not_mask_a_layout_failure() {
    let scratch = Scratch::new("bridge-bad-ratings");
    let at = |name, column| Placed {
        name,
        column,
        upstream: UPSTREAM,
        downstream: DOWNSTREAM,
        ends: [200.0, 0.0],
        rows: &[1, 0],
    };
    let placed = [
        at("One", 2),
        Placed {
            downstream: UPSTREAM,
            ..at("Two", 5)
        },
        at("Three", 8),
    ];
    let plan = bridges_with(&scratch.path("70"), Written::Hecras70, &placed, |file| {
        for dataset in &mut file.datasets {
            if dataset.name.ends_with("Mesh, One/Info")
                || dataset.name.ends_with("Mesh, Three/Info")
            {
                dataset.data.fill(0);
            }
        }
    });
    let out = scratch.path("out.hdf");
    let ended = solve(&plan, &out, &ALLOW);
    let report = ended.report.to_string();
    assert_eq!(ended.code, Some(3), "{report}");
    for part in [
        "3 of 3 2D bridges cannot run",
        "One:",
        "Two: cells on both",
        "Three:",
    ] {
        assert!(report.contains(part), "{part}: {report}");
    }
    assert!(!out.exists());
}

#[test]
fn a_malformed_sample_table_names_every_affected_bridge() {
    let scratch = Scratch::new("bridge-bad-sample-table");
    let at = |name, column| Placed {
        name,
        column,
        upstream: UPSTREAM,
        downstream: DOWNSTREAM,
        ends: [200.0, 0.0],
        rows: &[1, 0],
    };
    let placed = [at("One", 2), at("Two", 5)];
    let plan = bridges_with(&scratch.path("70"), Written::Hecras70, &placed, |file| {
        let samples = file
            .datasets
            .iter_mut()
            .find(|d| d.name.ends_with("/2DBR US Cells"))
            .unwrap();
        *samples = table("2DBR US Cells", &["Structure ID"], &[vec![Field::Int(0)]]);
    });
    let out = scratch.path("out.hdf");
    let ended = solve(&plan, &out, &ALLOW);
    let report = ended.report.to_string();
    assert_eq!(ended.code, Some(3), "{report}");
    for part in [
        "2 of 2 2D bridges cannot run",
        "One:",
        "Two:",
        "Station Start",
    ] {
        assert!(report.contains(part), "{part}: {report}");
    }
    assert!(!out.exists());
}

#[test]
fn chord_exceptions_are_66_only_and_refusals_name_every_bad_cell() {
    let scratch = Scratch::new("bridge-chords");
    let make = |name: &str, chords: [[f32; 2]; 4]| {
        let one = Placed {
            name: NAME,
            column: COLUMN,
            upstream: UPSTREAM,
            downstream: DOWNSTREAM,
            ends: [200.0, 0.0],
            rows: &[1, 0],
        };
        bridges_with(&scratch.path(name), Written::Hecras66, &[one], |file| {
            let deck = file
                .datasets
                .iter_mut()
                .find(|d| d.name.ends_with("/2DBR Cells"))
                .unwrap();
            for (row, [low, high]) in deck.data.as_chunks_mut::<20>().0.iter_mut().zip(chords) {
                row[12..16].copy_from_slice(&high.to_le_bytes());
                row[16..20].copy_from_slice(&low.to_le_bytes());
            }
        })
    };
    let normal = [120.0, 130.0];
    let control = make("normal", [normal; 4]);
    let unusual = make(
        "unusual",
        [[f32::NAN, 130.0], normal, [131.0, 130.0], normal],
    );
    let corrupt = make(
        "corrupt",
        [
            [f32::INFINITY, 130.0],
            [f32::NEG_INFINITY, 130.0],
            [120.0, f32::NAN],
            [120.0, f32::INFINITY],
        ],
    );
    let run = |plan: &Path, name: &str| {
        let out = scratch.path(name);
        let done = solve(plan, &out, &[&ALLOW[..], &["--ruleset", "6.6"]].concat());
        assert!(
            matches!(done.code, Some(0 | 4)),
            "{} {}",
            done.report,
            done.stderr
        );
        saved(&out).variables
    };
    assert_eq!(run(&control, "normal.hdf"), run(&unusual, "unusual.hdf"));
    for (plan, rules, bad) in [
        (&unusual, "7.0", &[14, 15][..]),
        (&corrupt, "6.6", &[14, 4, 15, 5][..]),
        (&corrupt, "7.0", &[14, 4, 15, 5][..]),
    ] {
        let out = scratch.path("refused.hdf");
        let done = solve(plan, &out, &[&ALLOW[..], &["--ruleset", rules]].concat());
        let report = done.report.to_string();
        assert_eq!(done.code, Some(3), "{report}");
        assert!(
            report.contains("Crossing: invalid chord elevations"),
            "{report}"
        );
        for cell in bad {
            assert!(report.contains(&format!("cell {cell} (")), "{report}");
        }
        assert!(!out.exists());
    }
}

/// The authored line ends midway along a horizontal face. The snapped chain turns around
/// the upstream cell's corner, but only the vertical face is in the stored footprint.
fn terminal_turn(dir: &Path, leading: bool) -> PathBuf {
    let row = usize::from(!leading);
    let one = Placed {
        name: NAME,
        column: COLUMN,
        upstream: UPSTREAM,
        downstream: DOWNSTREAM,
        ends: if leading {
            [100.0, 0.0]
        } else {
            [200.0, 100.0]
        },
        rows: &[row],
    };
    let plan = bridges_with(dir, Written::Hecras66, &[one], |file| {
        let line = file
            .datasets
            .iter_mut()
            .find(|d| d.name.ends_with("/Centerline Points"))
            .unwrap();
        let i = if leading { 0 } else { 16 };
        line.data[i..i + 8].copy_from_slice(&450.0_f64.to_le_bytes());
    });
    let path = dir.join("Channel.x01");
    let text = std::fs::read_to_string(&path).unwrap();
    let (header, rest) = text.split_once("Cells DS\r\n").unwrap();
    let (_, lengths) = rest.split_once("XSUS Stationing\r\n").unwrap();
    let mut lists = [
        vec![across(COLUMN, row), along(COLUMN - 1)],
        vec![
            point(COLUMN, 2 * row),
            point(COLUMN, 1),
            point(COLUMN - 1, 1),
        ],
        vec![cell(COLUMN - 1, row); 2],
        vec![cell(COLUMN, row), cell(COLUMN - 1, 1 - row)],
    ];
    if leading {
        for list in &mut lists {
            list.reverse();
        }
    }
    let connectivity: String = lists.iter().map(|values| sidecar_list(values)).collect();
    let (_, lengths) = lengths.split_once(&sidecar_list(&[0, 100])).unwrap();
    let stations = sidecar_list(&[0, 100, 200]);
    std::fs::write(path, format!(
        "{header}Cells DS\r\n{connectivity}Connectivity Stationing Maps - Face Stationing, XSUS Stationing\r\n{stations}{lengths}"
    )).unwrap();
    plan
}

#[test]
fn a_66_terminal_turn_keeps_both_reporting_faces_and_requires_an_attached_chain() {
    let scratch = Scratch::new("bridge-terminal-turn");
    for leading in [false, true] {
        let dir = scratch.path(if leading { "leading" } else { "trailing" });
        let plan = terminal_turn(&dir, leading);
        let out = dir.join("ok.hdf");
        let done = solve(&plan, &out, &[&ALLOW[..], &["--ruleset", "6.6"]].concat());
        assert!(
            matches!(done.code, Some(0 | 4)),
            "{} {}",
            done.report,
            done.stderr
        );
        let h = H5::open(&out).unwrap();
        let group = format!(
            "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Bridges/Mesh {NAME}"
        );
        let path = format!("{group}/Face Flow");
        let (shape, data) = h.f32_array(&path).unwrap();
        assert_eq!(shape[1], 2);
        assert!(data.iter().all(|&v| v == 0.0));
        let mut expected = [across(COLUMN, usize::from(!leading)), along(COLUMN - 1)];
        if leading {
            expected.reverse();
        }
        assert_eq!(
            h.attrs(&path).unwrap()["Faces"],
            fast_unsteady_bundle::hdf::Value::Ints(expected.map(i64::from).to_vec())
        );
        let refused = |rules: &str, reason: &str| {
            let out = dir.join("bad.hdf");
            let done = solve(&plan, &out, &[&ALLOW[..], &["--ruleset", rules]].concat());
            let report = done.report.to_string();
            assert_eq!(done.code, Some(3), "{report}");
            assert!(report.contains(reason), "{report}");
            assert!(!out.exists());
        };
        refused("7.0", "outside the 2DBR Faces footprint");
        if leading {
            continue;
        }
        let path = dir.join("Channel.x01");
        let text = std::fs::read_to_string(&path).unwrap();
        let bad_stations =
            text.replace(&sidecar_list(&[0, 100, 200]), &sidecar_list(&[0, 100, 210]));
        std::fs::write(&path, bad_stations).unwrap();
        refused("6.6", "along the centerline faces");
        let faces = sidecar_list(&[across(COLUMN, 1), along(COLUMN - 1)]);
        for (replacement, reason) in [
            (
                sidecar_list(&[across(COLUMN, 1), along(0)]),
                "does not match Faces FacePoint Indexes",
            ),
            (
                sidecar_list(&[across(COLUMN, 0), along(0)]),
                "outside the 2DBR Faces footprint",
            ),
            (
                sidecar_list(&[across(COLUMN, 1)]),
                "invalid mode-32 centerline",
            ),
        ] {
            let bad = text.replacen(&faces, &replacement, 1);
            assert_ne!(bad, text);
            std::fs::write(&path, bad).unwrap();
            refused("6.6", reason);
        }
    }
}

#[test]
fn mixed_66_sidecar_routes_the_bridge_and_weir_in_either_order() {
    let scratch = Scratch::new("mixed-bridge-weir");
    let dir = scratch.path("mixed");
    let one = Placed {
        name: NAME,
        column: COLUMN,
        upstream: UPSTREAM,
        downstream: DOWNSTREAM,
        ends: [200.0, 0.0],
        rows: &[1, 0],
    };
    let plan = bridges_with(&dir, Written::Hecras66, &[one], |file| {
        channel::internal_line(file);
        file.group_attrs
            .iter_mut()
            .find(|(path, _)| path == channel::PARAMETERS)
            .unwrap()
            .1
            .extend([
                attr_f32("1D-2D Weir Flow Submergence Decay Exponent", 1.0),
                attr_f32("1D-2D Flow Tolerance", 1.0),
                attr_i32("1D-2D Maximum Iterations", 0),
            ]);
        let (columns, crossing): (Vec<_>, Vec<_>) = attributes(NAME, 1).into_iter().unzip();
        let weir = attributes("Spill", 2)
            .into_iter()
            .map(|(column, value)| match column {
                "Mode" => Field::Text("Weir/Gate/Culverts"),
                _ => value,
            })
            .collect();
        let rows = file
            .datasets
            .iter_mut()
            .find(|d| d.name == format!("{ROOT}/Attributes"))
            .unwrap();
        *rows = table("Attributes", &columns, &[crossing, weir]);
    });
    let path = dir.join("Channel.x01");
    let original = std::fs::read_to_string(&path).unwrap();
    let (prefix, record) = original.split_at(original.find("Conn  32").unwrap());
    let bridge = format!("{record}Section - XS Manning's/Roughness Data\r\n");
    // Cross the two rows at column 8. Both sides follow the same three points.
    let weir = "\
Conn   6                                                        Spill
       F     2.6     .98       F                       F       F       F       F
     2.6       2       T       4               F       0       F     .02       F       F       F       F                      10               F       T       1
       T       1       F       0       F       F       F       0       0       F       3       3       F
      30       0      19     100       8     200
      17       7
      30       0      19     100       8     200
      18       8
       0     101     200     101
 3.4E+38
Section - Gate Data
";
    let flags = |rules| {
        [
            ALLOW[0],
            ALLOW[1],
            ALLOW[0],
            "geometry.same_mesh_experimental",
            "--ruleset",
            rules,
        ]
    };
    for (tag, first, second) in [
        ("bridge", bridge.as_str(), weir),
        ("weir", weir, bridge.as_str()),
    ] {
        let section = format!(
            "{prefix}Section - Storage Area Connection Data\n{first}{second}Section - Pump Station Data\n"
        );
        std::fs::write(&path, &section).unwrap();
        if tag == "bridge" {
            let report = matrix(&plan, "6.6", &["--qualified-only"]);
            let row = &report["solvers"][1];
            assert_eq!(row["status"], "supported_with_opt_in", "{row}");
            assert_eq!(row["opt_in"]["verdict_with_keys"], "supported", "{row}");
            let keys = row["opt_in"]["keys"].as_array().unwrap();
            for key in [
                KEY,
                channel::INTERNAL_LINE_KEY,
                "geometry.same_mesh_experimental",
            ] {
                assert!(keys.iter().any(|k| k == key), "{row}");
            }
            let gpu = report["solvers"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["solver"] == "gpu-amg-vram")
                .unwrap();
            assert_eq!(gpu["status"], "refused", "{gpu}");
            assert!(
                gpu.to_string()
                    .contains("same-mesh connection with host-managed area steps"),
                "{gpu}"
            );
        }
        for rules in ["6.6", "7.0"] {
            let out = dir.join(format!("{tag}-{rules}.hdf"));
            let done = solve(&plan, &out, &flags(rules));
            assert!(
                matches!(done.code, Some(0 | 4)),
                "{} {}",
                done.report,
                done.stderr
            );
            assert!(!saved(&out).variables.is_empty());
            let root = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
            assert!(
                H5::open(&out)
                    .unwrap()
                    .exists(&format!(
                        "{root}/2D Flow Areas/Mesh/2D Hyd Conn/Spill/Structure Variables"
                    ))
                    .unwrap()
            );
        }
        std::fs::write(&path, section.replace("Conn   6", "Conn  17")).unwrap();
        let out = dir.join("bad.hdf");
        let done = solve(&plan, &out, &flags("6.6"));
        assert_eq!(done.code, Some(3));
        assert!(
            done.report
                .to_string()
                .contains("Spill: unsupported Conn type 17"),
            "{}",
            done.report
        );
        assert!(!out.exists());
    }
}
