//! The project DSS file of a solve (docs/dss-output.md).
//!
//! The synthetic channel runs everywhere. `FAST_UNSTEADY_DSS_NATIVE_CASES` lists HEC-RAS 7.0.2
//! results for the comparisons with native files, separated by the platform's path-list
//! separator: each is the results HDF of a native run (which the solve also takes as its plan),
//! with its `.b##` and `.x##` sidecars and the DSS file that run wrote in the same folder.
//! `FAST_UNSTEADY_DSS_READ_ONLY_CASES` lists more of them that are only read, not solved.

#![cfg(all(feature = "dss", feature = "faer"))]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{ROWS, Scratch, plan, text, wave, write_plan};
use dss_core::TsValues;
use dss_core::dss7::write::{RtsInput, RtsValues, WriteOptions, create_dss7, write_rts};
use dss_core::dss7::{Dss7File, TsReadOptions};
use fast_unsteady_bundle::dss_request::from_sidecar;
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{attr_i32, compound_strings_dataset};
use fast_unsteady_h5::writer::File;
use fast_unsteady_results::dss_records::{DSS_MISSING, DssRecords, extract};
use fast_unsteady_results::{ResultsTree, time};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Output;

const BLOCK: &str =
    "Results/Unsteady/Output/Output Blocks/DSS Hydrograph Output/Unsteady Time Series";

fn run(args: &[&str]) -> (Option<i32>, Value, String) {
    let Output {
        status,
        stdout,
        stderr,
    } = common::cli().args(args).output().unwrap();
    // An ensemble prints the receipt of every storm before its own summary.
    let report = serde_json::Deserializer::from_slice(&stdout)
        .into_iter()
        .map_while(Result::ok)
        .last()
        .unwrap_or_default();
    (
        status.code(),
        report,
        String::from_utf8_lossy(&stderr).into_owned(),
    )
}

fn solve(plan: &Path, out: &Path, more: &[&str]) -> (Option<i32>, Value, String) {
    let mut args = vec!["solve", text(plan), "--out", text(out), "--solver", "faer"];
    args.extend(more);
    run(&args)
}

/// The channel plan with `Write DSS File = T` and the file `name`, rows `interval` apart.
fn channel_plan(dir: &Path, name: &str, interval: &str, rows: usize) -> PathBuf {
    let mut flow = wave(300.0);
    flow.truncate(rows);
    dss_plan(dir, &plan(&flow), name, interval)
}

fn dss_plan(dir: &Path, file: &File, name: &str, interval: &str) -> PathBuf {
    let hdf = write_plan(dir, file);
    let sidecar = dir.join("Channel.b01");
    let mut lines = std::fs::read_to_string(&sidecar).unwrap();
    lines = lines.replace(
        "Hydrograph Interval   = 5MIN",
        &format!("Hydrograph Interval   = {interval}"),
    );
    lines.push_str(&format!("  Write DSS File        =        T\r\n{name}\r\n"));
    std::fs::write(&sidecar, lines).unwrap();
    hdf
}

/// One stored series: start (HEC seconds), units and values.
#[derive(Debug, Clone, PartialEq)]
struct Series {
    start: i64,
    step: i64,
    units: String,
    kind: String,
    values: Vec<f32>,
}

/// The regular series of a DSS 7 file by pathname without the D part, padding removed.
fn read_dss(path: &Path) -> BTreeMap<String, Series> {
    let mut file = Dss7File::open(path).unwrap();
    let catalog = file.catalog().unwrap();
    let mut names: Vec<String> = catalog
        .catalog
        .live()
        // Other record types: the profiles of a 1D plan are paired data.
        .filter(|entry| (100..110).contains(&entry.record_type))
        .map(|entry| {
            let name = String::from_utf8_lossy(&entry.pathname).into_owned();
            let mut parts: Vec<&str> = name.split('/').collect();
            assert_eq!(parts.len(), 8, "{name}");
            parts[4] = "";
            parts.join("/")
        })
        .collect();
    names.sort();
    names.dedup();
    names
        .into_iter()
        .map(|name| {
            let read = file
                .read_ts(name.as_bytes(), &TsReadOptions::default())
                .unwrap();
            let all = match &read.ts.values {
                TsValues::F32(values) => values.clone(),
                other => panic!("{name}: {other:?}"),
            };
            let times = &read.ts.times;
            assert_eq!(read.ts.quality, None, "{name}");
            assert!(read.ts.time_zone.as_deref().unwrap_or_default().is_empty());
            // A series that is missing throughout keeps its padding.
            let held = |v: &f32| *v != DSS_MISSING;
            let first = all.iter().position(held).unwrap_or(0);
            let last = all.iter().rposition(held).unwrap_or(all.len() - 1);
            let series = Series {
                start: times[first],
                step: times.get(1).map_or(0, |t| t - times[0]),
                units: read.ts.units.clone(),
                kind: read.ts.data_type.clone(),
                values: all[first..=last].to_vec(),
            };
            (name, series)
        })
        .collect()
}

fn column(h5: &H5, path: &str, at: usize) -> Vec<f32> {
    let (shape, values) = h5.f32_array(&format!("{BLOCK}/{path}")).unwrap();
    let width = shape[1] as usize;
    values.iter().skip(at).step_by(width).copied().collect()
}

fn dss_entry(report: &Value) -> Option<&Value> {
    report["omitted_outputs"]["entries"]
        .as_array()?
        .iter()
        .find(|entry| entry["family"] == "dss_output")
}

/// 2020-01-01 00:00 in HEC seconds.
const START: i64 = 43_830 * 86_400;

#[test]
fn a_plan_that_asks_for_a_dss_file_gets_it_and_exits_zero() {
    let scratch = Scratch::new("dss-all");
    let hdf = channel_plan(&scratch.path("plan"), "Channel.dss", "5MIN", ROWS);
    let out = scratch.path("run.hdf");
    let (code, report, stderr) = solve(&hdf, &out, &[]);
    assert_eq!(code, Some(0), "{report}{stderr}");
    assert_eq!(report["exit_code"], 0);
    assert_eq!(report["omitted_outputs"]["entries"], json!([]));
    assert!(!scratch.path("run.hdf.omitted_outputs.json").exists());
    let dss = scratch.path("Channel.dss");
    assert_eq!(report["dss_output"]["verdict"], "written", "{report}");
    assert_eq!(report["dss_output"]["file"], json!(dss));
    assert_eq!(report["dss_output"]["records"], 7);
    assert_eq!(report["dss_output"]["updated_existing_file"], false);

    let found = read_dss(&dss);
    let names: Vec<&str> = found.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        [
            "/BCLINE/Mesh: In/FLOW//5Minute/CHANNEL/",
            "/BCLINE/Mesh: In/STAGE//5Minute/CHANNEL/",
            "/BCLINE/Mesh: Out/FLOW//5Minute/CHANNEL/",
            "/BCLINE/Mesh: Out/STAGE//5Minute/CHANNEL/",
            "/REFERENCE LINES/Mesh: Mid/FLOW//5Minute/CHANNEL/",
            "/REFERENCE LINES/Mesh: Mid/STAGE//5Minute/CHANNEL/",
            "/REFERENCE LINES/Mesh: Mid/VEL//5Minute/CHANNEL/",
        ]
    );
    let h5 = H5::open(&out).unwrap();
    let lines = "2D Flow Areas/Mesh/Boundary Conditions";
    let (shape, stages) = h5
        .f32_array(&format!("{BLOCK}/{lines}/Out - Stage per Face"))
        .unwrap();
    let faces = h5
        .attrs(&format!("{BLOCK}/{lines}/Out - Flow per Face"))
        .unwrap();
    let faces: Vec<usize> = match &faces["Faces"] {
        fast_unsteady_bundle::hdf::Value::Ints(ids) => ids.iter().map(|&i| i as usize).collect(),
        other => panic!("{other:?}"),
    };
    let (_, beds) = h5
        .f32_array("Geometry/2D Flow Areas/Mesh/Faces Minimum Elevation")
        .unwrap();
    let lowest = (0..faces.len())
        .reduce(|a, b| {
            if beds[faces[b]] < beds[faces[a]] {
                b
            } else {
                a
            }
        })
        .unwrap();
    let outlet: Vec<f32> = stages
        .chunks_exact(shape[1] as usize)
        .map(|row| row[lowest])
        .collect();
    for (name, units, values) in [
        (
            "BCLINE/Mesh: In/FLOW",
            "cfs",
            column(&h5, &format!("{lines}/In"), 1),
        ),
        (
            "BCLINE/Mesh: Out/FLOW",
            "cfs",
            column(&h5, &format!("{lines}/Out"), 1),
        ),
        ("BCLINE/Mesh: Out/STAGE", "ft", outlet),
        (
            "REFERENCE LINES/Mesh: Mid/FLOW",
            "cfs",
            column(&h5, "Reference Lines/Flow", 0),
        ),
        (
            "REFERENCE LINES/Mesh: Mid/STAGE",
            "ft",
            column(&h5, "Reference Lines/Water Surface", 0),
        ),
        (
            "REFERENCE LINES/Mesh: Mid/VEL",
            "ft/s",
            column(&h5, "Reference Lines/Velocity", 0),
        ),
    ] {
        let expected = Series {
            start: START,
            step: 300,
            units: units.to_owned(),
            kind: "INST-VAL".to_owned(),
            values,
        };
        assert_eq!(
            found[&format!("/{name}//5Minute/CHANNEL/")],
            expected,
            "{name}"
        );
        assert_eq!(expected.values.len(), ROWS);
    }
}

#[test]
fn capabilities_and_solve_agree_on_the_dss_file() {
    let scratch = Scratch::new("dss-agree");
    for (name, interval, more, written) in [
        ("Channel.dss", "5MIN", &[][..], true),
        ("Channel.dss", "5MIN", &["--no-dss"][..], false),
        ("Channel.dss", "8MIN", &[][..], false),
        ("Channel", "5MIN", &[][..], false),
    ] {
        let dir = scratch.path(&format!("{name}-{interval}-{}", more.len()));
        let hdf = channel_plan(&dir, name, interval, ROWS);
        let out = dir.join("run.hdf");
        let mut args = vec!["capabilities", text(&hdf)];
        args.extend(more);
        let (told, capabilities, _) = run(&args);
        let (code, report, stderr) = solve(&hdf, &out, more);
        let expected = if written { Some(0) } else { Some(4) };
        assert_eq!(
            (told, code),
            (expected, expected),
            "{name} {report}{stderr}"
        );
        assert_eq!(
            capabilities["omitted_outputs"], report["omitted_outputs"],
            "{name} {interval} {more:?}"
        );
        assert_eq!(dss_entry(&report).is_none(), written);
        assert_eq!(dir.join("Channel.dss").exists(), written);
        assert!(out.exists());
    }
}

/// HEC-RAS 7.0.2 has no record for a line it leaves out, so none is missing.
#[test]
fn a_line_that_is_left_out_for_its_node_index_has_no_records() {
    let scratch = Scratch::new("dss-node-index");
    let mut file = plan(&wave(300.0));
    file.datasets.push(compound_strings_dataset(
        "Geometry/GeomPreprocess/Node Info/Node Attributes",
        &[("Type", 16), ("Name", 16)],
        &[vec!["2D Area".to_owned(), "Mesh".to_owned()]],
    ));
    for (line, number) in [("BCLine: In", 1), ("BCLine: Out", 7)] {
        let found = file.datasets.iter_mut().find(|d| d.name.ends_with(line));
        found.unwrap().attrs.push(attr_i32("Node Index", number));
    }
    let hdf = dss_plan(&scratch.path("plan"), &file, "Channel.dss", "5MIN");
    for (name, more, lines) in [
        ("left-out", &[][..], 2),
        ("corrected", &["--correct-bc-node-index"][..], 4),
    ] {
        let dir = scratch.path(name);
        std::fs::create_dir(&dir).unwrap();
        let (code, report, stderr) = solve(&hdf, &dir.join("run.hdf"), more);
        assert_eq!(code, Some(0), "{report}{stderr}");
        let found = read_dss(&dir.join("Channel.dss"));
        let held = found.keys().filter(|name| name.starts_with("/BCLINE/"));
        assert_eq!(held.count(), lines, "{found:?}");
    }
}

/// A window of 15 minutes with rows every 10: HEC-RAS 7.0.2 ends its records at the last whole
/// interval.
#[test]
fn a_window_that_is_not_whole_intervals_ends_at_the_last_whole_one() {
    let scratch = Scratch::new("dss-window");
    let hdf = channel_plan(&scratch.path("plan"), "Channel.dss", "10MIN", 4);
    let (code, report, stderr) = solve(&hdf, &scratch.path("run.hdf"), &[]);
    assert_eq!(code, Some(0), "{report}{stderr}");
    let found = read_dss(&scratch.path("Channel.dss"));
    assert_eq!(found.len(), 7);
    for (name, series) in &found {
        assert!(name.ends_with("//10Minute/CHANNEL/"), "{name}");
        assert_eq!((series.start, series.values.len()), (START, 2), "{name}");
    }
}

#[test]
fn an_existing_file_keeps_its_other_records() {
    let scratch = Scratch::new("dss-existing");
    let hdf = channel_plan(&scratch.path("plan"), "Channel.dss", "5MIN", ROWS);
    let dss = scratch.path("Channel.dss");
    create_dss7(&dss).unwrap();
    let input = [1.0f32, 2.0, 3.0];
    // The project's own input, and an older and longer run of the same plan.
    let old = vec![9.0f32; 3 * ROWS];
    for (name, values) in [
        ("/RIVER/GAGE/FLOW//1Hour/OBS/", &input[..]),
        ("/BCLINE/Mesh: In/FLOW//5Minute/CHANNEL/", &old[..]),
    ] {
        let series = RtsInput::new(
            name.as_bytes(),
            START,
            RtsValues::F32(values),
            b"cfs",
            b"INST-VAL",
        );
        write_rts(&dss, &series, &WriteOptions::default()).unwrap();
    }
    let mut first = None;
    for name in ["a.hdf", "b.hdf"] {
        let (code, report, stderr) = solve(&hdf, &scratch.path(name), &[]);
        assert_eq!(code, Some(0), "{report}{stderr}");
        assert_eq!(report["dss_output"]["updated_existing_file"], true);
        let found = read_dss(&dss);
        assert_eq!(found.len(), 8);
        assert_eq!(found["/RIVER/GAGE/FLOW//1Hour/OBS/"].values, input);
        let flow = &found["/BCLINE/Mesh: In/FLOW//5Minute/CHANNEL/"];
        assert_eq!(flow.values.len(), ROWS, "values of the older run are gone");
        assert_eq!(*first.get_or_insert_with(|| found.clone()), found);
    }
    let left: Vec<_> = std::fs::read_dir(scratch.path(""))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".tmp"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
}

/// A file the writer cannot add to stays as it is; the results are kept and the run says why.
#[test]
fn a_file_that_is_no_dss_7_file_is_left_alone() {
    let scratch = Scratch::new("dss-foreign");
    let hdf = channel_plan(&scratch.path("plan"), "Channel.dss", "5MIN", ROWS);
    let dss = scratch.path("Channel.dss");
    let mut six = vec![0u8; 512];
    six[..4].copy_from_slice(b"ZDSS");
    six[16..20].copy_from_slice(b"6-VE");
    for (content, why) in [
        (&b"not a DSS file at all, but a note"[..], "not a DSS file"),
        (&six, "DSS"),
    ] {
        std::fs::write(&dss, content).unwrap();
        let out = scratch.path(&format!("{}.hdf", content.len()));
        let (code, report, stderr) = solve(&hdf, &out, &[]);
        assert_eq!(code, Some(4), "{report}{stderr}");
        assert!(out.exists());
        assert_eq!(std::fs::read(&dss).unwrap(), content);
        let entry = dss_entry(&report).expect("the omission is recorded");
        assert!(
            entry["detail"][1].as_str().unwrap().contains(why),
            "{entry}"
        );
        assert_eq!(report["dss_output"]["verdict"], "not_written");
        assert!(
            stderr.contains("omitted output dss_output/dss_file"),
            "{stderr}"
        );
        let record =
            std::fs::read(scratch.path(&format!("{}.hdf.omitted_outputs.json", content.len())));
        let record: Value = serde_json::from_slice(&record.unwrap()).unwrap();
        assert_eq!(record, report["omitted_outputs"]);
    }
}

#[test]
fn an_ensemble_reports_the_dss_file_it_does_not_write() {
    let scratch = Scratch::new("dss-ensemble");
    let hdf = channel_plan(&scratch.path("plan"), "Channel.dss", "5MIN", ROWS);
    let dir = scratch.path("storms");
    let (code, summary, stderr) = run(&[
        "solve-ensemble",
        "--bundles",
        &format!("{0},{0}", text(&hdf)),
        "--out-dir",
        text(&dir),
        "--solver",
        "faer",
    ]);
    // The exit code of the ensemble only tells failed storms from finished ones.
    assert_eq!(code, Some(0), "{summary}{stderr}");
    assert!(!dir.join("Channel.dss").exists());
    for storm in 0..2 {
        assert_eq!(
            summary["solve_ensemble"]["per_storm"][storm]["exit_code"], 4,
            "{summary}"
        );
        let record = std::fs::read(dir.join(format!("storm-{storm}.hdf.omitted_outputs.json")));
        let record: Value = serde_json::from_slice(&record.unwrap()).unwrap();
        assert!(
            record["entries"][0]["detail"][1]
                .as_str()
                .unwrap()
                .contains("ensemble")
        );
    }
}

/// The native cases of a variable: (results HDF, DSS file, sidecar text).
fn native_cases(variable: &str) -> Vec<(PathBuf, PathBuf, String)> {
    let Some(list) = common::data_variable(variable, "the comparison with native DSS files") else {
        return Vec::new();
    };
    std::env::split_paths(&list)
        .map(|hdf| {
            let name = hdf.file_name().unwrap().to_str().unwrap().to_owned();
            let (stem, number) = name.split_once(".p").unwrap();
            let sidecar = hdf.with_file_name(format!("{stem}.b{}", &number[..2]));
            let sidecar = String::from_utf8_lossy(&std::fs::read(sidecar).unwrap()).into_owned();
            let file = from_sidecar(&sidecar).file.expect("Write DSS File = T");
            let dss = hdf.with_file_name(file);
            (hdf, dss, sidecar)
        })
        .collect()
}

/// The series of the F part `f` in a native file.
fn native_series(dss: &Path, f: &str) -> BTreeMap<String, Series> {
    let mut all = read_dss(dss);
    all.retain(|name, _| name.ends_with(&format!("/{f}/")));
    all
}

/// The `DSS Hydrograph Output` block of a results HDF as the tree a solve would have built.
fn read_block(h5: &H5) -> ResultsTree {
    use fast_unsteady_bundle::hdf::Value as Read;
    use fast_unsteady_h5::build::{
        attr_i32_array, attr_str, attr_str_array, f32_dataset, string_dataset,
    };
    let mut tree = ResultsTree::default();
    // The other name of a connection inside one area is a link of the base block.
    let base = BLOCK.replace("DSS Hydrograph Output", "Base Output");
    for area in h5.members(&format!("{base}/2D Flow Areas")).unwrap().0 {
        let group = format!("{base}/2D Flow Areas/{area}/2D Hyd Conn");
        for name in h5.members(&group).unwrap().0 {
            let alias = format!("{base}/SA 2D Area Conn/{area} {name}");
            tree.hard_links.push((alias, format!("{group}/{name}")));
        }
    }
    // Storage areas come in the order of the geometry, which is that of the columns.
    let pools = h5.compound_strings("Geometry/Storage Areas/Attributes", &["Name"]);
    let pools: Vec<String> = pools.unwrap_or_default().concat();
    let mut groups = VecDeque::from([BLOCK.to_owned()]);
    while let Some(group) = groups.pop_front() {
        let (mut inner, datasets) = h5.members(&group).unwrap();
        if group.ends_with("/Storage Areas") {
            inner.sort_by_key(|name| pools.iter().position(|pool| pool == name));
        }
        groups.extend(inner.iter().map(|name| format!("{group}/{name}")));
        for path in datasets.iter().map(|name| format!("{group}/{name}")) {
            if ["Time Date Stamp", "Name"]
                .iter()
                .any(|n| path.ends_with(&format!("/{n}")))
            {
                let texts = h5.dataset(&path).unwrap().unwrap().read_strings().unwrap();
                let width = texts.iter().map(String::len).max().unwrap_or(0) + 1;
                tree.datasets
                    .push(string_dataset(&path, width as u32, &texts, true));
            } else if let Ok((shape, values)) = h5.f32_array(&path) {
                let attrs = h5.attrs(&path).unwrap();
                let attrs = attrs.iter().filter_map(|(name, value)| match value {
                    Read::Text(text) => Some(attr_str(name, text)),
                    Read::Texts(texts) => {
                        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
                        Some(attr_str_array(name, 64, &[texts.len() as u64], &texts))
                    }
                    Read::Ints(ids) => {
                        let ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
                        Some(attr_i32_array(name, &ids))
                    }
                    _ => None,
                });
                tree.datasets
                    .push(f32_dataset(&path, &shape, &values, attrs.collect()));
            }
        }
    }
    tree
}

/// The records a native results HDF gives.
fn records_of(hdf: &Path, interval: i64) -> DssRecords {
    let h5 = H5::open(hdf).unwrap();
    let tree = read_block(&h5);
    let lowest = |area: &str, faces: &[i32]| {
        let path = format!("Geometry/2D Flow Areas/{area}/Faces Minimum Elevation");
        let (_, beds) = h5.f32_array(&path).unwrap();
        let bed = |at: usize| beds[faces[at] as usize];
        Ok((0..faces.len())
            .reduce(|a, b| if bed(b) < bed(a) { b } else { a })
            .unwrap())
    };
    extract(&tree, interval, &lowest).unwrap().unwrap()
}

/// The rules from results to DSS records, without the engine: from the results HDF of a native
/// run they give the DSS file of the same run, every pathname and every bit.
#[test]
fn native_results_give_the_native_dss_file_bit_for_bit() {
    let mut cases = native_cases("FAST_UNSTEADY_DSS_NATIVE_CASES");
    cases.extend(native_cases("FAST_UNSTEADY_DSS_READ_ONLY_CASES"));
    for (hdf, dss, sidecar) in cases {
        assert_dss_is_results(&hdf, &dss, &sidecar);
    }
}

/// `dss` holds the records that the rules give for `hdf`, bit for bit, and no other
/// unless `hdf` has series without a rule.
fn assert_dss_is_results(hdf: &Path, dss: &Path, sidecar: &str) {
    let request = from_sidecar(sidecar);
    let interval = time::parse_interval(request.interval.as_deref().unwrap()).unwrap();
    let records = records_of(hdf, interval);
    let native = native_series(dss, &request.f_part);
    let mut values = 0;
    for record in &records.records {
        let start = format!(
            "/{}/{}/{}//",
            record.kind, record.location, record.parameter
        );
        let (name, series) = native
            .iter()
            .find(|(name, _)| name.starts_with(&start))
            .unwrap_or_else(|| panic!("{}: no native {start}", dss.display()));
        assert_eq!(series.units, record.units, "{name}");
        assert_eq!(series.step, interval, "{name}");
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        if record.values.iter().all(|v| *v == DSS_MISSING) {
            // Without a value, the first one has no time.
            assert!(series.values.iter().all(|v| *v == DSS_MISSING), "{name}");
        } else {
            let start = series.start - 25_568 * 86_400;
            assert_eq!(start, records.start, "{name}");
            assert_eq!(bits(&series.values), bits(&record.values), "{name}");
        }
        values += record.values.len();
    }
    if records.unsupported.is_empty() {
        assert_eq!(native.len(), records.records.len(), "{}", dss.display());
    }
    println!(
        "{}: {} of {} series, {values} values identical; without a rule: {:?}",
        dss.display(),
        records.records.len(),
        native.len(),
        records.unsupported
    );
}

/// The engine's DSS file against the native one: the same pathnames, times and units, and values
/// as close as the engine's results HDF is to the native one.
#[test]
fn a_solve_writes_the_native_catalog_with_the_values_of_its_results() {
    for (case, (hdf, dss, sidecar)) in native_cases("FAST_UNSTEADY_DSS_NATIVE_CASES")
        .into_iter()
        .enumerate()
    {
        let scratch = Scratch::new(&format!("dss-native-{case}"));
        let out = scratch.path("run.hdf");
        let (code, report, stderr) = solve(&hdf, &out, &[]);
        assert_eq!(code, Some(0), "{}{stderr}", report["dss_output"]);
        let request = from_sidecar(&sidecar);
        let native = native_series(&dss, &request.f_part);
        let written = scratch.path(request.file.as_deref().unwrap());
        assert_dss_is_results(&out, &written, &sidecar);
        let own = read_dss(&written);
        assert_eq!(
            own.keys().collect::<Vec<_>>(),
            native.keys().collect::<Vec<_>>()
        );
        println!("{}: {}", hdf.display(), report["dss_output"]);
        for (name, series) in &own {
            let other = &native[name];
            assert_eq!(
                (
                    series.start,
                    series.step,
                    &series.units,
                    &series.kind,
                    series.values.len()
                ),
                (
                    other.start,
                    other.step,
                    &other.units,
                    &other.kind,
                    other.values.len()
                ),
                "{name}"
            );
            let largest = other.values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let (mut gap, mut same) = (0.0f32, 0);
            for (a, b) in series.values.iter().zip(&other.values) {
                gap = gap.max((a - b).abs());
                same += usize::from(a.to_bits() == b.to_bits());
            }
            println!(
                "  {name}: {same} of {} identical, largest difference {gap:e} {}",
                other.values.len(),
                other.units
            );
            // An outlet that carries almost no flow has only rounding noise in it.
            let bound = if other.units == "ft" {
                0.01
            } else {
                (1e-3 * largest).max(0.01)
            };
            assert!(gap <= bound, "{name}: {gap} {}", other.units);
        }
    }
}
