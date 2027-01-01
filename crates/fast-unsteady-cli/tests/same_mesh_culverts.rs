//! Same-area culvert openings in the synthetic two-row channel.
#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;
#[path = "common/structures.rs"]
mod structures;

use channel::{LONG, Scratch, plan, text, wave, write_plan};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{attr_f32, attr_i32, attr_str};
use serde_json::Value;
use std::path::{Path, PathBuf};
use structures::{
    Field::{Float, Int, Text},
    attributes, table,
};

const ALLOW: [&str; 2] = [
    "--allow-unqualified-feature",
    "geometry.same_mesh_experimental",
];
const AREA: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Mesh";

struct Pipe {
    name: &'static str,
    barrels: Vec<[i32; 2]>,
    chart: i32,
}

fn pipe(name: &'static str, ends: [i32; 2]) -> Pipe {
    Pipe {
        name,
        barrels: vec![ends],
        chart: 1,
    }
}

/// Each connection runs south down the boundary of two columns, with a 100 ft
/// interval in each row. The barrel station falls in the second interval.
fn fixture(dir: &Path, old: bool, links: &[(&'static str, i32, &[Pipe])]) -> PathBuf {
    let mut file = plan(&wave(1500.0));
    let release = if old {
        "HEC-RAS 6.6 September 2024"
    } else {
        "HEC-RAS 7.0.2 October 2026"
    };
    file.attrs.retain(|a| a.name != "File Version");
    file.attrs.push(attr_str("File Version", release));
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
    let mut records = String::from("Section - Storage Area Connection Data\r\n");
    let columns: Vec<_> = attributes("", 0).into_iter().map(|(k, _)| k).collect();
    let mut attrs = vec![];
    let mut groups = vec![];
    let mut barrels = vec![];
    let mut cells = [vec![], vec![]];
    let mut map = vec![];
    let mut ids = Vec::new();
    for (index, &(name, column, pipes)) in links.iter().enumerate() {
        let sid = index as i32;
        attrs.push(
            attributes(name, sid + 1)
                .into_iter()
                .map(|(k, value)| match k {
                    "Mode" => Text("Weir/Gate/Culverts"),
                    "Use 2D for Overflow" | "Use WS for Weir Reference" => Int(1),
                    "Culvert Groups" => Int(pipes.len() as i32),
                    "Weir Min Elevation" => Float(100.0),
                    _ => value,
                })
                .collect(),
        );
        let fields = |values: &[&str]| -> String {
            values.iter().map(|v| format!("{v:>8}")).collect::<String>() + "\r\n"
        };
        records += &format!("{:<64}{name:<16}\r\n", "Conn   6");
        records += &fields(&["T", "2.6", ".98", "F", "", "20", "F", "F", "F", "F"]);
        records += &fields(&[
            "2.6", "2", "T", "4", "", "T", "1", "F", ".02", "F", "F", "F", "F", "", "20", "", "",
            "F", "T", "1",
        ]);
        records += &fields(&[
            "T", "1", "F", "0", "F", "F", "F", "0", "0", "F", "3", "3", "T",
        ]);
        for (side, col) in [("HW", column - 1), ("TW", column)] {
            for row in (0..=2).rev() {
                let point = column + row * (LONG as i32 + 1);
                let station = (2 - row) * 100;
                records += &format!("{point:>8}{station:>8}");
                ids.push(point.to_string());
                map.push((sid, side, station));
            }
            records += &format!("\r\n{:>8}{col:>8}\r\n", col + LONG as i32);
        }
        records += &fields(&["0", "100", "200", "100"]);
        records += " 3.4E+38\r\n";
        for pipe in pipes {
            let id = groups.len() as i32;
            groups.push(vec![
                Int(sid),
                Text(pipe.name),
                Float(1.0),
                Float(1.0),
                Float(0.013),
                Float(99.0),
                Float(99.0),
                Float(20.0),
                Float(0.5),
                Float(1.0),
                Int(pipe.barrels.len() as i32),
                Int(1),
                Int(pipe.chart),
                Int(1),
                Float(0.0),
                Float(0.0),
            ]);
            for (i, ends) in pipe.barrels.iter().enumerate() {
                let barrel = barrels.len() as i32;
                let station = 150.0 + i as f32 * 10.0;
                barrels.push(vec![Int(sid), Int(id), Float(station), Float(station)]);
                for (rows, &cell) in cells.iter_mut().zip(ends) {
                    rows.push(vec![Int(barrel), Int(cell), Float(0.0), Float(1.0)]);
                }
            }
        }
    }
    let profiles: Vec<_> = (0..links.len() as i32)
        .map(|i| vec![Int(2 * i), Int(2)])
        .collect();
    file.datasets.extend([
        fast_unsteady_h5::build::f32_dataset(
            "Geometry/Structures/Profile Data",
            &[links.len() as u64 * 2, 2],
            &[0., 100., 200., 100.].repeat(links.len()),
            vec![],
        ),
        table(
            "Table Info",
            &["Centerline Profile (Index)", "Centerline Profile (Count)"],
            &profiles,
        ),
        table("Attributes", &columns, &attrs),
        table(
            "Culvert Groups/Attributes",
            &[
                "Structure ID",
                "Name",
                "Span",
                "Rise",
                "Mann Top",
                "US Invert",
                "DS Invert",
                "Length",
                "Entrance Loss",
                "Exit Loss",
                "Barrels",
                "Shape",
                "Chart",
                "Scale",
                "Depth for Bottom Mann",
                "Depth Blocked",
            ],
            &groups,
        ),
        table(
            "Culvert Groups/Barrels/Attributes",
            &[
                "Structure ID",
                "Culvert Group ID",
                "US Station",
                "DS Station",
            ],
            &barrels,
        ),
    ]);
    for (side, rows) in ["Upstream", "Downstream"].into_iter().zip(cells) {
        file.datasets.push(table(
            &format!("Culvert Groups/Barrels/{side} Cells"),
            &["Barrel ID", "Cell Index", "Station Start", "Station End"],
            &rows,
        ));
    }
    if !old {
        let rows: Vec<_> = map
            .iter()
            .zip(&ids)
            .map(|(&(sid, side, station), id)| {
                vec![Int(sid), Text(side), Text(id), Float(station as f32)]
            })
            .collect();
        file.datasets.push(table(
            "Default Weir Connectivity",
            &["SID", "HW/TW", "RS/FP", "Station"],
            &rows,
        ));
    }
    let hdf = write_plan(dir, &file);
    for (name, extra) in [("Channel.b01", ""), ("Channel.x01", records.as_str())] {
        let path = dir.join(name);
        let old = std::fs::read_to_string(&path).unwrap();
        let (_, rest) = old.split_once("\r\n").unwrap();
        std::fs::write(&path, format!("{release}\r\n{rest}{extra}")).unwrap();
    }
    hdf
}

#[test]
fn same_cell_at_either_end_has_no_flow_and_preserves_the_weir() {
    let tmp = Scratch::new("same-cell");
    for (old, rules) in [(true, "6.6"), (false, "7.0")] {
        for cell in [4, 5] {
            let dir = tmp.path(&format!("{rules}-{cell}"));
            let plan = fixture(&dir, old, &[("Bank", 5, &[pipe("Drain", [cell; 2])])]);
            let out = dir.join("solved.hdf");
            let done = common::cli()
                .args([
                    "solve",
                    text(&plan),
                    "--out",
                    text(&out),
                    "--solver",
                    "faer",
                    "--ruleset",
                    rules,
                ])
                .args(ALLOW)
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&done.stderr);
            assert!(
                matches!(done.status.code(), Some(0 | 4)),
                "{stderr} {}",
                String::from_utf8_lossy(&done.stdout)
            );
            let report: Value = serde_json::from_slice(&done.stdout).unwrap();
            let warning =
                "Bank: culvert group \"Drain\": barrel 1 begins and ends in the same cell";
            assert_eq!(stderr.matches(warning).count(), 1, "{stderr}");
            assert!(
                report["warnings"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|w| w.as_str().unwrap().contains(warning))
            );
            let h = H5::open(&out).unwrap();
            let base = format!("{AREA}/2D Hyd Conn/Bank");
            let read = |name: &str| h.f32_array(&format!("{base}/{name}")).unwrap().1;
            let culvert = read("Culvert Groups/Drain");
            let structure = read("Structure Variables");
            let segments = read("HW TW Segments/Flow");
            assert!(segments.iter().any(|q| *q != 0.0));
            let (rows, remainder) = structure.as_chunks::<5>();
            assert!(remainder.is_empty());
            assert!(rows.iter().any(|s| s[1] != 0.0));
            let cols = if old { 3 } else { 5 };
            assert_eq!(culvert.len(), rows.len() * cols);
            let (shape, wse) = h.f32_array(&format!("{AREA}/Water Surface")).unwrap();
            let width = shape[1] as usize;
            assert!(wse.chunks_exact(width).any(|w| (w[4] - w[5]).abs() > 0.1));
            for ((c, s), w) in culvert
                .chunks_exact(cols)
                .zip(rows)
                .zip(wse.chunks_exact(width))
            {
                assert_eq!(c[0], 0.0);
                assert_eq!(c[1], c[2]);
                assert!((c[1] - w[cell as usize]).abs() < 0.01, "{c:?} {w:?}");
                assert_eq!(&s[2..4], &c[1..3]);
                assert_eq!(s[4], 0.0);
                assert_eq!(s[0], s[1]);
            }
            for (side, short, id) in [("Headwater", "HW", 4), ("Tailwater", "TW", 5)] {
                let expected = [id + LONG as i32, id];
                assert_eq!(
                    h.i32_array(&format!("{base}/{side} Cells")).unwrap().1,
                    expected
                );
                // Segment IDs use right-aligned, ten-character fields.
                let ids = h
                    .dataset(&format!("{base}/HW TW Segments/{side} Cells"))
                    .unwrap()
                    .unwrap()
                    .read_raw_bytes()
                    .unwrap();
                assert_eq!(ids, format!("{:>10}{:>10}", expected[0], id).as_bytes());
                if id == cell {
                    // This end of the segment and the group read the same final evaluation.
                    let cells = read(&format!("HW TW Cells/Water Surface {short} Cells"));
                    let points = read(&format!("HW TW Segments/Water Surface {short}"));
                    for (i, c) in culvert.chunks_exact(cols).enumerate() {
                        assert_eq!(cells[2 * i + 1], c[1]);
                        assert_eq!(points[3 * i + 2], c[1]);
                    }
                }
            }
        }
    }
}

#[test]
fn a_mixed_group_reports_the_last_barrel_and_only_warns_for_the_idle_one() {
    let tmp = Scratch::new("mixed");
    for (old, rules) in [(true, "6.6"), (false, "7.0")] {
        for idle in [0, 1] {
            let dir = tmp.path(&format!("{rules}-{idle}"));
            let mut group = pipe("Pair", [4, 5]);
            group.barrels.insert(idle, [4, 4]);
            let plan = fixture(&dir, old, &[("Bank", 5, &[group])]);
            let out = dir.join("solved.hdf");
            let done = common::cli()
                .args([
                    "solve",
                    text(&plan),
                    "--out",
                    text(&out),
                    "--solver",
                    "faer",
                    "--ruleset",
                    rules,
                ])
                .args(ALLOW)
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&done.stderr);
            assert!(
                matches!(done.status.code(), Some(0 | 4)),
                "{stderr} {}",
                String::from_utf8_lossy(&done.stdout)
            );
            assert!(
                stderr.contains(&format!("barrel {} begins and ends", idle + 1)),
                "{stderr}"
            );
            assert_eq!(stderr.matches("same cell").count(), 1);
            let h = H5::open(&out).unwrap();
            let read = |name: &str| {
                h.f32_array(&format!("{AREA}/2D Hyd Conn/Bank/{name}"))
                    .unwrap()
                    .1
            };
            let culvert = read("Culvert Groups/Pair");
            let structure = read("Structure Variables");
            let cols = if old { 3 } else { 5 };
            let mut flowing = false;
            for (c, s) in culvert.chunks_exact(cols).zip(structure.as_chunks::<5>().0) {
                assert_eq!(c[0], s[4]);
                if c[0] != 0.0 {
                    flowing = true;
                    assert_eq!(s[2] == s[3], idle == 0);
                    assert_eq!(c[1] == c[2], idle == 1);
                }
            }
            assert!(flowing);
        }
    }
}

#[test]
fn every_bad_connection_and_group_is_reported_before_output() {
    let tmp = Scratch::new("bad-culverts");
    for (tag, old, form_errors) in [
        ("outside-66", true, false),
        ("combined-66", true, true),
        ("outside-70", false, false),
        ("combined-70", false, true),
    ] {
        let dir = tmp.path(tag);
        let mut upper = vec![pipe("Left", [0, 5]), pipe("Right", [4, 9])];
        if form_errors {
            for name in ["Round", "Box"] {
                let mut bad = pipe(name, [4, 5]);
                bad.chart = 99;
                upper.push(bad);
            }
        }
        let plan = fixture(
            &dir,
            old,
            &[("Upper", 5, &upper), ("Lower", 7, &[pipe("Pipe", [6, 8])])],
        );
        let out = dir.join("refused.hdf");
        let mut details = Vec::new();
        for command in ["capabilities", "solve"] {
            let mut cli = common::cli();
            let rules = if old { "6.6" } else { "7.0" };
            cli.args([command, text(&plan), "--solver", "faer", "--ruleset", rules])
                .args(ALLOW);
            if command == "solve" {
                cli.args(["--out", text(&out)]);
            }
            let done = cli.output().unwrap();
            let msg = String::from_utf8_lossy(&done.stdout);
            assert_eq!(done.status.code(), Some(3), "{msg}");
            let report: Value = serde_json::from_slice(&done.stdout).unwrap();
            let list = if command == "solve" {
                "refusals"
            } else {
                "features"
            };
            let key = if form_errors {
                "geometry.same_mesh_connection"
            } else {
                "route.model_rejected"
            };
            let refusals: Vec<_> = report[list]
                .as_array()
                .unwrap()
                .iter()
                .filter(|f| f["key"] == key && f["support"] == "refused")
                .collect();
            assert_eq!(refusals.len(), 1, "{msg}");
            let detail = refusals[0]["detail"].as_str().unwrap();
            for phrase in [
                "2 of 2 same-mesh connections",
                "Upper",
                "Lower",
                "Left",
                "Right",
                "Pipe",
                "not beside the connection",
            ] {
                assert!(detail.contains(phrase), "{detail}");
            }
            if form_errors {
                assert!(
                    detail.contains("Round") && detail.contains("Box"),
                    "{detail}"
                );
                assert_eq!(detail.matches("entrance chart").count(), 2);
            } else {
                assert!(detail.contains("2 of 2 culvert groups"), "{detail}");
            }
            details.push(detail.to_owned());
            assert!(!out.exists());
        }
        assert_eq!(details[0], details[1]);
    }
}

#[test]
fn swapped_tables_reverse_the_flow_without_a_same_cell_warning() {
    let tmp = Scratch::new("swapped");
    for (old, rules) in [(true, "6.6"), (false, "7.0")] {
        let dir = tmp.path(rules);
        let plan = fixture(&dir, old, &[("Bank", 5, &[pipe("Backwards", [5, 4])])]);
        let out = dir.join("solved.hdf");
        let done = common::cli()
            .args([
                "solve",
                text(&plan),
                "--out",
                text(&out),
                "--solver",
                "faer",
                "--ruleset",
                rules,
            ])
            .args(ALLOW)
            .output()
            .unwrap();
        assert!(
            matches!(done.status.code(), Some(0 | 4)),
            "{}",
            String::from_utf8_lossy(&done.stdout)
        );
        assert!(!String::from_utf8_lossy(&done.stderr).contains("same cell"));
        let h = H5::open(&out).unwrap();
        let row = h
            .f32_array(&format!("{AREA}/2D Hyd Conn/Bank/Culvert Groups/Backwards"))
            .unwrap()
            .1;
        assert!(
            row.chunks_exact(if old { 3 } else { 5 })
                .any(|c| c[0] < 0.0 && c[1] < c[2])
        );
    }
}
