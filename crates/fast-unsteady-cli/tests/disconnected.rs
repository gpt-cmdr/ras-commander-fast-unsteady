//! Independent meshes use separate area records, clocks shared by the whole plan.
#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{PARAMETERS, ROWS, Scratch, text, write_plan};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{
    attr_i32, attr_str, attr_str_array, compound_strings_dataset, f32_dataset,
};
use fast_unsteady_h5::{File, Values};
use serde_json::Value;

const RAIN: &str = "Event Conditions/Unsteady/Boundary Conditions/Precipitation Hydrographs";
const BASE: &str = "Results/Unsteady/Output/Output Blocks/Base Output";

fn add_rain(plan: &mut File, label: &str, area: &str, node: i32, depth: f32) {
    add_periods(
        plan,
        label,
        area,
        node,
        &[[0., 0.], [1. / 48., depth], [1. / 24., depth]],
    );
}

fn add_periods(plan: &mut File, label: &str, area: &str, node: i32, rows: &[[f32; 2]]) {
    plan.datasets.push(f32_dataset(
        &format!("{RAIN}/2D: {label}"),
        &[rows.len() as u64, 2],
        rows.as_flattened(),
        vec![
            attr_str("2D Flow Area", area),
            attr_i32("Node Index", node),
            attr_str("Data Type", "PER-CUM"),
            attr_str("Interval", "Days"),
            attr_str("Start Date", "31Dec2019 2400"),
        ],
    ));
}

/// Mesh precedes Area in geometry and in the node table, the opposite of HDF name order.
/// The original inlet and outlet remain on Mesh. Area has no boundary lines.
fn pair() -> File {
    let mut file = channel::plan(&[0.; ROWS]);
    let settings = &mut file
        .group_attrs
        .iter_mut()
        .find(|(name, _)| name == PARAMETERS)
        .unwrap()
        .1;
    for attr in settings {
        if attr.name == "2D Names" {
            *attr = attr_str_array("2D Names", 4, &[2], &["Mesh", "Area"]);
        } else if attr.name.starts_with("2D ") && attr.shape.is_some() {
            attr.shape = Some(vec![2]);
            let Values::Bytes(bytes) = &mut attr.values else {
                unreachable!()
            };
            bytes.extend_from_within(..);
        }
    }
    let mut other = Vec::new();
    file.datasets
        .retain(|d| !d.name.starts_with("Geometry/Reference"));
    for ds in &mut file.datasets {
        if ds.name == "Geometry/2D Flow Areas/Attributes" {
            ds.shape = Some(vec![2]);
            let n = ds.data.len();
            ds.data.extend_from_within(..);
            ds.data[n..n + 4].copy_from_slice(b"Area");
        } else if ds.name.starts_with("Geometry/2D Flow Areas/Mesh/") {
            let mut copy = ds.clone();
            copy.name = ds.name.replace("/Mesh/", "/Area/");
            other.push(copy);
        } else if ds.name.contains("BCLine:") {
            ds.attrs.push(attr_i32("Node Index", 1));
        }
    }
    file.datasets.extend(other);
    file.datasets.push(compound_strings_dataset(
        "Geometry/GeomPreprocess/Node Info/Node Attributes",
        &[("Type", 16), ("Name", 16)],
        &[
            vec!["2D Area".into(), "Mesh".into()],
            vec!["2D Area".into(), "Area".into()],
        ],
    ));
    file
}

fn write_pair(scratch: &Scratch, name: &str, file: &File) -> std::path::PathBuf {
    let plan = write_plan(&scratch.path(name), file);
    let bc = plan.with_file_name("Channel.b01");
    let header = std::fs::read_to_string(&bc).unwrap();
    std::fs::write(bc, header.replace("3.1E+38", "3.1E+38\r\n3.1E+38")).unwrap();
    plan
}

#[test]
fn advice_weights_a_delayed_record_over_the_whole_domain() {
    let scratch = Scratch::new("delayed-advice");
    let mut file = pair();
    add_periods(
        &mut file,
        "Area",
        "Area",
        2,
        &[[1. / 24., 0.], [2. / 24., 1.]],
    );
    let path = write_pair(&scratch, "delayed", &file);
    let bundle = fast_unsteady_bundle::Bundle::open(&path, None).unwrap();
    let features = fast_unsteady_2d::features::PlanFeatures::read(&bundle).unwrap();
    let storm = features.storm.unwrap().unwrap();
    assert!((storm.water_at(3600.0) * 12.0 - 0.5).abs() < 1e-6);
    assert!((storm.rain_ft * 12.0 - 1.0).abs() < 1e-6);
}

#[test]
fn no_rain_leaves_both_meshes_without_a_precipitation_series() {
    let scratch = Scratch::new("dry-pair");
    let plan = write_pair(&scratch, "dry", &pair());
    let out = scratch.path("dry.hdf");
    let result = common::cli()
        .args([
            "solve",
            text(&plan),
            "--out",
            text(&out),
            "--output-profile",
            "fim-slim",
        ])
        .output()
        .unwrap();
    assert!(matches!(result.status.code(), Some(0 | 4)), "{result:?}");
    let h = H5::open(&out).unwrap();
    let ts = format!("{BASE}/Unsteady Time Series");
    for area in ["Mesh", "Area"] {
        let prefix = format!("{ts}/2D Flow Areas/{area}");
        assert!(h.exists(&format!("{prefix}/Water Surface")).unwrap());
        assert!(
            !h.exists(&format!("{prefix}/Cell Cumulative Precipitation Depth"))
                .unwrap()
        );
    }
    assert!(h.exists(&format!("{ts}/Boundary Conditions/Out")).unwrap());
}

#[test]
fn independent_area_records_are_bound_by_name_and_stop_at_the_last_bin() {
    let scratch = Scratch::new("independent");
    for (name, subset) in [("both", false), ("subset", true)] {
        let mut file = pair();
        if !subset {
            add_rain(&mut file, "Mesh", "Mesh", 1, 0.25);
        }
        add_rain(&mut file, "Area", "Area", 2, 0.5);
        let plan = write_pair(&scratch, name, &file);
        let caps = common::cli()
            .args(["capabilities", text(&plan)])
            .output()
            .unwrap();
        let report: Value = serde_json::from_slice(&caps.stdout).unwrap();
        assert_eq!(report["verdict"], "supported", "{report}");
        assert!(
            report["unqualified_features_used"]
                .as_array()
                .is_none_or(Vec::is_empty)
        );
        let out = scratch.path(&format!("{name}.hdf"));
        let result = common::cli()
            .args(["solve", text(&plan), "--out", text(&out)])
            .output()
            .unwrap();
        assert!(matches!(result.status.code(), Some(0 | 4)), "{result:?}");
        let h = H5::open(&out).unwrap();
        let blocks = "Results/Unsteady/Output/Output Blocks";
        for block in ["Base Output", "DSS Hydrograph Output"] {
            let root = format!("{blocks}/{block}");
            assert!(
                h.exists(&format!(
                    "{root}/Summary Output/2D Flow Areas/Area/Maximum Water Surface"
                ))
                .unwrap()
            );
            let ts = format!("{root}/Unsteady Time Series");
            for line in ["In", "Out"] {
                let shared = h
                    .f32_array(&format!("{ts}/Boundary Conditions/{line}"))
                    .unwrap();
                let local = h
                    .f32_array(&format!(
                        "{ts}/2D Flow Areas/Mesh/Boundary Conditions/{line}"
                    ))
                    .unwrap();
                assert_eq!(shared, local);
            }
        }
        assert!(
            h.exists(&format!("{blocks}/Computation Block/2D Global/2D Area(s)"))
                .unwrap()
        );
        let balance = "Results/Unsteady/Summary/Volume Accounting";
        let plan_volume = h.attrs(balance).unwrap();
        let total = if subset { 0.5 } else { 0.75 };
        assert!(
            (plan_volume["Precipitation Excess (inches)"]
                .as_f64()
                .unwrap()
                - total)
                .abs()
                < 1e-5
        );
        for (area, depth) in [("Mesh", 0.5), ("Area", 1.0)] {
            let series = format!("{BASE}/Unsteady Time Series/2D Flow Areas/{area}");
            let summary = format!("{BASE}/Summary Output/2D Flow Areas/{area}");
            let path = format!("{series}/Cell Cumulative Precipitation Depth");
            let (_, stages) = h.f32_array(&format!("{series}/Water Surface")).unwrap();
            assert!(stages.iter().all(|v| v.is_finite()));
            assert!(
                h.exists(&format!("{summary}/Maximum Water Surface"))
                    .unwrap()
            );
            if subset && area == "Mesh" {
                assert!(!h.exists(&path).unwrap());
                continue;
            }
            let (shape, values) = h.f32_array(&path).unwrap();
            assert_eq!(shape[0], 13);
            for row in values.chunks_exact(shape[1] as usize).skip(6) {
                assert!((row[0] - depth).abs() < 1e-5, "{area} {name} {row:?}");
            }
            let attrs = h.attrs(&summary).unwrap();
            assert!(
                (attrs["Cum Net Precip Inches"].as_f64().unwrap() - f64::from(depth)).abs() < 1e-5
            );
        }
    }
}

#[test]
fn ambiguous_rain_and_other_equation_sets_fail_before_writing() {
    let scratch = Scratch::new("bad-independent");
    for (name, area, node) in [
        ("duplicate", "Area", 2),
        ("unknown", "Other", 3),
        ("wrong-node", "Mesh", 2),
        ("swe", "Mesh", 1),
        ("courant", "Mesh", 1),
        ("infiltration", "Mesh", 1),
    ] {
        let mut file = pair();
        add_rain(&mut file, "Area", "Area", 2, 0.5);
        add_rain(
            &mut file,
            if name == "duplicate" { "Second" } else { area },
            area,
            node,
            0.25,
        );
        if name == "infiltration" {
            const CELLS: usize = channel::LONG * channel::WIDE;
            file.datasets.push(f32_dataset(
                "Geometry/2D Flow Areas/Area/Infiltration/Curve Number",
                &[CELLS as u64],
                &[85.0; CELLS],
                vec![],
            ));
        }
        if name == "courant" {
            channel::courant(&mut file);
        }
        if name == "swe" {
            channel::set(
                &mut file,
                PARAMETERS,
                attr_str_array("2D Equation Set", 7, &[2], &["SWE-ELM"; 2]),
            );
        }
        let plan = write_pair(&scratch, name, &file);
        let out = scratch.path("refused.hdf");
        let result = common::cli()
            .args(["solve", text(&plan), "--out", text(&out)])
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(3), "{result:?}");
        assert!(!out.exists());
        let report: Value = serde_json::from_slice(&result.stdout).unwrap();
        let key = if matches!(name, "swe" | "courant" | "infiltration") {
            "geometry.2d_multiple_areas"
        } else {
            "bc.precip_hydrograph_out_of_scope"
        };
        assert!(
            report["refusals"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["key"] == key),
            "{report}"
        );
    }
}
