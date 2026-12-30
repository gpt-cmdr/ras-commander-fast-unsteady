//! Storm-specific roughness and losses must survive both pool reuse and warm-up forks.
#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{LONG, PARAMETERS, SWE_KEY, Scratch, WIDE, plan, set, swe, text, wave, write_plan};
use fast_unsteady_2d::geometry::Geometry;
use fast_unsteady_bundle::{Bundle, hdf::H5, pool::Pool};
use fast_unsteady_h5::build::{F32, attr_str, compound_type, contiguous, f32_dataset};
use fast_unsteady_h5::{Attr, File, H5Type};
use std::path::Path;
use std::sync::Arc;

const AREA: &str = "Geometry/2D Flow Areas/Mesh";
fn storm(n: f32, cn: f32, change_bed: bool) -> File {
    let mut file = plan(&wave(180.));
    swe(&mut file);
    // A reference line forces an independent warm-up, bypassing the fork entirely.
    file.datasets
        .retain(|d| !d.name.starts_with("Geometry/Reference Lines/"));
    set(
        &mut file,
        PARAMETERS,
        Attr::numbers(
            "2D Initial Conditions Ramp Up Time (hrs)",
            F32,
            1,
            0.05_f32.to_le_bytes().to_vec(),
        ),
    );
    let faces = file
        .datasets
        .iter_mut()
        .find(|d| d.name.ends_with("/Faces Area Elevation Values"))
        .unwrap();
    for (i, row) in faces.data.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        // Include a vertical variation that a single per-face multiplier cannot encode.
        row[12..].copy_from_slice(&(n + (i % 3) as f32 * 0.003).to_le_bytes());
    }
    if change_bed {
        faces.data[0] ^= 1;
    }
    let layer = format!("{AREA}/Infiltration");
    for (name, value) in [
        ("Curve Number", cn),
        ("Abstraction Ratio", 0.2),
        ("Minimum Infiltration Rate", 0.),
    ] {
        file.datasets.push(f32_dataset(
            &format!("{layer}/{name}"),
            &[(LONG * WIDE) as u64],
            &[value; LONG * WIDE],
            vec![],
        ));
    }
    let count = LONG * (WIDE + 1) + WIDE * (LONG + 1);
    for (name, count) in [
        ("Cell Center Classifications", LONG * WIDE),
        ("Face Center Classifications", count),
    ] {
        file.datasets.push(fast_unsteady_h5::build::i32_dataset(
            &format!("{layer}/{name}"),
            &[count as u64],
            &vec![1; count],
            vec![],
        ));
    }
    let mut property = b"SCS Initial Loss Reset Time".to_vec();
    property.resize(32, 0);
    property.extend(24_f32.to_le_bytes());
    file.datasets.push(contiguous(
        &format!("{layer}/Properties"),
        compound_type(&[("Name", H5Type::Str { len: 32 }), ("Value", F32)]),
        &[1],
        property,
    ));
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
    file
}

fn run(args: &[&str], expected: &[i32]) {
    let done = common::cli()
        .args(args)
        .args([
            "--solver",
            "faer",
            "--allow-unqualified-feature",
            SWE_KEY,
            "--allow-unqualified-feature",
            "bc.2d_precipitation_hydrograph",
            "--allow-unqualified-feature",
            "geometry.2d_infiltration.swe_elm",
        ])
        .output()
        .unwrap();
    assert!(
        expected.contains(&done.status.code().unwrap_or(-1)),
        "{args:?} {:?} {} {}",
        done.status,
        String::from_utf8_lossy(&done.stdout),
        String::from_utf8_lossy(&done.stderr)
    );
    if args[0] == "solve-ensemble" && expected == [0] {
        let receipts = serde_json::Deserializer::from_slice(&done.stdout)
            .into_iter::<serde_json::Value>()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let (summary, storms) = receipts.split_last().unwrap();
        assert_eq!(summary["solve_ensemble"]["host_shared"]["meshes"], 1);
        assert_eq!(storms.len(), 3);
        let mut keys = std::collections::HashSet::new();
        for receipt in storms {
            let fork = &receipt["engine_report"]["warmup_fork"];
            assert_eq!(fork["role"], "built", "{fork}");
            assert!(fork["steps"].as_u64().unwrap() > 1);
            assert!(
                keys.insert(fork["key"].as_str().unwrap()),
                "distinct geometry must have a distinct GPU import key"
            );
        }
    }
    if expected == [2] {
        assert!(String::from_utf8_lossy(&done.stderr).contains("face elevation"));
    }
}

#[test]
fn each_storm_uses_its_own_face_table_and_curve_numbers() {
    let scratch = Scratch::new("mc");
    let plans = [("a", 0.04, 60.), ("b", 0.06, 92.), ("c", 0.06, 60.)]
        .map(|(id, n, cn)| write_plan(&scratch.path(id), &storm(n, cn, false)));
    {
        let pool = Pool::sharing_geometry();
        let _entered = pool.enter();
        let [a, b, c] = plans.each_ref().map(|path| {
            let bundle = Bundle::open_shared(path, None).unwrap();
            Geometry::from_bundle(&bundle).unwrap().areas.remove(0)
        });
        for other in [&b, &c] {
            assert!(Arc::ptr_eq(&a.mesh, &other.mesh));
            assert!(Arc::ptr_eq(
                &a.tables.cell_volume,
                &other.tables.cell_volume
            ));
            assert!(!Arc::ptr_eq(&a.tables.face_area, &other.tables.face_area));
        }
        assert_ne!(
            a.tables.face_area.curve(0)[1][3],
            b.tables.face_area.curve(0)[1][3]
        );
    }
    let alone = plans.each_ref().map(|p| {
        let result = p.with_file_name("alone.hdf");
        run(&["solve", text(p), "--out", text(&result)], &[0, 4]);
        result
    });
    let results = |p: &Path| H5::open(p).unwrap();
    for i in [0, 1] {
        assert!(
            results(&alone[i])
                .difference(&results(&alone[2]), "Results")
                .unwrap()
                .is_some(),
            "changing only one parameter must change the solution"
        );
    }
    for (mode, order) in [("concurrent", [0, 1, 2]), ("sequential", [2, 1, 0])] {
        let output = scratch.path(mode);
        let list = order.map(|i| text(&plans[i])).join(",");
        run(
            &[
                "solve-ensemble",
                "--bundles",
                &list,
                "--out-dir",
                text(&output),
                "--ensemble-mode",
                mode,
                "--warmup-fork",
            ],
            &[0],
        );
        for (k, i) in order.into_iter().enumerate() {
            let batch = output.join(format!("storm-{k}.hdf"));
            assert_eq!(
                results(&alone[i]).difference(&results(&batch), "").unwrap(),
                None,
                "{mode} storm {i}"
            );
            assert!(
                std::fs::read(&alone[i]).unwrap() == std::fs::read(&batch).unwrap(),
                "{mode} storm {i} file bytes differ"
            );
        }
    }
    let bad = write_plan(&scratch.path("bad"), &storm(0.06, 92., true));
    let refused = scratch.path("refused");
    let list = format!("{},{}", text(&plans[0]), text(&bad));
    run(
        &[
            "solve-ensemble",
            "--bundles",
            &list,
            "--out-dir",
            text(&refused),
        ],
        &[2],
    );
    assert!(!refused.join("storm-0.hdf").exists());
}
