//! `strip-results` skips the groups a native run writes without reading them.
//!
//! A plan HDF from a completed native run holds, beside `Event Conditions`, `Geometry` and
//! `Plan Data`, the run's own groups: `Results`, `Computation Block`, `DSS Time Series` and
//! `Unsteady Time Series`. The Wine natives write `DSS Time Series/Time` with a filter pipeline of
//! two deflate filters, which the image reader refuses (`unsupported filter pipeline (filter 1,
//! client data [1])`), so a command that decoded that group stopped on those files. The command
//! drops the four groups, so it must not decode them.
//!
//! The fixture is written by the image writer and one dataset's filter pipeline is rewritten in
//! the file bytes (with the object header's checksum refreshed) to the pipeline the natives write.
//! It needs no retained data, so the test always runs.

mod common;

use fast_unsteady_h5::build::{attr_i32, attr_str, f32_dataset};
use fast_unsteady_h5::image::{read_image, top_level_groups};
use fast_unsteady_h5::{File, write_new};
use std::path::PathBuf;

const RUN_PRODUCT_GROUPS: [&str; 4] = [
    "Results",
    "Computation Block",
    "DSS Time Series",
    "Unsteady Time Series",
];

fn scratch(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("fu-strip-{}-{name}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
}

/// A plan HDF as a native run leaves it: the kept groups and the four run groups, each with a
/// dataset. `DSS Time Series/Time` is stored with shuffle and deflate, so that it can be
/// rewritten to the native pipeline.
fn plan_with_run_products() -> File {
    let mut image = File {
        attrs: vec![attr_str("File Type", "HEC-RAS Results")],
        ..Default::default()
    };
    for group in [
        "Event Conditions",
        "Geometry",
        "Results",
        "Results/Unsteady",
        "Computation Block",
        "DSS Time Series",
        "Unsteady Time Series",
    ] {
        image.group_attrs.push((group.into(), Vec::new()));
    }
    image
        .group_attrs
        .push(("Plan Data".into(), vec![attr_i32("1D Cores", 1)]));
    let series = |name: &str, values: [f32; 3]| f32_dataset(name, &[3], &values, Vec::new());
    image
        .datasets
        .push(series("Geometry/Elevation", [1.0, 2.0, 3.0]));
    image
        .datasets
        .push(series("Results/Unsteady/WSE", [4.0, 5.0, 6.0]));
    image
        .datasets
        .push(series("Computation Block/Time", [7.0, 8.0, 9.0]));
    let mut time = series("DSS Time Series/Time", [0.0, 0.5, 1.0]);
    time.storage.shuffle = true;
    image.datasets.push(time);
    image
        .datasets
        .push(series("Unsteady Time Series/Time", [0.0, 0.5, 1.0]));
    image
}

/// Rewrites the one shuffled dataset's filter pipeline (version 2 message: shuffle with element
/// size 4, then deflate level 1) to two deflate level 1 filters, then refreshes the checksum of
/// the version 2 object header that holds it (`OHDR`, flags, two 16-bit phase-change values, a
/// 32-bit body size at offset 10, the body, the checksum).
fn two_deflate_filters(bytes: &mut [u8]) {
    const SHUFFLE_DEFLATE: [u8; 22] = [
        2, 2, 2, 0, 1, 0, 1, 0, 4, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0,
    ];
    const DEFLATE_DEFLATE: [u8; 22] = [
        2, 2, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0,
    ];
    let found: Vec<usize> = bytes
        .windows(SHUFFLE_DEFLATE.len())
        .enumerate()
        .filter(|(_, window)| *window == SHUFFLE_DEFLATE)
        .map(|(at, _)| at)
        .collect();
    assert_eq!(
        found.len(),
        1,
        "one shuffle and deflate pipeline in the file"
    );
    let at = found[0];
    bytes[at..at + DEFLATE_DEFLATE.len()].copy_from_slice(&DEFLATE_DEFLATE);
    let start = bytes[..at]
        .windows(4)
        .rposition(|window| window == b"OHDR")
        .expect("the object header holding the pipeline");
    let body = u32::from_le_bytes(
        bytes[start + 10..start + 14]
            .try_into()
            .expect("four bytes"),
    );
    let end = start + 14 + body as usize;
    assert!(at < end, "the pipeline lies inside the header found");
    let sum = hdf5_reader::checksum::jenkins_lookup3(&bytes[start..end]);
    bytes[end..end + 4].copy_from_slice(&sum.to_le_bytes());
}

#[test]
fn strip_results_drops_the_run_groups_without_decoding_them() {
    let input = scratch("native.p04.hdf");
    let output = scratch("native.p04.tmp.hdf");
    write_new(&plan_with_run_products(), &input).expect("write the fixture");
    let mut bytes = std::fs::read(&input).expect("read the fixture");
    two_deflate_filters(&mut bytes);
    std::fs::write(&input, &bytes).expect("rewrite the fixture");

    // The fixture reproduces the natives' failure: a full read stops on the dataset.
    let refusal = read_image(&input)
        .expect_err("a full read stops")
        .to_string();
    assert!(
        refusal.contains(
            "DSS Time Series/Time: unsupported filter pipeline (filter 1, client data [1])"
        ),
        "{refusal}"
    );

    let result = common::cli()
        .arg("strip-results")
        .arg(&input)
        .arg(&output)
        .output()
        .expect("start fast-unsteady");
    assert_eq!(
        result.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );

    let stripped = read_image(&output).expect("read the stripped file");
    let mut groups = top_level_groups(&stripped);
    groups.sort();
    assert_eq!(groups, ["Event Conditions", "Geometry", "Plan Data"]);
    for group in RUN_PRODUCT_GROUPS {
        let prefix = format!("{group}/");
        assert!(
            stripped
                .datasets
                .iter()
                .all(|dataset| !dataset.name.starts_with(&prefix)),
            "{group} datasets were copied"
        );
    }
    assert!(
        stripped
            .datasets
            .iter()
            .any(|dataset| dataset.name == "Geometry/Elevation"),
        "the kept datasets are copied"
    );
    assert!(stripped.attrs.iter().any(|attr| attr.name == "File Type"));
    std::fs::remove_file(input).expect("remove the fixture");
    std::fs::remove_file(output).expect("remove the output");
}
