//! HEC-RAS 7.0.2 reads the computation and mapping intervals from the `.b##`, not from the plan
//! HDF. A merged deck that said 5MIN in the HDF and 4MIN in the `.b01` once ran on 5MIN here.

#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{INFORMATION, Scratch, plan, set, text, wave, write_plan};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::attr_str;
use std::path::Path;

const TIME: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Time";
const STEPS: &str = "Results/Unsteady/Output/Output Blocks/Computation Block/Global/Time";
/// The record HEC-RAS writes under `Computation Level Output`, up to its last field.
const RECORD: &str = "Computation Level Output\r\n       F-3.4E+38 3.4E+38       F       F\
                      \x20      F       F       F       F       F       F       F";

/// Puts `step` and `mapping` in the `.b01` beside `plan`.
fn intervals(plan: &Path, step: &str, mapping: &str) {
    let path = plan.with_file_name("Channel.b01");
    let old = std::fs::read_to_string(&path).unwrap();
    let new = old.replace("= 30SEC", &format!("= {step}"));
    std::fs::write(&path, format!("{new}{RECORD}{mapping:>8}\r\n")).unwrap();
}

/// Exit code, stderr, and the numbers of output rows and computation rows.
fn solve(plan: &Path, out: &Path) -> (Option<i32>, String, Option<[u64; 2]>) {
    let done = common::cli()
        .args(["solve", text(plan), "--out", text(out), "--solver", "faer"])
        .output()
        .unwrap();
    let rows = out.exists().then(|| {
        let h5 = H5::open(out).unwrap();
        [TIME, STEPS].map(|path| h5.shape(path).unwrap().unwrap()[0])
    });
    let stderr = String::from_utf8_lossy(&done.stderr).into_owned();
    (done.status.code(), stderr, rows)
}

#[test]
fn the_boundary_sidecar_sets_both_intervals() {
    let scratch = Scratch::new("sidecar-intervals");
    let mut file = plan(&wave(500.0));
    let [as_written, agreeing] = ["plan", "agreeing"].map(|n| write_plan(&scratch.path(n), &file));
    intervals(&agreeing, "30SEC", "10MIN");
    let (_, stderr, before) = solve(&as_written, &scratch.path("before.hdf"));
    assert!(!stderr.contains("HEC-RAS reads"), "{stderr}");
    let [rows, steps] = before.unwrap();
    // The same intervals in both files: nothing to say, nothing changes.
    let (_, stderr, same) = solve(&agreeing, &scratch.path("same.hdf"));
    assert!(!stderr.contains("HEC-RAS reads"), "{stderr}");
    assert_eq!(same, before);

    // The plan HDF still says 30SEC and 10MIN: twice the rows, half the steps.
    let stale = write_plan(&scratch.path("stale"), &file);
    intervals(&stale, "1MIN", "5MIN");
    let (_, stderr, found) = solve(&stale, &scratch.path("stale.hdf"));
    for said in [
        "the computation interval is 1MIN in Channel.b01 and 30SEC in the plan HDF",
        "the mapping interval is 5MIN in Channel.b01 and 10MIN in the plan HDF",
    ] {
        assert!(stderr.contains(said), "{stderr}");
    }
    assert_eq!(found, Some([2 * (rows - 1) + 1, (steps - 1) / 2 + 1]));

    // The result is the one of a plan whose HDF agrees with that `.b01`.
    set(
        &mut file,
        INFORMATION,
        attr_str("Base Output Interval", "5MIN"),
    );
    set(
        &mut file,
        INFORMATION,
        attr_str("Computation Time Step Base", "1MIN"),
    );
    let clean = write_plan(&scratch.path("clean"), &file);
    intervals(&clean, "1MIN", "5MIN");
    assert_eq!(solve(&clean, &scratch.path("clean.hdf")).2, found);
    let [a, b] = ["stale.hdf", "clean.hdf"].map(|name| {
        let h5 = H5::open(&scratch.path(name)).unwrap();
        let area = format!(
            "{}/2D Flow Areas/{}/Water Surface",
            TIME.trim_end_matches("/Time"),
            "Mesh"
        );
        h5.f32_array(&area).unwrap()
    });
    assert_eq!(a, b);
}

#[test]
fn a_blank_mapping_interval_is_refused() {
    let scratch = Scratch::new("blank-mapping-interval");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    intervals(&plan, "30SEC", "");
    let (code, stderr, rows) = solve(&plan, &scratch.path("out.hdf"));
    assert!(!matches!(code, Some(0 | 4)), "{code:?}");
    assert_eq!(rows, None);
    assert!(stderr.contains("the mapping interval"), "{stderr}");
}
