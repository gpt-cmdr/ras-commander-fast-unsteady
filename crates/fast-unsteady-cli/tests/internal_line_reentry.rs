//! A line can leave a cell and re-enter it. Its intervals stay separate in both output blocks.
#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{
    INTERNAL_LINE_KEY, PARAMETERS, SWE_KEY, Scratch, plan, set, swe, text, text_attr, write_plan,
};
use fast_unsteady_bundle::hdf::{H5, Value};
use std::path::Path;

const BLOCKS: &str = "Results/Unsteady/Output/Output Blocks";
const AREA: &str = "Unsteady Time Series/2D Flow Areas/Mesh";

fn solve(dir: &Path, elm: bool, rules: &str, intervals: &[(i32, f32, f32)]) -> H5 {
    let mut file = plan(&[50., 60., 70., 80., 90.]);
    if elm {
        swe(&mut file);
    }
    set(
        &mut file,
        PARAMETERS,
        text_attr("HDF Additional Output Variables", "Face Flow"),
    );
    // At 20 cfs both splits give exactly 13 and 7 cfs in binary32.
    channel::internal_lines_with_intervals(&mut file, &[("Mid", 20., 100.)], intervals);
    let input = write_plan(dir, &file);
    let out = dir.join("out.hdf");
    let mut cmd = common::cli();
    cmd.args([
        "solve",
        text(&input),
        "--out",
        text(&out),
        "--threads",
        "1",
        "--solver",
        "faer",
        "--ruleset",
        rules,
    ]);
    if rules != "6.6" {
        cmd.args(["--allow-unqualified-feature", INTERNAL_LINE_KEY]);
    }
    if elm {
        cmd.args(["--allow-unqualified-feature", SWE_KEY]);
    }
    let done = cmd.output().unwrap();
    assert!(
        matches!(done.status.code(), Some(0 | 4)),
        "{}\n{}",
        String::from_utf8_lossy(&done.stdout),
        String::from_utf8_lossy(&done.stderr)
    );
    if rules == "6.6" {
        assert!(String::from_utf8_lossy(&done.stderr).contains("reports the cell total"));
    }
    H5::open(&out).unwrap()
}

fn check_line(h: &H5, block: &str, ids: &[i64], flows: &[f32]) -> Vec<f32> {
    let root = format!("{BLOCKS}/{block}/{AREA}/Boundary Conditions/Mid");
    let read = |suffix: &str, attr: &str| {
        let path = format!("{root} - {suffix}");
        assert_eq!(h.attrs(&path).unwrap()[attr], Value::Ints(ids.to_vec()));
        let (shape, values) = h.f32_array(&path).unwrap();
        assert_eq!(shape[1], ids.len() as u64);
        assert!(shape[0] > 1);
        values
    };
    let (_, totals) = h.f32_array(&root).unwrap();
    let q = read("Flow per Cell", "Cells");
    let stages = read("Stage per Face", "Faces");
    assert_eq!(q.len(), stages.len());
    assert_eq!(totals.len() * ids.len(), q.len() * 2);
    for (row, total) in q
        .chunks_exact(ids.len())
        .zip(totals.as_chunks::<2>().0)
        .skip(1)
    {
        assert_eq!(total[1], 20.0);
        assert_eq!(row, flows);
    }
    stages
}

#[test]
fn repeated_intervals_add_to_the_same_cell_on_dw_and_swe_elm() {
    let scratch = Scratch::new("reentry");
    for (elm, rules) in [(false, "6.6"), (false, "7.0"), (true, "7.0")] {
        let split = solve(
            &scratch.path(&format!("split-{elm}-{rules}")),
            elm,
            rules,
            &[(0, 0., 25.), (1, 25., 60.), (0, 60., 100.)],
        );
        let merged = solve(
            &scratch.path(&format!("merged-{elm}-{rules}")),
            elm,
            rules,
            &[(0, 0., 65.), (1, 65., 100.)],
        );
        for field in ["Water Surface", "Face Flow"] {
            let path = format!("{BLOCKS}/Base Output/{AREA}/{field}");
            let bits = |h: &H5| {
                let (shape, data) = h.f32_array(&path).unwrap();
                assert!(data.iter().any(|&v| v != 0.0));
                (
                    shape,
                    data.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                )
            };
            assert_eq!(bits(&split), bits(&merged), "SWE-ELM={elm}, {field}");
        }
        for block in ["Base Output", "DSS Hydrograph Output"] {
            let a = check_line(&split, block, &[0, 1, 0], &[5., 7., 8.]);
            let b = check_line(&merged, block, &[0, 1], &[13., 7.]);
            assert_eq!(a.len() * 2, b.len() * 3);
            for (s, m) in a.as_chunks::<3>().0.iter().zip(b.as_chunks::<2>().0) {
                assert_eq!(s, &[m[0], m[1], m[0]]);
            }
        }
    }
}
