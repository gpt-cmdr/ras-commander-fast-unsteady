//! `solve --physics swe-sx` on a plan with rain: the rain reaches the ground, or nothing is written.

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{ACCOUNT, RAIN, Scratch, plan, saved_depth, saved_rows, text, wave, write_plan};
use fast_unsteady_h5::File;
use fast_unsteady_h5::build::attr_f32;
use serde_json::Value;

fn solve(dir: &Scratch, name: &str, change: impl Fn(&mut File)) -> (Option<i32>, Value, bool) {
    let mut file = plan(&wave(100.0));
    saved_rows(&mut file, &[0.0, 2.0, 4.0]);
    change(&mut file);
    let input = write_plan(&dir.path(name), &file);
    let out = dir.path(&format!("{name}.hdf"));
    let grant = ["--allow-unqualified-feature", "physics.swe_sx"];
    let run = common::cli()
        .args(["solve", text(&input), "--physics", "swe-sx"])
        .args(grant)
        .args(["--out", text(&out)])
        .output()
        .unwrap();
    let receipt = serde_json::from_slice(&run.stdout).unwrap_or_else(|e| {
        panic!("{e}: {}", String::from_utf8_lossy(&run.stderr));
    });
    (run.status.code(), receipt, out.exists())
}

fn rain(file: &mut File) {
    file.group_attrs.push((RAIN.into(), Vec::new()));
    let booked = attr_f32("Precip Excess (acre feet)", 0.5);
    file.group_attrs.push((ACCOUNT.into(), vec![booked]));
}

#[test]
fn a_run_without_its_rain_is_refused_and_writes_nothing() {
    let dir = Scratch::new("mode2-dry");
    let fallen = "Cell Cumulative Precipitation Depth";
    let zeros = |f: &mut File| {
        rain(f);
        saved_depth(f, fallen, &[0.0; 3]);
    };
    for (name, change) in [("missing", &rain as &dyn Fn(&mut File)), ("zeros", &zeros)] {
        let (code, receipt, written) = solve(&dir, name, change);
        assert_eq!(code, Some(3), "{name}: {receipt}");
        assert_eq!(receipt["verdict"], "refused");
        assert_eq!(receipt["output_written"], false);
        let detail = receipt["detail"].as_str().unwrap();
        assert!(detail.contains("rain"), "{detail}");
        assert!(!written, "{name}");
    }
}

#[test]
fn the_receipt_names_the_rain_and_the_levels() {
    let dir = Scratch::new("mode2-rain");
    let (code, receipt, written) = solve(&dir, "none", |_| {});
    assert_eq!((code, written), (Some(0), true), "{receipt}");
    assert_eq!(receipt["rain_forcing"], "none");
    assert_eq!(receipt["l_max"], 5);
    assert_eq!(receipt["f_cfl"], 0.7);
    for (name, depth) in [
        ("net-excess", "Cell Cumulative Excess Depth"),
        (
            "lossless-precipitation",
            "Cell Cumulative Precipitation Depth",
        ),
    ] {
        let (code, receipt, written) = solve(&dir, name, |f| {
            rain(f);
            saved_depth(f, depth, &[0.0, 0.6, 1.2]);
        });
        assert_eq!((code, written), (Some(0), true), "{receipt}");
        assert_eq!(receipt["rain_forcing"], name);
        // 1.2 in on 20 cells of 100 ft by 100 ft.
        let source = receipt["run"]["each"][0]["source_in"].as_f64().unwrap();
        assert!((source - 20_000.0).abs() < 0.1, "{source} ft3 of rain");
    }
}
