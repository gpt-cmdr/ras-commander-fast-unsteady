//! `early-check` reads a plan HEC-RAS has not prepared: its text and the geometry HDF beside it.
//! Exit 3 names something no solver runs, exit 0 says only that nothing was found, and exit 2 is
//! for a file that is no plan. It writes nothing.

mod common;

use fast_unsteady_h5::build::{compound_strings_dataset, f32_dataset};
use fast_unsteady_h5::{File, write_new};
use serde_json::Value;
use std::path::{Path, PathBuf};

const AREA: &str = "Geometry/2D Flow Areas/Area";

/// The flow file of a plan without rain, and of one with a storm.
const DRY: &str = "Precipitation Mode=Disable\r\n";
const STORM: &str = "Precipitation Mode=Enable\r\n";

/// The text of a HEC-RAS 6.6 plan with this 2D equation set: 0 is diffusion wave, 1 SWE-ELM.
fn plan_text(equation: u8) -> String {
    format!(
        "Program Version=6.60\r\nGeom File=g01\r\nFlow File=u01\r\nUNET D2 Equation= {equation}\r\n"
    )
}

/// A SWE-ELM plan without rain. `write_geometry` gives its one area an impervious layer and no
/// loss layer.
fn project(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fu-early-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("M.p01"), plan_text(1)).unwrap();
    std::fs::write(dir.join("M.u01"), DRY).unwrap();
    std::fs::write(dir.join("M.g01"), "Geom Title=G\r\n").unwrap();
    dir
}

fn write_geometry(dir: &Path) {
    let layer = format!("{AREA}/Percent Impervious");
    let mut file = File::default();
    for path in ["Geometry", "Geometry/2D Flow Areas", AREA, &layer] {
        file.group_attrs.push((path.into(), Vec::new()));
    }
    let values = format!("{layer}/Percent Impervious");
    file.datasets
        .push(f32_dataset(&values, &[1], &[20.0], Vec::new()));
    let rows = [vec!["Area".to_owned()]];
    file.datasets.push(compound_strings_dataset(
        "Geometry/2D Flow Areas/Attributes",
        &[("Name", 16)],
        &rows,
    ));
    write_new(&file, &dir.join("M.g01.hdf")).unwrap();
}

/// The exit code, the report and what went to stderr.
fn check(plan: &Path, more: &[&str]) -> (Option<i32>, Value, String) {
    let mut cli = common::cli();
    let out = cli.arg("early-check").arg(plan).args(more).output();
    let out = out.expect("start fast-unsteady");
    let report = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.code(), report, said)
}

#[test]
fn a_refused_plan_exits_3_and_names_the_rule() {
    let dir = project("refused");
    let plan = dir.join("M.p01");
    let (code, report, said) = check(&plan, &[]);
    assert_eq!(code, Some(0), "{said}");
    assert_eq!(report["schema"], "fast-unsteady-early-check/v1");
    assert_eq!(report["verdict"], "nothing_found");
    assert_eq!(report["geometry_hdf"], Value::Null);
    let why = report["not_checked"][0].as_str().unwrap();
    assert!(why.contains("M.g01.hdf"), "{why}");

    write_geometry(&dir);
    let before = std::fs::read_dir(&dir).unwrap().count();
    let (code, report, said) = check(&plan, &[]);
    assert_eq!(code, Some(3), "{said}");
    assert_eq!(report["verdict"], "refused");
    assert_eq!(report["ruleset"], "hecras_6_6");
    assert_eq!(report["not_checked"], serde_json::json!([]));
    let refusals = report["refusals"].as_array().unwrap();
    assert_eq!(refusals.len(), 1);
    assert_eq!(refusals[0]["key"], "geometry.2d_percent_impervious");
    assert_eq!(refusals[0]["support"], "refused");
    assert!(refusals[0]["detail"].as_str().unwrap().starts_with("Area:"));

    // The layer is left out of a SWE-ELM plan without rain under the 7.0 rules only.
    let (code, report, said) = check(&plan, &["--ruleset", "7.0"]);
    assert_eq!(code, Some(0), "{said}");
    assert_eq!(report["ruleset"], "hecras_7_0");
    assert_eq!(report["verdict"], "nothing_found");

    // On diffusion wave the 6.6 rules leave it out as well, unless there is rain.
    std::fs::write(&plan, plan_text(0)).unwrap();
    for (flow, exit, verdict) in [(DRY, 0, "nothing_found"), (STORM, 3, "refused")] {
        std::fs::write(dir.join("M.u01"), flow).unwrap();
        let (code, report, said) = check(&plan, &[]);
        assert_eq!(code, Some(exit), "{said}");
        assert_eq!(report["ruleset"], "hecras_6_6");
        assert_eq!(report["verdict"], verdict);
    }
    let after = std::fs::read_dir(&dir).unwrap().count();
    assert_eq!(before, after, "nothing is written");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_file_that_is_no_plan_exits_2() {
    let dir = project("no-plan");
    for (name, says) in [("M.g01", "is not a HEC-RAS plan file"), ("M.p09", "M.p09")] {
        let (code, report, said) = check(&dir.join(name), &[]);
        assert_eq!(code, Some(2), "{said}");
        assert!(report.is_null() && said.contains(says), "{said}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
