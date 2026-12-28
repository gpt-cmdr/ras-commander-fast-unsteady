//! A precipitation hydrograph on a 2D flow area is refused by key.
//!
//! The HDF holds the boundary as `Event Conditions/Unsteady/Boundary Conditions/Precipitation
//! Hydrographs/2D: <area>`, an N x 2 float32 table whose `Data Type` attribute is `PER-CUM`, with
//! no `Meteorology` group. The capability report names it through `bc.unsupported_type`, and the
//! solve is not attempted. The bundle here is built in a scratch folder from nothing but those
//! group and dataset names; no retained project data is read.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::capability::{self, Support};
use fast_unsteady_h5::build::{attr_f32, attr_i32, attr_str, f32_dataset};
use fast_unsteady_h5::{File, write_new};
use std::path::PathBuf;

const RELEASE: &str = "HEC-RAS 7.0.2 October 2026";
const SHORT_ID: &str = "SYNTH";
const BC_ROOT: &str = "Event Conditions/Unsteady/Boundary Conditions";

/// A scratch folder that is emptied when the test ends, pass or fail.
struct Scratch {
    dir: PathBuf,
    files: Vec<PathBuf>,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "fu-precip-hydrograph-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch folder");
        Self {
            dir,
            files: Vec::new(),
        }
    }

    fn write(&mut self, file_name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.dir.join(file_name);
        std::fs::write(&path, bytes).expect("write scratch file");
        self.files.push(path.clone());
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for file in &self.files {
            let _ = std::fs::remove_file(file);
        }
        let _ = std::fs::remove_dir(&self.dir);
    }
}

/// The smallest plan HDF the bundle reader accepts: a completed 1D finite-difference unsteady
/// run on the 7.0 rule set, plus one boundary-condition dataset named `dataset` inside the
/// boundary-condition group `bc_group`.
fn plan_hdf(bc_group: &str, dataset: &str, data_type: &str) -> File {
    let mut file = File {
        attrs: vec![
            attr_str("File Type", "HEC-RAS Results"),
            attr_str("File Version", RELEASE),
            attr_str("Units System", "US Customary"),
        ],
        ..Default::default()
    };
    file.group_attrs.push((
        "Plan Data/Plan Information".into(),
        vec![
            attr_str("Plan Name", "Synthetic"),
            attr_str("Plan ShortID", SHORT_ID),
            attr_str("Geometry Filename", "Synth.g01"),
            attr_str("Simulation Start Time", "01JAN2020 00:00:00"),
            attr_str("Simulation End Time", "01JAN2020 06:00:00"),
            attr_str("Computation Time Step Base", "1MIN"),
            attr_str("Base Output Interval", "1HOUR"),
        ],
    ));
    file.group_attrs.push((
        "Plan Data/Plan Parameters".into(),
        vec![
            attr_str("1D Methodology", "Finite Difference"),
            attr_f32("1D Theta", 1.0),
            attr_i32("1D Cores", 1),
        ],
    ));
    file.group_attrs.push((
        "Geometry".into(),
        vec![attr_str("Complete Geometry", "True")],
    ));
    file.group_attrs
        .push(("Geometry/GeomPreprocess".into(), Vec::new()));
    file.group_attrs.push((
        "Event Conditions".into(),
        vec![attr_str("Completed Successfully", "True")],
    ));
    file.group_attrs.push((BC_ROOT.into(), Vec::new()));
    file.group_attrs.push((
        "Event Conditions/Unsteady/Initial Conditions".into(),
        vec![attr_str("Startup Mode", "Computed")],
    ));
    file.datasets.push(f32_dataset(
        &format!("{BC_ROOT}/{bc_group}/{dataset}"),
        &[4, 2],
        &[0.0, 0.0, 1.0, 0.25, 2.0, 0.5, 3.0, 0.0],
        vec![attr_str("Data Type", data_type)],
    ));
    file
}

/// Writes the plan HDF and the two sidecars the reader identifies, then opens the bundle.
fn open_bundle(scratch: &mut Scratch, file: &File) -> Bundle {
    let hdf = scratch.dir.join("Synth.p01.tmp.hdf");
    write_new(file, &hdf).expect("write scratch HDF");
    scratch.files.push(hdf.clone());
    scratch.write(
        "Synth.b01",
        format!(
            "{RELEASE}\r\nInitial Conditions Flow Information\r\n1\r\n\
             Project Title, Plan Title and Plan ShortID\r\nSynth\r\nSynthetic\r\n{SHORT_ID}\r\n"
        )
        .as_bytes(),
    );
    scratch.write(
        "Synth.x01",
        format!("{RELEASE}\r\nSection - Arrays Sizes\r\n{SHORT_ID}\r\n 1 2\r\n").as_bytes(),
    );
    Bundle::open(&hdf, None).unwrap_or_else(|e| panic!("{}: {e}", hdf.display()))
}

#[test]
fn a_precipitation_hydrograph_on_a_2d_area_is_refused_by_key() {
    let mut scratch = Scratch::new("refused");
    let file = plan_hdf("Precipitation Hydrographs", "2D: Area 1", "PER-CUM");
    let bundle = open_bundle(&mut scratch, &file);
    let report = capability::assess(&bundle).expect("assess the scratch bundle");

    let refused: Vec<_> = report
        .refusals()
        .filter(|f| f.key == "bc.unsupported_type")
        .collect();
    assert_eq!(
        refused.len(),
        1,
        "refusals: {:?}",
        report.refusals().collect::<Vec<_>>()
    );
    assert_eq!(
        refused[0].detail,
        "1 boundary condition(s) of type 'Precipitation Hydrographs'"
    );
    assert!(matches!(refused[0].support, Support::Refused { .. }));
    assert!(
        !report.is_supported(),
        "a plan carrying a precipitation hydrograph must not be reported as supported"
    );
}

#[test]
fn the_same_bundle_with_a_flow_hydrograph_is_not_refused_for_its_type() {
    // The control: the bundle is otherwise identical, so the refusal above comes from the
    // boundary-condition type and from nothing else in the scratch bundle.
    let mut scratch = Scratch::new("control");
    let file = plan_hdf("Flow Hydrographs", "Reach: Synthetic River", "INST-VAL");
    let bundle = open_bundle(&mut scratch, &file);
    let report = capability::assess(&bundle).expect("assess the scratch bundle");

    assert!(
        report.refusals().all(|f| f.key != "bc.unsupported_type"),
        "refusals: {:?}",
        report.refusals().collect::<Vec<_>>()
    );
}

fn area_plan() -> File {
    area_plan_with_ordinates(&[0.0, 0.0, 0.01, 0.25, 0.02, 0.5, 0.03, 0.0])
}

fn area_plan_with_ordinates(ordinates: &[f32]) -> File {
    let mut file = plan_hdf("Precipitation Hydrographs", "2D: Area 1", "PER-CUM");
    let settings = &mut file
        .group_attrs
        .iter_mut()
        .find(|(path, _)| path == "Plan Data/Plan Parameters")
        .unwrap()
        .1;
    settings.extend([
        attr_str("2D Only", "True"),
        attr_str("2D Equation Set", "Diffusion Wave"),
    ]);
    file.datasets[0] = f32_dataset(
        &format!("{BC_ROOT}/Precipitation Hydrographs/2D: Area 1"),
        &[ordinates.len() as u64 / 2, 2],
        ordinates,
        vec![
            attr_str("Data Type", "PER-CUM"),
            attr_str("2D Flow Area", "Area 1"),
            attr_str("Interval", "Days"),
            attr_str("Start Date", "01JAN2020 00:00:00"),
        ],
    );
    file
}

fn area_report(scratch: &mut Scratch, file: &File) -> capability::CapabilityReport {
    let bundle = open_bundle(scratch, file);
    capability::assess_admitting(
        &bundle,
        capability::Forms::default(),
        capability::Admissions {
            precipitation_hydrograph: true,
            ..capability::Admissions::default()
        },
    )
    .expect("assess area precipitation")
}

#[test]
fn the_opt_in_admits_one_area_precipitation_record() {
    let mut scratch = Scratch::new("area-opt-in");
    let file = area_plan();
    let report = area_report(&mut scratch, &file);
    let feature = report
        .features
        .iter()
        .find(|f| f.key == fast_unsteady_bundle::precipitation_hydrograph::KEY)
        .expect("area precipitation capability");
    assert_eq!(feature.support, Support::Supported);
    assert!(report.refusals().all(|f| f.key != "bc.unsupported_type"));
}

#[test]
fn the_opt_in_reads_a_dry_first_period_ending_after_time_zero() {
    let mut scratch = Scratch::new("dry-first-period");
    let file = area_plan_with_ordinates(&[0.01, 0.0, 0.02, 0.25]);
    let report = area_report(&mut scratch, &file);
    assert!(report.features.iter().any(|feature| {
        feature.key == fast_unsteady_bundle::precipitation_hydrograph::KEY
            && feature.support == Support::Supported
    }));
}

#[test]
fn a_short_regular_area_record_keeps_its_wet_final_bin() {
    for label in ["PER-CUM", "INST-VAL"] {
        let mut scratch = Scratch::new(label);
        let mut file = area_plan_with_ordinates(&[0.0, 0.0, 0.01, 0.25, 0.02, 0.5]);
        file.datasets[0].attrs[0] = attr_str("Data Type", label);
        let bundle = open_bundle(&mut scratch, &file);
        let record = fast_unsteady_bundle::precipitation_hydrograph::read(&bundle)
            .unwrap()
            .unwrap();
        assert_eq!(record.ordinates.last(), Some(&[0.02, 0.5]));
    }
}

#[test]
fn the_opt_in_reads_a_regular_record_with_a_wet_first_ordinate() {
    for (label, ordinates) in [
        ("wet-one-interval-late", [0.01, 0.25, 0.02, 0.25]),
        ("wet-time-zero", [0.0, 0.25, 0.01, 0.25]),
        ("wet-two-intervals-late", [0.02, 0.25, 0.03, 0.25]),
    ] {
        let mut scratch = Scratch::new(label);
        let file = area_plan_with_ordinates(&ordinates);
        let report = area_report(&mut scratch, &file);
        assert!(
            report.features.iter().any(|feature| {
                feature.key == fast_unsteady_bundle::precipitation_hydrograph::KEY
                    && feature.support == Support::Supported
            }),
            "{label}"
        );
    }
}

/// The first ordinate's depth is dropped as HEC-RAS 7.0.2 drops it, with a warning when it is wet
/// and none when it is dry; a plan without a record gives none either.
#[test]
fn a_wet_first_ordinate_warns_and_a_dry_one_does_not() {
    for (label, ordinates, warns) in [
        ("warn-wet-one-interval-late", [0.01, 0.25, 0.02, 0.25], true),
        ("warn-wet-time-zero", [0.0, 0.25, 0.01, 0.25], true),
        ("warn-dry-time-zero", [0.0, 0.0, 0.01, 0.25], false),
        ("warn-dry-one-interval-late", [0.01, 0.0, 0.02, 0.25], false),
    ] {
        let mut scratch = Scratch::new(label);
        let bundle = open_bundle(&mut scratch, &area_plan_with_ordinates(&ordinates));
        let warnings = fast_unsteady_bundle::precipitation_hydrograph::warnings(&bundle);
        assert_eq!(warnings.len(), usize::from(warns), "{label}: {warnings:?}");
        if warns {
            assert!(warnings[0].contains("\"Area 1\""), "{label}: {warnings:?}");
            assert!(warnings[0].contains("0.25 in"), "{label}: {warnings:?}");
        }
    }
    let mut scratch = Scratch::new("warn-no-record");
    let mut file = area_plan();
    file.datasets.clear();
    let bundle = open_bundle(&mut scratch, &file);
    assert!(fast_unsteady_bundle::precipitation_hydrograph::warnings(&bundle).is_empty());
}

#[test]
fn the_opt_in_refuses_an_ambiguous_first_period() {
    for (label, day, depth) in [
        ("negative-depth", 0.02, -0.25),
        ("negative-time", -0.01, 0.0),
    ] {
        let mut scratch = Scratch::new(label);
        let file = area_plan_with_ordinates(&[day, depth, day + 0.01, 0.25]);
        let report = area_report(&mut scratch, &file);
        assert!(
            report.refusals().any(|feature| {
                feature.key == fast_unsteady_bundle::precipitation_hydrograph::OUT_OF_SCOPE
            }),
            "{label}"
        );
    }
}

#[test]
fn the_opt_in_refuses_a_duplicate_area_precipitation_record() {
    let mut scratch = Scratch::new("area-duplicate");
    let mut file = area_plan();
    file.datasets.push(f32_dataset(
        &format!("{BC_ROOT}/Precipitation Hydrographs/2D: Area 1 duplicate"),
        &[2, 2],
        &[0.0, 0.0, 0.02, 0.5],
        vec![attr_str("2D Flow Area", "Area 1")],
    ));
    let report = area_report(&mut scratch, &file);
    assert!(
        report
            .refusals()
            .any(|f| f.key == fast_unsteady_bundle::precipitation_hydrograph::OUT_OF_SCOPE)
    );
}

#[test]
fn the_opt_in_refuses_an_empty_precipitation_group() {
    let mut scratch = Scratch::new("area-empty");
    let mut file = area_plan();
    file.datasets.clear();
    file.group_attrs
        .push((format!("{BC_ROOT}/Precipitation Hydrographs"), Vec::new()));
    let report = area_report(&mut scratch, &file);
    assert!(
        report
            .refusals()
            .any(|f| f.key == fast_unsteady_bundle::precipitation_hydrograph::OUT_OF_SCOPE)
    );
}
