//! Agreement between capability assessment and direct 2D model reading on boundary-sidecar
//! roughness switches, duplicate blocks, absent headings, and non-UTF-8 bytes.

use fast_unsteady_2d::model::Model;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::capability::assess;
use fast_unsteady_bundle::sidecar::{
    FLOW_ROUGHNESS_KEY, ROUGHNESS_FLAG_TITLE, ROUGHNESS_FLAGS_UNREADABLE_KEY,
    SEASONAL_ROUGHNESS_KEY,
};
use fast_unsteady_h5::build::{attr_f32, attr_i32, attr_str};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempBundle {
    dir: PathBuf,
    bundle: Bundle,
}

impl Drop for TempBundle {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn build_2d_bundle(b_bytes: &[u8]) -> TempBundle {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("fu-2d-roughness-{}-{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let release = "HEC-RAS 7.0.2 October 2026";
    let hdf_path = dir.join("Synth2D.p01.tmp.hdf");
    let mut image = fast_unsteady_h5::File {
        attrs: vec![
            attr_str("File Type", "HEC-RAS Results"),
            attr_str("File Version", release),
            attr_str("Units System", "US Customary"),
        ],
        ..Default::default()
    };
    image.group_attrs.push((
        "Plan Data/Plan Information".into(),
        vec![
            attr_str("Plan Name", "Plan 01"),
            attr_str("Plan ShortID", "SHORT"),
            attr_str("Plan Title", "Synthetic 2D Plan"),
            attr_str("Project Title", "Synthetic"),
            attr_str("Project Filename", "Synth2D.prj"),
            attr_str("Geometry Filename", "Synth2D.g01"),
            attr_str("Flow Filename", "Synth2D.u01"),
            attr_str("Simulation Start Time", "01Jan2026 00:00:00"),
            attr_str("Simulation End Time", "01Jan2026 01:00:00"),
            attr_str("Computation Time Step Base", "1MIN"),
            attr_str("Base Output Interval", "1MIN"),
        ],
    ));
    image.group_attrs.push((
        "Plan Data/Plan Parameters".into(),
        vec![
            attr_str("1D Methodology", "Finite Difference"),
            attr_f32("1D Theta", 1.0),
            attr_i32("1D Cores", 1),
            attr_str("2D Only", "True"),
        ],
    ));
    image.group_attrs.push((
        "Geometry".into(),
        vec![attr_str("Complete Geometry", "True")],
    ));
    image
        .group_attrs
        .push(("Geometry/GeomPreprocess".into(), vec![]));
    image.group_attrs.push((
        "Event Conditions".into(),
        vec![attr_str("Completed Successfully", "True")],
    ));
    image.group_attrs.push((
        "Event Conditions/Unsteady/Boundary Conditions".into(),
        vec![],
    ));
    image.group_attrs.push((
        "Event Conditions/Unsteady/Initial Conditions".into(),
        vec![attr_str("Startup Mode", "Computed")],
    ));
    fast_unsteady_h5::write_new(&image, &hdf_path).unwrap();

    std::fs::write(dir.join("Synth2D.b01"), b_bytes).unwrap();
    let x01 = format!("{release}\r\nSection - Arrays Sizes\r\nSHORT\r\n 0 0\r\n");
    std::fs::write(dir.join("Synth2D.x01"), x01).unwrap();

    let bundle = Bundle::open(&hdf_path, None).unwrap();
    TempBundle { dir, bundle }
}

fn boundary_sidecar(title_suffix: &[u8], tail: &[u8]) -> Vec<u8> {
    let mut bytes = b"HEC-RAS 7.0.2 October 2026\r\n\
Initial Conditions Flow Information\r\n\
 0\r\n\
Project Title, Plan Title and Plan ShortID\r\n\
Proj"
        .to_vec();
    bytes.extend_from_slice(title_suffix);
    bytes.extend_from_slice(b"\r\nPlan\r\nSHORT\r\n");
    bytes.extend_from_slice(tail);
    bytes
}

#[test]
fn capability_and_direct_2d_model_agree_on_non_utf8_duplicates_and_absent_heading() {
    // 1. Valid F F with unrelated non-UTF-8 byte in Project Title passes roughness check in both.
    let ok_bytes = boundary_sidecar(
        b" \xff Latin1",
        format!("{ROUGHNESS_FLAG_TITLE}\r\n       F       F\r\n       3       0  0.001\r\n")
            .as_bytes(),
    );
    let tb = build_2d_bundle(&ok_bytes);
    let report = assess(&tb.bundle).unwrap();
    assert!(
        !report.refusals().any(|f| matches!(
            f.key.as_str(),
            FLOW_ROUGHNESS_KEY | SEASONAL_ROUGHNESS_KEY | ROUGHNESS_FLAGS_UNREADABLE_KEY
        )),
        "capability unexpectedly refused valid F F with unrelated non-UTF-8 byte"
    );
    let err = Model::read(&tb.bundle).err().unwrap();
    assert!(
        !err.contains(FLOW_ROUGHNESS_KEY)
            && !err.contains(SEASONAL_ROUGHNESS_KEY)
            && !err.contains(ROUGHNESS_FLAG_TITLE)
            && !err.to_lowercase().contains("utf-8"),
        "direct 2D model spuriously rejected valid F F with unrelated non-UTF-8 byte: {err}"
    );

    // 2. Non-ASCII byte inside the switch record fails closed in both.
    let mut bad_switch = boundary_sidecar(
        b"",
        format!("{ROUGHNESS_FLAG_TITLE}\r\n       F       ").as_bytes(),
    );
    bad_switch.push(0xff);
    bad_switch.extend_from_slice(b"\r\n");
    let tb = build_2d_bundle(&bad_switch);
    let report = assess(&tb.bundle).unwrap();
    assert!(
        report
            .refusals()
            .any(|f| f.key == ROUGHNESS_FLAGS_UNREADABLE_KEY)
    );
    let err = Model::read(&tb.bundle).err().unwrap();
    assert!(err.contains(ROUGHNESS_FLAG_TITLE), "{err}");

    // 3. Duplicate block after initial F F fails closed in both.
    let dup = boundary_sidecar(
        b"",
        format!(
            "{ROUGHNESS_FLAG_TITLE}\r\n       F       F\r\n{ROUGHNESS_FLAG_TITLE}\r\n       T       T\r\n"
        )
        .as_bytes(),
    );
    let tb = build_2d_bundle(&dup);
    let report = assess(&tb.bundle).unwrap();
    assert!(
        report
            .refusals()
            .any(|f| f.key == ROUGHNESS_FLAGS_UNREADABLE_KEY)
    );
    let err = Model::read(&tb.bundle).err().unwrap();
    assert!(err.contains("more than once"), "{err}");

    // 4. Absent heading fails closed in both.
    let absent = boundary_sidecar(b"", b"");
    let tb = build_2d_bundle(&absent);
    let report = assess(&tb.bundle).unwrap();
    assert!(
        report
            .refusals()
            .any(|f| f.key == ROUGHNESS_FLAGS_UNREADABLE_KEY)
    );
    let err = Model::read(&tb.bundle).err().unwrap();
    assert!(err.contains(ROUGHNESS_FLAG_TITLE), "{err}");

    // 5. Enabled T F and F T fail in both.
    for (switches, key) in [
        ("       T       F", FLOW_ROUGHNESS_KEY),
        ("       F       T", SEASONAL_ROUGHNESS_KEY),
    ] {
        let enabled = boundary_sidecar(
            b"",
            format!("{ROUGHNESS_FLAG_TITLE}\r\n{switches}\r\n").as_bytes(),
        );
        let tb = build_2d_bundle(&enabled);
        let report = assess(&tb.bundle).unwrap();
        assert!(report.refusals().any(|f| f.key == key), "{switches:?}");
        let err = Model::read(&tb.bundle).err().unwrap();
        assert!(err.contains(key), "{switches:?}: {err}");
    }
}
