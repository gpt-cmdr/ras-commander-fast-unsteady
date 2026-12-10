//! End-to-end refusal coverage for FD1D restart, native-oracle, and coupled entry points.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::sidecar::{
    FLOW_ROUGHNESS_KEY, ROUGHNESS_FLAG_TITLE, ROUGHNESS_FLAGS_UNREADABLE_KEY,
    SEASONAL_ROUGHNESS_KEY,
};
use fast_unsteady_fd1d::initial::InitialState;
use fast_unsteady_fd1d::model::Model;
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

fn build_fd1d_bundle(startup_mode: &str, b_bytes: &[u8]) -> TempBundle {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("fu-fd1d-roughness-{}-{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let release = "HEC-RAS 7.0.2 October 2026";
    let hdf_path = dir.join("Synth.p01.tmp.hdf");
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
            attr_str("Plan Title", "Synthetic Plan"),
            attr_str("Project Title", "Synthetic"),
            attr_str("Project Filename", "Synth.prj"),
            attr_str("Geometry Filename", "Synth.g01"),
            attr_str("Flow Filename", "Synth.u01"),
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
        vec![attr_str("Startup Mode", startup_mode)],
    ));
    fast_unsteady_h5::write_new(&image, &hdf_path).unwrap();

    std::fs::write(dir.join("Synth.b01"), b_bytes).unwrap();
    let x01 = format!("{release}\r\nSection - Arrays Sizes\r\nSHORT\r\n 1 2\r\n");
    std::fs::write(dir.join("Synth.x01"), x01).unwrap();

    let bundle = Bundle::open(&hdf_path, None).unwrap();
    TempBundle { dir, bundle }
}

fn boundary_sidecar(tail: &[u8]) -> Vec<u8> {
    let mut bytes = b"HEC-RAS 7.0.2 October 2026\r\n\
Initial Conditions Flow Information\r\n\
 1\r\n\
   100.0       1\r\n\
Project Title, Plan Title and Plan ShortID\r\n\
Proj\r\n\
Plan\r\n\
SHORT\r\n"
        .to_vec();
    bytes.extend_from_slice(tail);
    bytes
}

fn roughness_block(switches: &str) -> Vec<u8> {
    boundary_sidecar(
        format!("{ROUGHNESS_FLAG_TITLE}\r\n{switches}\r\n       3       0  0.001\r\n").as_bytes(),
    )
}

fn assert_is_not_roughness_refusal(err: &fast_unsteady_fd1d::Refusal) {
    assert!(
        !matches!(
            err.feature.as_str(),
            FLOW_ROUGHNESS_KEY | SEASONAL_ROUGHNESS_KEY | ROUGHNESS_FLAGS_UNREADABLE_KEY
        ),
        "unexpected roughness refusal on control: {err}"
    );
}

#[test]
fn direct_fd1d_restart_refuses_enabled_malformed_duplicate_and_absent_roughness_flags() {
    for (switches, expected_key, expected_phase) in [
        ("       T       F", FLOW_ROUGHNESS_KEY, "P3"),
        ("       F       T", SEASONAL_ROUGHNESS_KEY, "P3"),
        ("       T       T", FLOW_ROUGHNESS_KEY, "P3"),
        (
            "       T       ?",
            ROUGHNESS_FLAGS_UNREADABLE_KEY,
            "unknown",
        ),
    ] {
        let tb = build_fd1d_bundle("Restart File", &roughness_block(switches));
        let refusal = Model::from_bundle(&tb.bundle, None)
            .err()
            .unwrap_or_else(|| panic!("restart {switches:?} must refuse"));
        assert_eq!(refusal.feature, expected_key, "{switches:?}");
        assert_eq!(refusal.planned_phase, expected_phase, "{switches:?}");
        assert!(!refusal.invalid, "{switches:?}: {refusal}");
        if switches == "       T       T" {
            assert!(
                refusal.detail.contains(FLOW_ROUGHNESS_KEY)
                    && refusal.detail.contains(SEASONAL_ROUGHNESS_KEY),
                "{}",
                refusal.detail
            );
        }
    }

    // Duplicate roughness block after an initial F F must fail closed.
    let mut duplicate = roughness_block("       F       F");
    duplicate
        .extend_from_slice(format!("{ROUGHNESS_FLAG_TITLE}\r\n       T       T\r\n").as_bytes());
    let tb = build_fd1d_bundle("Restart File", &duplicate);
    let refusal = Model::from_bundle(&tb.bundle, None).err().unwrap();
    assert_eq!(refusal.feature, ROUGHNESS_FLAGS_UNREADABLE_KEY);

    // Absent roughness block must fail closed.
    let tb = build_fd1d_bundle("Restart File", &boundary_sidecar(b""));
    let refusal = Model::from_bundle(&tb.bundle, None).err().unwrap();
    assert_eq!(refusal.feature, ROUGHNESS_FLAGS_UNREADABLE_KEY);

    // Non-ASCII byte inside the switch record must fail closed.
    let mut bad_switch =
        boundary_sidecar(format!("{ROUGHNESS_FLAG_TITLE}\r\n       F       ").as_bytes());
    bad_switch.push(0xff);
    bad_switch.extend_from_slice(b"\r\n");
    let tb = build_fd1d_bundle("Restart File", &bad_switch);
    let refusal = Model::from_bundle(&tb.bundle, None).err().unwrap();
    assert_eq!(refusal.feature, ROUGHNESS_FLAGS_UNREADABLE_KEY);

    // Control: F F passes the roughness check (even with unrelated non-UTF-8 bytes in title).
    let mut control = b"HEC-RAS 7.0.2 October 2026\r\n\
Initial Conditions Flow Information\r\n\
 1\r\n\
   100.0       1\r\n\
Project Title, Plan Title and Plan ShortID\r\n\
Proj \xff Latin1\r\n\
Plan\r\n\
SHORT\r\n"
        .to_vec();
    control.extend_from_slice(
        format!("{ROUGHNESS_FLAG_TITLE}\r\n       F       F\r\n       3       0  0.001\r\n")
            .as_bytes(),
    );
    let tb = build_fd1d_bundle("Restart File", &control);
    let err = Model::from_bundle(&tb.bundle, None).err().unwrap();
    assert_is_not_roughness_refusal(&err);
}

#[test]
fn direct_fd1d_native_oracle_and_coupled_refuse_roughness_flags_with_ff_controls() {
    let fake_oracle = PathBuf::from("nonexistent-oracle.p01.hdf");

    for (switches, expected_key, expected_phase) in [
        ("       T       F", FLOW_ROUGHNESS_KEY, "P3"),
        ("       F       T", SEASONAL_ROUGHNESS_KEY, "P3"),
        (
            "       T       ?",
            ROUGHNESS_FLAGS_UNREADABLE_KEY,
            "unknown",
        ),
    ] {
        let tb = build_fd1d_bundle("Computed", &roughness_block(switches));

        let model_refusal = Model::from_bundle(&tb.bundle, Some(&fake_oracle))
            .err()
            .unwrap_or_else(|| panic!("oracle Model::from_bundle {switches:?} must refuse"));
        assert_eq!(model_refusal.feature, expected_key, "{switches:?}");
        assert_eq!(model_refusal.planned_phase, expected_phase, "{switches:?}");

        let ic_refusal = InitialState::from_oracle(&tb.bundle, &fake_oracle, &[(0, 1)], 2)
            .err()
            .unwrap_or_else(|| panic!("InitialState::from_oracle {switches:?} must refuse"));
        assert_eq!(ic_refusal.feature, expected_key, "{switches:?}");
        assert_eq!(ic_refusal.planned_phase, expected_phase, "{switches:?}");

        let coupled_refusal = Model::from_coupled_bundle(&tb.bundle)
            .err()
            .unwrap_or_else(|| panic!("Model::from_coupled_bundle {switches:?} must refuse"));
        assert_eq!(coupled_refusal.feature, expected_key, "{switches:?}");
        assert_eq!(
            coupled_refusal.planned_phase, expected_phase,
            "{switches:?}"
        );
    }

    // Duplicate and absent blocks on oracle entry points.
    let mut duplicate = roughness_block("       F       F");
    duplicate
        .extend_from_slice(format!("{ROUGHNESS_FLAG_TITLE}\r\n       T       F\r\n").as_bytes());
    let tb = build_fd1d_bundle("Computed", &duplicate);
    assert_eq!(
        Model::from_bundle(&tb.bundle, Some(&fake_oracle))
            .err()
            .unwrap()
            .feature,
        ROUGHNESS_FLAGS_UNREADABLE_KEY
    );
    assert_eq!(
        InitialState::from_oracle(&tb.bundle, &fake_oracle, &[(0, 1)], 2)
            .err()
            .unwrap()
            .feature,
        ROUGHNESS_FLAGS_UNREADABLE_KEY
    );

    let tb_absent = build_fd1d_bundle("Computed", &boundary_sidecar(b""));
    assert_eq!(
        Model::from_bundle(&tb_absent.bundle, Some(&fake_oracle))
            .err()
            .unwrap()
            .feature,
        ROUGHNESS_FLAGS_UNREADABLE_KEY
    );
    assert_eq!(
        InitialState::from_oracle(&tb_absent.bundle, &fake_oracle, &[(0, 1)], 2)
            .err()
            .unwrap()
            .feature,
        ROUGHNESS_FLAGS_UNREADABLE_KEY
    );

    // Control: F F with unrelated non-UTF-8 byte passes roughness refusal on all entry points.
    let mut control = b"HEC-RAS 7.0.2 October 2026\r\n\
Initial Conditions Flow Information\r\n\
 1\r\n\
   100.0       1\r\n\
Project Title, Plan Title and Plan ShortID\r\n\
Proj \xfe\r\n\
Plan\r\n\
SHORT\r\n"
        .to_vec();
    control.extend_from_slice(
        format!("{ROUGHNESS_FLAG_TITLE}\r\n       F       F\r\n       3       0  0.001\r\n")
            .as_bytes(),
    );
    let tb_ok = build_fd1d_bundle("Computed", &control);
    assert_is_not_roughness_refusal(
        &Model::from_bundle(&tb_ok.bundle, Some(&fake_oracle))
            .err()
            .unwrap(),
    );
    assert_is_not_roughness_refusal(
        &InitialState::from_oracle(&tb_ok.bundle, &fake_oracle, &[(0, 1)], 2)
            .err()
            .unwrap(),
    );
    assert_is_not_roughness_refusal(&Model::from_coupled_bundle(&tb_ok.bundle).err().unwrap());
}
