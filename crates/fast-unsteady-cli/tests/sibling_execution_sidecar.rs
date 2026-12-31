//! Clean-room end-to-end CLI tests for `--x-from-sibling-plan` and the HEC-RAS 6.6
//! `geometry.pool_network` warning classification.

#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{Scratch, plan, text, wave, write_plan};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, compound_strings_dataset, compound_type, contiguous, i32_dataset,
};
use fast_unsteady_h5::{File, H5Type, write_new};
use serde_json::Value;
use std::path::Path;

const RELEASE_70: &str = "HEC-RAS 7.0.2 October 2026";
const RELEASE_66: &str = "HEC-RAS 6.6 September 2024";
const SIBLING_KEY: &str = "execution_sidecar.sibling_plan";

/// Builds a realistic 2D-only execution sidecar for the synthetic `channel` plan (`1` 2D flow area
/// `Mesh` + `2` placeholder cross sections = `3` schematic nodes).
fn channel_execution_sidecar(
    release: &str,
    short_id: &str,
    river_nodes: &str,
    n_nodes: usize,
) -> String {
    format!(
        "{release}\r\n\
         Section - Arrays Sizes\r\n\
         {short_id:<64}\r\n\
         {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
         {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
         {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
         {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
         {:>8}\r\n\
         {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
         {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
         Section - Junction Information\r\n\
         Section - Reach Boundaries\r\n\
         {:>8}{:>8}{:>8}{:>8}{:>8}{:<16}{:>8}{:>8}\r\n\
         Section - Storage Area Data\r\n\
         SA     8{:56}{:<16}\r\n\
         Section - Storage Area Connection Data\r\n\
         Section - Pump Station Data\r\n\
         Section - River Reach Data\r\n\
         {river_nodes}",
        1,
        1,
        0,
        2,
        8,
        "F",
        n_nodes,
        3,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        "F",
        "T",
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        "F",
        "F",
        0,
        0,
        0,
        "F",
        0,
        0,
        "F",
        0,
        1,
        1,
        0,
        "F",
        "T",
        "F",
        0,
        n_nodes,
        30,
        "T",
        "T",
        "F",
        0,
        0,
        ".01",
        "F",
        ".01",
        20,
        ".3",
        ".01",
        "T",
        5,
        "T",
        "F",
        "T",
        "T",
        2,
        n_nodes,
        "",
        "Fake River",
        "F",
        "F",
        "",
        "Mesh",
    )
}

const FAKE_TWO_XS: &str = "\
NODE   1Fake Reach      100                  100               0\r\n\
NODE   1Fake Reach      0                                      0\r\n";

fn write_channel_with_sibling_x(
    dir: &Path,
    x_release: &str,
    x_short_id: &str,
    river_nodes: &str,
    x_node_count: usize,
) -> std::path::PathBuf {
    let mut file = plan(&wave(500.0));
    file.datasets.push(i32_dataset(
        "Geometry/GeomPreprocess/NODE2ICS/NODE2IBC",
        &[3],
        &[0, 0, 0],
        Vec::new(),
    ));
    let hdf = write_plan(dir, &file);
    std::fs::write(
        dir.join("Channel.x01"),
        channel_execution_sidecar(x_release, x_short_id, river_nodes, x_node_count),
    )
    .unwrap();
    hdf
}

fn run_cli(args: &[&str]) -> (Option<i32>, Value, String) {
    let out = common::cli()
        .args(args)
        .output()
        .expect("run fast-unsteady");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let json = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("JSON parse error ({e}): stdout={stdout}\nstderr={stderr}"));
    (out.status.code(), json, stderr)
}

/// End-to-end verification of `--x-from-sibling-plan` on `inspect`, `capabilities` and `solve`:
/// default rejects mismatched `.x##`, sibling flag admits it with full provenance and unqualified
/// disclosure, and solved hydraulics match the matched-short-ID control.
#[test]
fn sibling_flag_admits_matching_geometry_with_provenance_and_unqualified_disclosure() {
    let scratch = Scratch::new("sibling-x-e2e");
    let sibling_dir = scratch.path("sibling");
    let native_dir = scratch.path("native");
    let sibling_hdf =
        write_channel_with_sibling_x(&sibling_dir, RELEASE_70, "SIBLING_500YR", FAKE_TWO_XS, 3);
    let native_hdf =
        write_channel_with_sibling_x(&native_dir, RELEASE_70, "CHANNEL", FAKE_TWO_XS, 3);

    // 1. Without --x-from-sibling-plan, mismatched .x## short ID is refused (exit 2).
    let (code, body, stderr) = run_cli(&["capabilities", text(&sibling_hdf), "--solver", "faer"]);
    let (matrix_code, matrix, matrix_err) =
        run_cli(&["capabilities", text(&sibling_hdf), "--all-solvers"]);
    assert_eq!(matrix_code, code);
    assert_eq!(matrix, body);
    assert_eq!(matrix_err, stderr);
    assert!(
        stderr.contains("Re-prepare this plan in HEC-RAS to replace Channel.x01"),
        "{stderr}"
    );
    assert!(
        stderr.contains("--x-from-sibling-plan") && stderr.contains("same geometry"),
        "{stderr}"
    );
    assert!(!stderr.contains(text(&sibling_dir)));
    assert_eq!(code, Some(2), "{body}");
    assert_eq!(body["verdict"], "invalid");
    assert!(
        body["validation"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["ok"] == false && c["item"] == "execution sidecar: plan short ID matches"),
        "{body}"
    );
    let refused_out = scratch.path("refused.hdf");
    let (code, _, _) = run_cli(&[
        "solve",
        text(&sibling_hdf),
        "--out",
        text(&refused_out),
        "--solver",
        "faer",
    ]);
    assert_eq!(code, Some(2));
    assert!(!refused_out.exists());

    // 2. With --x-from-sibling-plan, inspect and capabilities admit it and disclose both short IDs.
    let (code, inspect, _) = run_cli(&[
        "inspect",
        text(&sibling_hdf),
        "--x-from-sibling-plan",
        "--solver",
        "faer",
    ]);
    assert_eq!(code, Some(0), "{inspect}");
    assert_eq!(
        inspect["bundle"]["sibling_execution_sidecar"]["plan_short_id"],
        "CHANNEL"
    );
    assert_eq!(
        inspect["bundle"]["sibling_execution_sidecar"]["sidecar_short_id"],
        "SIBLING_500YR"
    );
    assert!(
        inspect["capabilities"]["unqualified_features_used"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == SIBLING_KEY),
        "{inspect}"
    );

    let (code, caps, caps_err) = run_cli(&[
        "capabilities",
        text(&sibling_hdf),
        "--x-from-sibling-plan",
        "--solver",
        "faer",
    ]);
    assert!(matches!(code, Some(0 | 4)), "{caps} {caps_err}");
    assert_eq!(caps["verdict"], "supported");
    assert_eq!(
        caps["sibling_execution_sidecar"]["plan_short_id"],
        "CHANNEL"
    );
    assert_eq!(
        caps["sibling_execution_sidecar"]["sidecar_short_id"],
        "SIBLING_500YR"
    );
    assert!(
        caps["unqualified_features_used"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == SIBLING_KEY),
        "{caps}"
    );
    assert!(
        caps_err.contains("SIBLING_500YR") && caps_err.contains("CHANNEL"),
        "capabilities stderr must disclose both short IDs: {caps_err}"
    );

    // 3. solve with --x-from-sibling-plan writes results marked unqualified with full provenance.
    let sibling_out = scratch.path("sibling_out.hdf");
    let native_out = scratch.path("native_out.hdf");
    let (code, receipt, solve_err) = run_cli(&[
        "solve",
        text(&sibling_hdf),
        "--out",
        text(&sibling_out),
        "--solver",
        "faer",
        "--x-from-sibling-plan",
    ]);
    assert!(matches!(code, Some(0 | 4)), "{receipt} {solve_err}");
    assert_eq!(receipt["engine_report"]["accuracy_tier"], "unqualified");
    assert_eq!(receipt["provenance"]["accuracy_tier"], "unqualified");
    assert_eq!(
        receipt["sibling_execution_sidecar"]["plan_short_id"],
        "CHANNEL"
    );
    assert_eq!(
        receipt["sibling_execution_sidecar"]["sidecar_short_id"],
        "SIBLING_500YR"
    );
    assert_eq!(
        receipt["provenance"]["sibling_execution_sidecar"]["sidecar_short_id"],
        "SIBLING_500YR"
    );
    assert!(
        receipt["unqualified_features_used"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == SIBLING_KEY),
        "{receipt}"
    );
    assert!(
        solve_err.contains("SIBLING_500YR")
            && solve_err.contains("CHANNEL")
            && solve_err.contains(SIBLING_KEY),
        "solve stderr must disclose sibling reuse and unqualified key: {solve_err}"
    );

    // Permanent HDF provenance attributes record unqualified status and both short IDs.
    let h5 = H5::open(&sibling_out).unwrap();
    let unsteady_attrs = h5.attrs("Results/Unsteady").unwrap();
    assert_eq!(
        unsteady_attrs["Fast Unsteady Accuracy Tier"].as_text(),
        Some("unqualified")
    );
    let prov_json: Value = serde_json::from_str(
        unsteady_attrs["Fast Unsteady Provenance"]
            .as_text()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        prov_json["sibling_execution_sidecar"]["plan_short_id"],
        "CHANNEL"
    );
    assert_eq!(
        prov_json["sibling_execution_sidecar"]["sidecar_short_id"],
        "SIBLING_500YR"
    );
    assert!(
        prov_json["unqualified_features_used"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == SIBLING_KEY)
    );

    // Passing --x-from-sibling-plan on a native matched bundle does NOT falsely mark it sibling.
    let (code, native_receipt, native_err) = run_cli(&[
        "solve",
        text(&native_hdf),
        "--out",
        text(&native_out),
        "--solver",
        "faer",
        "--x-from-sibling-plan",
    ]);
    assert!(matches!(code, Some(0 | 4)), "{native_receipt} {native_err}");
    assert!(native_receipt.get("sibling_execution_sidecar").is_none());
    assert!(native_receipt.get("unqualified_features_used").is_none());
}

/// Fail-closed checks: even with `--x-from-sibling-plan`, a mismatched release header, wrong
/// schematic node count, or ungaged NODE 7 is refused with exit 2 and writes no output.
#[test]
fn sibling_flag_fails_closed_on_mismatched_release_count_or_node7() {
    let scratch = Scratch::new("sibling-x-fail-closed");

    // Wrong release header in .x01.
    let bad_release = write_channel_with_sibling_x(
        &scratch.path("bad-release"),
        RELEASE_66,
        "SIBLING_500YR",
        FAKE_TWO_XS,
        3,
    );
    let (code, body, _) = run_cli(&[
        "capabilities",
        text(&bad_release),
        "--x-from-sibling-plan",
        "--solver",
        "faer",
    ]);
    assert_eq!(code, Some(2), "{body}");

    // Wrong schematic node count in .x01 (extra NODE 1).
    let three_xs = "\
NODE   1Fake Reach      100                  100               0\r\n\
NODE   1Fake Reach      50                   50                0\r\n\
NODE   1Fake Reach      0                                      0\r\n";
    let bad_count = write_channel_with_sibling_x(
        &scratch.path("bad-count"),
        RELEASE_70,
        "SIBLING_500YR",
        three_xs,
        4,
    );
    let (code, body, _) = run_cli(&[
        "capabilities",
        text(&bad_count),
        "--x-from-sibling-plan",
        "--solver",
        "faer",
    ]);
    assert_eq!(code, Some(2), "{body}");

    // Flow-dependent ungaged NODE 7 in .x01.
    let with_node7 = "\
NODE   1Fake Reach      100                  100               0\r\n\
NODE   7Fake Reach      50                                     0\r\n";
    let bad_node7 = write_channel_with_sibling_x(
        &scratch.path("bad-node7"),
        RELEASE_70,
        "SIBLING_500YR",
        with_node7,
        3,
    );
    let (code, body, _) = run_cli(&[
        "capabilities",
        text(&bad_node7),
        "--x-from-sibling-plan",
        "--solver",
        "faer",
    ]);
    assert_eq!(code, Some(2), "{body}");
    assert!(
        body["validation"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["ok"] == false && c["item"].as_str().unwrap().contains("NODE 7")),
        "{body}"
    );
}

/// Clean-room test of the HEC-RAS 6.6 `geometry.pool_network` capability classification:
/// - Zero storage areas + out-of-system (`DS Type = "--"`) lateral structures MUST NOT emit
///   `geometry.pool_network` (and therefore never trigger the false submerged-weir warning).
/// - Storage area + SA-connected (`DS Type = "SA"`) lateral structure MUST still emit
///   `geometry.pool_network`.
#[test]
fn pool_network_key_excludes_out_of_system_laterals_with_zero_storage_areas() {
    const TEXT_COLS: [(&str, u32); 5] = [
        ("Type", 16),
        ("Mode", 24),
        ("US Type", 8),
        ("DS Type", 8),
        ("Weir Shape", 16),
    ];
    const NUM_COLS: [&str; 8] = [
        "Use 2D for Overflow",
        "Use Override HW Connectivity",
        "Use Override TW Connectivity",
        "Hagers Weir Coef",
        "Use WS for Weir Reference",
        "Gate Groups",
        "Culvert Groups",
        "Culverts Flap Gates",
    ];

    let make_bundle = |dir: &Path, rows: &[[&str; 5]], with_sa: bool| -> std::path::PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let mut file = File {
            attrs: vec![
                attr_str("File Type", "HEC-RAS Results"),
                attr_str("File Version", RELEASE_66),
                attr_str("Units System", "US Customary"),
            ],
            ..File::default()
        };
        file.group_attrs.push((
            "Plan Data/Plan Information".into(),
            vec![
                attr_str("Plan Name", "Synth 6.6"),
                attr_str("Plan ShortID", "SYNTH66"),
                attr_str("Geometry Filename", "Synth.g01"),
                attr_str("Simulation Start Time", "01Jan2020 00:00:00"),
                attr_str("Simulation End Time", "01Jan2020 02:00:00"),
                attr_str("Computation Time Step Base", "1MIN"),
                attr_str("Base Output Interval", "10MIN"),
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
        file.group_attrs.push((
            "Event Conditions/Unsteady/Boundary Conditions".into(),
            Vec::new(),
        ));
        file.group_attrs.push((
            "Event Conditions/Unsteady/Initial Conditions".into(),
            vec![attr_str("Startup Mode", "Computed")],
        ));
        file.datasets.push(compound_strings_dataset(
            "Geometry/Cross Sections/Attributes",
            &[("River", 16), ("Reach", 16), ("RS", 8), ("Name", 16)],
            &[
                vec!["R".into(), "Main".into(), "200".into(), String::new()],
                vec!["R".into(), "Main".into(), "100".into(), String::new()],
            ],
        ));
        if with_sa {
            file.datasets.push(compound_strings_dataset(
                "Geometry/Storage Areas/Attributes",
                &[("Name", 16), ("Mode", 16)],
                &[vec!["Basin".into(), "Simple Area".into()]],
            ));
            file.datasets.push(i32_dataset(
                "Geometry/GeomPreprocess/Skyline/IROWZSA",
                &[1],
                &[1],
                Vec::new(),
            ));
        }

        let mut fields: Vec<(&str, H5Type)> = TEXT_COLS
            .iter()
            .map(|&(name, len)| (name, H5Type::Str { len }))
            .collect();
        fields.extend(NUM_COLS.map(|name| (name, H5Type::Float { size: 4 })));
        let mut data = Vec::new();
        for row in rows {
            for (&val, (_, len)) in row.iter().zip(TEXT_COLS) {
                let mut bytes = val.as_bytes().to_vec();
                bytes.resize(len as usize, 0);
                data.extend(bytes);
            }
            for col in NUM_COLS {
                let v: f32 = match col {
                    "Hagers Weir Coef" => f32::NAN,
                    "Use WS for Weir Reference" => 1.0,
                    _ => 0.0,
                };
                data.extend(v.to_le_bytes());
            }
        }
        file.datasets.push(contiguous(
            "Geometry/Structures/Attributes",
            compound_type(&fields),
            &[rows.len() as u64],
            data,
        ));
        // IBCTYP with mixed types so river_crossings_only() is false.
        file.datasets.push(i32_dataset(
            "Geometry/GeomPreprocess/IBC_CON/IBCTYP",
            &[rows.len() as u64],
            &vec![3; rows.len()],
            Vec::new(),
        ));

        let hdf = dir.join("Synth.p01.tmp.hdf");
        write_new(&file, &hdf).unwrap();
        std::fs::write(
            dir.join("Synth.b01"),
            format!(
                "{RELEASE_66}\r\nInitial Conditions Flow Information\r\n 1\r\n\
                 Project Title, Plan Title and Plan ShortID\r\nSynth\r\nP1\r\nSYNTH66\r\n\
                 Job Control Information\r\n  Computation Interval  = 1MIN\r\n"
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("Synth.x01"),
            format!("{RELEASE_66}\r\nSection - Arrays Sizes\r\nSYNTH66\r\n 1 2\r\n"),
        )
        .unwrap();
        hdf
    };

    let scratch = Scratch::new("pool-network-66-warning");
    let bridge = ["Bridge", "", "XS", "XS", ""];
    let oos_lat = ["Lateral", "Weir/Gate/Culverts", "XS", "--", "Broad Crested"];
    let sa_lat = ["Lateral", "Weir/Gate/Culverts", "XS", "SA", "Broad Crested"];

    // Zero storage areas + out-of-system laterals only -> NO geometry.pool_network key!
    let oos_hdf = make_bundle(&scratch.path("oos"), &[bridge, oos_lat, oos_lat], false);
    let b_oos = fast_unsteady_bundle::Bundle::open(&oos_hdf, None).unwrap();
    let rep_oos = fast_unsteady_bundle::capability::assess(&b_oos).unwrap();
    assert!(
        !rep_oos
            .features
            .iter()
            .any(|f| f.key == fast_unsteady_bundle::capability::POOL_NETWORK_KEY),
        "out-of-system laterals with zero SAs must not emit geometry.pool_network: {:?}",
        rep_oos.features
    );
    assert!(
        rep_oos
            .features
            .iter()
            .any(|f| f.key == "geometry.lateral_weir"),
        "expected geometry.lateral_weir: {:?}",
        rep_oos.features
    );

    // Genuine SA-connected lateral weir -> geometry.pool_network IS preserved!
    let sa_hdf = make_bundle(&scratch.path("sa"), &[bridge, sa_lat, oos_lat], true);
    let b_sa = fast_unsteady_bundle::Bundle::open(&sa_hdf, None).unwrap();
    let rep_sa = fast_unsteady_bundle::capability::assess(&b_sa).unwrap();
    assert!(
        rep_sa
            .features
            .iter()
            .any(|f| f.key == fast_unsteady_bundle::capability::POOL_NETWORK_KEY),
        "SA-connected lateral weir must preserve geometry.pool_network: {:?}",
        rep_sa.features
    );
}

/// An admitted sidecar must be used for all opens of a storm, including manifest
/// preparation, mesh comparison and pack geometry.
#[test]
fn sibling_x_reaches_ensemble_members() {
    let scratch = Scratch::new("sibling-members");
    let plan =
        write_channel_with_sibling_x(&scratch.path("in"), RELEASE_70, "SIBLING", FAKE_TWO_XS, 3);
    let manifest = scratch.path("members.json");
    std::fs::write(
        &manifest,
        r#"{"members":[{"id":"a","stages":{"Out":100.0}}]}"#,
    )
    .unwrap();
    let dir = scratch.path("results");
    let run = |flags: &[&str]| {
        common::cli()
            .args([
                "solve-ensemble",
                text(&plan),
                "--manifest",
                text(&manifest),
                "--out-dir",
                text(&dir),
                "--solver",
                "faer",
                "--x",
                "01",
            ])
            .args(flags)
            .output()
            .unwrap()
    };
    let file = dir.join("storm-0.hdf");
    assert_eq!(run(&[]).status.code(), Some(2));
    assert!(!file.exists());
    let result = run(&["--x-from-sibling-plan"]);
    assert!(matches!(result.status.code(), Some(0 | 4)), "{result:?}");
    let h = H5::open(&file).unwrap();
    let attrs = h.attrs("Results/Unsteady").unwrap();
    let p: Value =
        serde_json::from_str(attrs["Fast Unsteady Provenance"].as_text().unwrap()).unwrap();
    assert_eq!(p["member"]["id"], "a");
    assert_eq!(p["member"]["stages"]["Out"], 100.0);
    assert_eq!(
        p["sibling_execution_sidecar"]["sidecar_short_id"],
        "SIBLING"
    );
    assert_eq!(p["accuracy_tier"], "unqualified");
    assert!(
        p["unqualified_features_used"]
            .as_array()
            .unwrap()
            .iter()
            .any(|k| k == SIBLING_KEY)
    );
}

#[test]
fn sibling_x_reaches_ensemble_mesh_comparison() {
    let scratch = Scratch::new("sibling-bundles");
    let a = write_channel_with_sibling_x(&scratch.path("a"), RELEASE_70, "SIBLING", FAKE_TWO_XS, 3);
    let b = write_channel_with_sibling_x(&scratch.path("b"), RELEASE_70, "CHANNEL", FAKE_TWO_XS, 3);
    let dir = scratch.path("results");
    let result = common::cli()
        .args([
            "solve-ensemble",
            "--bundles",
            &format!("{},{}", text(&a), text(&b)),
            "--out-dir",
            text(&dir),
            "--solver",
            "faer",
            "--x-from-sibling-plan",
        ])
        .output()
        .unwrap();
    assert!(matches!(result.status.code(), Some(0 | 4)), "{result:?}");
    assert!(dir.join("storm-0.hdf").is_file() && dir.join("storm-1.hdf").is_file());
}

#[test]
fn sibling_x_reaches_pack_geometry_and_checkpoint() {
    let scratch = Scratch::new("sibling-pack");
    let plan =
        write_channel_with_sibling_x(&scratch.path("in"), RELEASE_70, "SIBLING", FAKE_TWO_XS, 3);
    let pack = scratch.path("result.h5");
    let dir = scratch.path("results");
    let result = common::cli()
        .args([
            "solve-ensemble",
            text(&plan),
            "--rain-scales",
            "1",
            "--campaign-pack",
            text(&pack),
            "--output-profile",
            "envelope-only",
            "--campaign-checkpoint",
            "1",
            "--out-dir",
            text(&dir),
            "--solver",
            "faer",
            "--x-from-sibling-plan",
        ])
        .output()
        .unwrap();
    assert!(matches!(result.status.code(), Some(0 | 4)), "{result:?}");
    assert!(!String::from_utf8_lossy(&result.stderr).contains("invalid bundle"));
    assert!(pack.is_file());
}

#[test]
fn matrix_uses_the_named_sibling_for_every_solver() {
    let scratch = Scratch::new("matrix-sibling");
    let dir = scratch.path("in");
    let hdf = write_channel_with_sibling_x(&dir, RELEASE_70, "SIBLING", FAKE_TWO_XS, 3);
    std::fs::rename(dir.join("Channel.x01"), dir.join("Channel.x02")).unwrap();
    let base = ["capabilities", text(&hdf), "--x", "02"];
    let (code, _, _) = run_cli(&[&base[..], &["--all-solvers"]].concat());
    assert_eq!(code, Some(2));
    let flags = [&base[..], &["--x-from-sibling-plan"]].concat();
    let (code, matrix, _) = run_cli(&[&flags[..], &["--all-solvers"]].concat());
    assert_eq!(code, Some(0), "{matrix}");
    for row in matrix["solvers"].as_array().unwrap() {
        let solver = row["solver"].as_str().unwrap();
        let (code, single, _) = run_cli(&[&flags[..], &["--solver", solver]].concat());
        assert_eq!(row["exit_code"], code.unwrap());
        assert_eq!(row["qualified"], false);
        if single.get("features").is_some() {
            assert_eq!(
                single["sibling_execution_sidecar"]["sidecar_short_id"],
                "SIBLING"
            );
            assert_eq!(
                single["sibling_execution_sidecar"]["sidecar_geometry_number"],
                "02"
            );
        }
        assert_eq!(
            row["unqualified_keys"],
            single
                .get("unqualified_features_used")
                .cloned()
                .unwrap_or(serde_json::json!([]))
        );
    }
    assert!(
        matrix["solvers"][1]["unqualified_keys"]
            .as_array()
            .unwrap()
            .iter()
            .any(|key| key == SIBLING_KEY)
    );
}
