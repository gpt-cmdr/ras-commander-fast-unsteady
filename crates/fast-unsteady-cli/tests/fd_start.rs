//! A synthetic 6.6 finite-difference channel with a dry lateral outlet or a rated crossing.
#[path = "common/channel.rs"]
mod channel;
mod common;
#[allow(dead_code)]
#[path = "common/fv_channel.rs"]
mod rectangular;

use fast_unsteady_h5::{File, H5Type, build::*};
use serde_json::Value;
use std::path::{Path, PathBuf};

const RELEASE: &str = "HEC-RAS 6.6 September 2024";
const PRE: &str = "Geometry/GeomPreprocess";

fn outlet(file: &mut File) {
    let labels = [
        ("Type", "Lateral"),
        ("Mode", "Weir/Gate/Culverts"),
        ("US Type", "XS"),
        ("DS Type", "--"),
        ("Weir Shape", "Broad Crested"),
        ("River", "Channel"),
        ("Reach", "Reach"),
        ("RS", "50"),
        ("DS River", ""),
        ("DS Reach", ""),
        ("DS RS", ""),
        ("DS SA/2D", ""),
    ];
    let values = [
        ("SNN ID", 3.0_f32),
        ("Weir Coef", 2.6),
        ("Use 2D for Overflow", 0.0),
        ("Use Override HW Connectivity", 0.0),
        ("Use Override TW Connectivity", 0.0),
        ("Hagers Weir Coef", f32::NAN),
        ("Use WS for Weir Reference", 1.0),
        ("Gate Groups", 0.0),
        ("Culvert Groups", 0.0),
        ("Culverts Flap Gates", 0.0),
    ];
    let mut fields = vec![];
    let mut data = vec![];
    for (name, label) in labels {
        fields.push((name, H5Type::Str { len: 24 }));
        let mut padded = [0; 24];
        padded[..label.len()].copy_from_slice(label.as_bytes());
        data.extend(padded);
    }
    for (name, value) in values {
        fields.push((name, F32));
        data.extend(value.to_le_bytes());
    }
    file.datasets.push(contiguous(
        "Geometry/Structures/Attributes",
        compound_type(&fields),
        &[1],
        data,
    ));
    file.datasets.push(f32_dataset(
        "Geometry/Structures/Profile Data",
        &[2, 2],
        &[0., 9., 100., 9.],
        vec![],
    ));
}

fn plan(dir: &Path, limit: Option<f32>) -> PathBuf {
    let crossing = limit.is_some();
    let path = rectangular::write_with(dir, |file| {
        file.attrs.retain(|a| a.name != "File Version");
        file.attrs.push(attr_str("File Version", RELEASE));
        let params = &mut file
            .group_attrs
            .iter_mut()
            .find(|(k, _)| k == "Plan Data/Plan Parameters")
            .unwrap()
            .1;
        params.retain(|a| {
            !matches!(
                a.name.as_str(),
                "1D Methodology" | "1D-2D Number of Warmup Steps"
            )
        });
        params.extend([
            attr_str("1D Methodology", "Finite Difference"),
            attr_str("Pardiso Solver", "False"),
            attr_str("HDF Write Warmup", "False"),
            attr_i32("1D-2D Number of Warmup Steps", 37),
            attr_f32("1D Theta Warmup", 1.0),
            attr_f32("1D Flow Tolerance", f32::NAN),
            attr_f32("1D Maximum Water Surface Error To Abort", 10.0),
            attr_i32("1D Maximum Iterations Without Improvement", 0),
            attr_f32("1D Storage Area Elevation Tolerance", 0.01),
            attr_f32("1D-2D Weir Flow Submergence Decay Exponent", 1.0),
        ]);
        file.datasets.retain(|d| !d.name.contains("/NODE2ICS/"));
        let stage = file
            .datasets
            .iter_mut()
            .find(|d| d.name.ends_with("/Outlet"))
            .unwrap();
        stage.attrs.retain(|a| a.name != "Node Index");
        stage.attrs.push(attr_i32("Node Index", 4));
        let kind = if crossing { "Bridge" } else { "Lateral" };
        file.datasets.push(compound_strings_dataset(
            &format!("{PRE}/Node Info/Node Attributes"),
            &[
                ("River", 16),
                ("Reach", 16),
                ("Station", 8),
                ("Type", 16),
                ("Name", 16),
            ],
            &[("200", "XS"), ("100", "XS"), ("50", kind), ("0", "XS")].map(|(rs, k)| {
                vec![
                    "Channel".into(),
                    "Reach".into(),
                    rs.into(),
                    k.into(),
                    String::new(),
                ]
            }),
        ));
        // Dense six-equation skyline with no far columns.
        for (name, data) in [
            ("Skyline/IROWZSA", &[][..]),
            ("Skyline/IDIA", &[1, 3, 7, 13, 21, 31]),
            ("Skyline/ILEFT", &[0, 1, 2, 3, 4, 5]),
            ("Skyline/IHIGH", &[0, 1, 2, 3, 4, 5]),
            ("Skyline/IRIGHT", &[5, 4, 3, 2, 1, 0]),
            ("Skyline/ICSPRW", &[1; 6]),
            ("Skyline/ICIDX", &[1, 1]),
            ("Skyline/ICSP", &[0]),
            ("NODE2ICS/ICS2NODE", &[1, 2, 4]),
            ("NODE2ICS/NODE2ICS", &[1, 2, 2, 3]),
            ("NODE2ICS/NODE2IBC", &[0, 0, 1, 0]),
            (
                "NODE2ICS/NODE2NRC",
                if crossing { &[0, 0, 1, 0] } else { &[0; 4] },
            ),
            ("IBC_CON/IBCTYP", if crossing { &[5] } else { &[3] }),
            ("IBC_CON/N1IBC", &[2]),
            ("IBC_CON/N2IBC", &[3]),
            ("IBC_CON/snet_node_pt", &[3]),
        ] {
            file.datasets.push(i32_dataset(
                &format!("{PRE}/{name}"),
                &[data.len() as u64],
                data,
                vec![],
            ));
        }
        if let Some(max_q) = limit {
            let table = "Geometry/Structures/Property Tables/Channel, Reach (50)";
            file.datasets.push(i32_dataset(
                &format!("{table}/Info"),
                &[3, 2],
                &[0, 2, 2, 2, 4, 2],
                vec![],
            ));
            file.datasets.push(f32_dataset(
                &format!("{table}/Values"),
                &[6, 2],
                &[
                    0.,
                    2.,
                    max_q,
                    2. + max_q / 100.,
                    0.,
                    1.,
                    100.,
                    1.2,
                    0.,
                    4.,
                    100.,
                    4.2,
                ],
                vec![],
            ));
        } else {
            outlet(file);
        }
    });
    let boundary = dir.join("Channel.b01");
    let mut b = std::fs::read_to_string(&boundary).unwrap().replacen(
        "HEC-RAS 7.0.2 October 2026",
        RELEASE,
        1,
    );
    if !crossing {
        b = b.replace("\r\n1\r\n40 1\r\n", "\r\n2\r\n40 1 45 4\r\n");
    }
    std::fs::write(boundary, b).unwrap();
    let execution = dir.join("Channel.x01");
    let mut x = std::fs::read_to_string(&execution).unwrap().replacen(
        "HEC-RAS 7.0.2 October 2026",
        RELEASE,
        1,
    );
    let at = x.match_indices("NODE   1").nth(2).unwrap().0;
    let structure = if crossing {
        "NODE   3Channel              50\n"
    } else {
        "NODE   6Channel              50
       F     2.6     .98       F                       F       F       T       F
     2.6       2       T       3     100       F       0       F     .02
       T       3       F       0       F       F       F       0       0       T       2       0       F
       2       0       4     100
       0       9     100       9
"
    };
    x.insert_str(at, structure);
    std::fs::write(execution, x).unwrap();
    path
}

fn solve(plan: &Path, out: &Path, oracle: Option<&Path>) -> Value {
    let mut cmd = common::cli();
    cmd.arg("solve").arg(plan).arg("--out").arg(out);
    if let Some(source) = oracle {
        cmd.arg("--ic-oracle").arg(source);
    }
    let run = cmd.output().unwrap();
    assert!(
        matches!(run.status.code(), Some(0 | 4)),
        "{} {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    serde_json::from_slice(&run.stdout).unwrap()
}

#[test]
fn entered_flow_change_is_not_spill_in_either_start() {
    let dir = channel::Scratch::new("fd-warmup");
    let plan = plan(&dir.path("plan"), None);
    let a = dir.path("computed.hdf");
    let b = dir.path("oracle.hdf");
    assert_eq!(
        solve(&plan, &a, None)["engine_report"]["ic_source"],
        "computed"
    );
    assert_eq!(
        solve(&plan, &b, Some(&a))["engine_report"]["ic_source"],
        "native_oracle"
    );
    let start = |path: &Path| {
        let h = fast_unsteady_bundle::hdf::H5::open(path).unwrap();
        h.f32_array("Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections/Starting Differences Q").unwrap().1
    };
    let q = start(&a);
    assert_eq!(&q[..3], &[40., 40., 45.]);
    assert_eq!(q, start(&b));
}

#[test]
fn only_a_crossing_outside_its_rating_table_warns() {
    let dir = channel::Scratch::new("fd-rating");
    for (case, limit) in [("inside", 100.), ("outside", 30.)] {
        let p = plan(&dir.path(case), Some(limit));
        let receipt = solve(&p, &dir.path(&format!("{case}.hdf")), None);
        let entries = &receipt["engine_report"]["summary"]["htab_extrapolations"];
        if case == "inside" {
            assert!(entries.is_null());
            assert!(receipt["warnings"].is_null());
        } else {
            assert_eq!(entries.as_array().unwrap().len(), 1);
            let counts = &entries[0]["counts"];
            assert_eq!(entries[0]["structure"], "Channel Reach 50");
            assert!(counts["trials"].as_u64().unwrap() > 0);
            assert!(counts["accepted"].as_u64().unwrap() > 0);
            assert!(counts["free_flow"].as_u64().unwrap() > 0);
            assert!(receipt["warnings"][0].as_str().unwrap().contains("HTAB"));
        }
    }
}
