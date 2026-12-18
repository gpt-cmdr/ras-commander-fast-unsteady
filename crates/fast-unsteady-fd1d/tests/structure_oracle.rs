//! Differential checks on existing 7.0.2 one-core native runs and their preprocessed bundles.
//! FAST_UNSTEADY_STRUCTURE_FIXTURES points to the fixture root with bundles/ and runs/.

use std::path::{Path, PathBuf};

use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_fd1d::{
    engine::Engine,
    model::Model,
    structure_gate::read_gate_schedules,
    structure_rating::{read_families, read_river_boundaries},
};

fn fixtures() -> Option<PathBuf> {
    std::env::var_os("FAST_UNSTEADY_STRUCTURE_FIXTURES").map(PathBuf::from)
}

fn bundle(root: &Path, case: &str, name: &str) -> Bundle {
    Bundle::open(&root.join("bundles").join(case).join("n1").join(name), None).unwrap()
}

#[test]
fn native_gate_schedules_and_bridge_families() {
    let Some(root) = fixtures() else {
        eprintln!("Set FAST_UNSTEADY_STRUCTURE_FIXTURES to run native structure input checks.");
        return;
    };
    for (case, file) in [
        ("OV01", "Overflow.p01.tmp.hdf"),
        ("OV02", "Overflow.p02.tmp.hdf"),
        ("OV06", "Overflow.p06.tmp.hdf"),
        ("OV07", "Overflow.p07.tmp.hdf"),
    ] {
        let b = bundle(&root, case, file);
        let text = std::fs::read_to_string(b.summary.boundary_sidecar.path).unwrap();
        let schedules = read_gate_schedules(&text).unwrap();
        let schedule = &schedules[&9]["Gate #1"];
        assert_eq!(
            schedule.opening_at(5.5).to_bits(),
            0.1_f32.to_bits(),
            "{case}"
        );
        assert_eq!(
            schedule.opening_at(41.0).to_bits(),
            6.0_f32.to_bits(),
            "{case}"
        );
    }
    for (case, file, count) in [
        ("JH01", "JunctionHydraulics.p01.tmp.hdf", 3),
        ("JH02", "JunctionHydraulics.p02.tmp.hdf", 3),
        ("3R01", "3ReachUnsteady.p01.tmp.hdf", 3),
        ("UE02", "UnsteadyEncroachment.p02.tmp.hdf", 1),
        ("CU01", "Beav_Culvert.p01.tmp.hdf", 1),
    ] {
        let families = read_families(&bundle(&root, case, file)).unwrap();
        assert_eq!(families.len(), count, "{case}");
        for family in families.values() {
            assert_eq!(family.submerged().len(), 50, "{case}");
            assert!(family.free_headwater(100.0).0.is_finite());
        }
    }
    let b = bundle(&root, "3R01", "3ReachUnsteady.p01.tmp.hdf");
    let curves = read_families(&b).unwrap();
    let entries = read_river_boundaries(&b).unwrap();
    assert_eq!(
        entries
            .iter()
            .map(|b| (b.upstream, b.downstream, b.family_number))
            .collect::<Vec<_>>(),
        [(2, 3, 1), (9, 10, 2), (16, 17, 3)]
    );
    let native = H5::open(&root.join("runs/3R01/n1/3ReachUnsteady.p01.hdf")).unwrap();
    let root = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    for (id, name) in [
        (1, "Bridges/Butte Cr. Butte Cr. 0.22/Bridge Variables"),
        (2, "Culverts/Fall River Upper Reach 10.1/Culvert Variables"),
        (3, "Bridges/Fall River Lower Reach 9.55/Bridge Variables"),
    ] {
        let (_, data) = native.f32_array(&format!("{root}/{name}")).unwrap();
        let [flow, headwater, tailwater] = data[..3].try_into().unwrap();
        let result = curves[&id].submerged_headwater(flow, tailwater).unwrap();
        assert_eq!(result.elevation.to_bits(), headwater.to_bits(), "{name}");
    }
}

const XS_TS: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Cross Sections";

fn assert_native_bits(case: &str, name: &str, calculated: &[f32], expected: &[f32]) {
    assert_eq!(calculated.len(), expected.len(), "{case} {name}");
    for (i, (a, b)) in calculated.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{case} {name} at index {i}");
    }
    println!(
        "{case} {name}: {}/{} bitwise",
        expected.len(),
        expected.len()
    );
}

fn check_sections(case: &str, out: &fast_unsteady_fd1d::engine::Output, native: &H5) {
    for (name, candidate) in [("Water Surface", &out.wse), ("Flow", &out.flow)] {
        let (_, expected) = native.f32_array(&format!("{XS_TS}/{name}")).unwrap();
        assert_native_bits(case, name, candidate, &expected);
    }
}

#[test]
fn rated_storage_weir_and_box_start_above_crest() {
    let Some(root) = std::env::var_os("FAST_UNSTEADY_MIXED_STORAGE_FIXTURES").map(PathBuf::from)
    else {
        return;
    };
    let case = "R3SACMixed";
    let b = bundle(&root, case, "Ungaged_area.p03.tmp.hdf");
    let oracle = root.join("runs/R3SACMixed/n1/Ungaged_area.p03.hdf");
    let native = H5::open(&oracle).unwrap();
    let ts = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    // The fixture has exactly one storage-area connection.
    let (groups, _) = native.members(&format!("{ts}/SA 2D Area Conn")).unwrap();
    let [conn_name] = groups.as_slice() else {
        panic!("expected one connection, found {groups:?}");
    };
    let path = format!("{ts}/SA 2D Area Conn/{conn_name}/Structure Variables");
    let (_, expected) = native.f32_array(&path).unwrap();
    for start in [None, Some(oracle.as_path())] {
        let model = Model::from_bundle(&b, start).unwrap();
        let out = Engine::new(&model).run().unwrap();
        check_sections(case, &out, &native);
        let report = fast_unsteady_fd1d::report::values(&model, &out, 0.0);
        let [connection] = report.storage_connections.as_slice() else {
            panic!("expected one rated pool connection");
        };
        assert!(connection.culvert.is_some());
        let actual: Vec<_> = connection.samples[0]
            .iter()
            .flat_map(|row| row[..5].iter().copied())
            .collect();
        assert_native_bits(case, &path, &actual, &expected);
    }
}

#[test]
fn compound_river_and_storage_preserve_native_warmup_and_output() {
    let Some(root) = std::env::var_os("FAST_UNSTEADY_CONTROL_FIXTURES").map(PathBuf::from) else {
        return;
    };
    let case = "Diamond";
    let b = bundle(&root, case, "Diamond.p01.tmp.hdf");
    let oracle = root.join("runs/Diamond/n1/Diamond.p01.hdf");
    let native = H5::open(&oracle).unwrap();
    let ts = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let path = format!("{ts}/Lateral Structures/Diamond Southwest 1.95/Weir Variables");
    let (_, weir) = native.f32_array(&path).unwrap();
    let crest = native
        .attrs(&format!(
            "{ts}/Lateral Structures/Diamond Southwest 1.95/Structure Variables"
        ))
        .unwrap();
    for start in [None, Some(oracle.as_path())] {
        let model = Model::from_bundle(&b, start).unwrap();
        let result = Engine::new(&model).run().unwrap();
        check_sections(case, &result, &native);
        let report = fast_unsteady_fd1d::report::values(&model, &result, 0.0);
        let [second_lateral] = report.additional_lateral_weirs.as_slice() else {
            panic!("expected a second lateral structure");
        };
        for key in ["Weir Sta for WS HW", "Weir Sta for WS TW"] {
            assert_eq!(
                f64::from(second_lateral.report_station).to_bits(),
                crest[key].as_f64().unwrap().to_bits(),
                "{key}"
            );
        }
        let actual = second_lateral.cadences[0].weir.as_flattened();
        for (candidate, expected) in actual.iter().zip(&weir) {
            if expected.is_nan() {
                assert!(candidate.is_nan());
            } else {
                assert_eq!(candidate.to_bits(), expected.to_bits());
            }
        }
        assert_eq!(actual.len(), weir.len());
    }
}

#[test]
fn variable_head_pumps_match_native_switching_and_curves() {
    let Some(root) = std::env::var_os("FAST_UNSTEADY_CONTROL_FIXTURES").map(PathBuf::from) else {
        return;
    };
    let b = bundle(&root, "Pumps", "Pumps.p01.tmp.hdf");
    let oracle = root.join("runs/Pumps/n1/Pumps.p01.hdf");
    let native = H5::open(&oracle).unwrap();
    let model = Model::from_bundle(&b, Some(&oracle)).unwrap();
    let out = Engine::new(&model).run().unwrap();
    check_sections("Pumps", &out, &native);
    let values = fast_unsteady_fd1d::report::values(&model, &out, 0.0);
    let station = values.pump.unwrap();
    let root = "Results/Unsteady/Output/Output Blocks";
    for (block, samples) in ["Base Output", "DSS Hydrograph Output", "DSS Profile Output"]
        .into_iter()
        .zip(station.samples)
    {
        let path = format!(
            "{root}/{block}/Unsteady Time Series/Pumping Stations/Pumps/Structure Variables"
        );
        let (_, expected) = native.f32_array(&path).unwrap();
        assert_native_bits("Pumps", block, samples.as_flattened(), &expected);
    }
}

#[test]
fn overflow_gates_preserve_native_cross_section_series() {
    let Some(root) = fixtures() else {
        eprintln!("Set FAST_UNSTEADY_STRUCTURE_FIXTURES to run the Overflow differential check.");
        return;
    };
    for plan in ["01", "02", "06", "07"] {
        let case = format!("OV{plan}");
        let b = bundle(&root, &case, &format!("Overflow.p{plan}.tmp.hdf"));
        let native_path = root.join(format!("runs/{case}/n1/Overflow.p{plan}.hdf"));
        check_both_starts(&case, &b, &native_path);
    }
}

#[test]
fn elevation_controls_preserve_native_cross_section_series() {
    let Some(root) = std::env::var_os("FAST_UNSTEADY_CONTROL_FIXTURES").map(PathBuf::from) else {
        eprintln!("Set FAST_UNSTEADY_CONTROL_FIXTURES to run the elevation-control check.");
        return;
    };
    for case in ["Overflow03", "Overflow03_1m"] {
        let b = bundle(&root, case, "Overflow.p03.tmp.hdf");
        let oracle = root.join(format!("runs/{case}/n1/Overflow.p03.hdf"));
        check_both_starts(case, &b, &oracle);
    }
    let b = bundle(&root, "ElevGate", "ElevControledGates.p01.tmp.hdf");
    let oracle = root.join("runs/ElevGate/n1/ElevControledGates.p01.hdf");
    let model = Model::from_bundle(&b, Some(&oracle)).unwrap();
    let results = Engine::new(&model).run().unwrap();
    check_sections(
        "ElevControledGates p01",
        &results,
        &H5::open(&oracle).unwrap(),
    );
}

#[test]
fn navigation_controls_preserve_native_openings() {
    let Some(root) = std::env::var_os("FAST_UNSTEADY_NAV_FIXTURES").map(PathBuf::from) else {
        return;
    };
    let case = "Overflow04_1m";
    let name = "Overflow.p04";
    let b = bundle(&root, case, &format!("{name}.tmp.hdf"));
    let oracle = root.join(format!("runs/{case}/n1/{name}.hdf"));
    let native = H5::open(&oracle).unwrap();
    let path = concat!(
        "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/",
        "Inline Structures/Reach 1 A 250/Gate Groups/Gate #1"
    );
    let (shape, values) = native.f32_array(path).unwrap();
    for start in [None, Some(oracle.as_path())] {
        let model = Model::from_bundle(&b, start).unwrap();
        let out = Engine::new(&model).run().unwrap();
        check_sections(case, &out, &native);
        let reported = fast_unsteady_fd1d::report::values(&model, &out, 0.0);
        let inline = reported.inline.into_iter().next().unwrap();
        assert_eq!(shape, [5761, 2]);
        assert_native_bits(case, "navigation gate group", inline.gates[0].1[0], &values);
    }
}

#[test]
fn inline_rules_match_native_operations_and_structure_flow() {
    let Some(root) = std::env::var_os("FAST_UNSTEADY_RULE_FIXTURES").map(PathBuf::from) else {
        return;
    };
    const SERIES: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    const STRUCTURE: &str = "Nittany River Weir Reach 41.75";
    for (case, shape) in [
        ("RuleTimeofDay", [93, 11, 8]),
        ("RuleAndTimeSeries", [69, 13, 8]),
        ("RulePoolAndLat", [93, 32, 8]),
    ] {
        let b = bundle(&root, case, &format!("{case}.p01.tmp.hdf"));
        let oracle = root.join(format!("runs/{case}/n1/{case}.p01.hdf"));
        let native = H5::open(&oracle).unwrap();
        let (native_shape, operations) = native
            .f32_array(&format!("{SERIES}/Rule Sets/{STRUCTURE}/Rule Operations"))
            .unwrap();
        assert_eq!(native_shape, shape);
        let (_, structure) = native
            .f32_array(&format!(
                "{SERIES}/Inline Structures/{STRUCTURE}/Structure Variables"
            ))
            .unwrap();
        for start in [None, Some(oracle.as_path())] {
            let model = Model::from_bundle(&b, start).unwrap();
            let out = Engine::new(&model).run().unwrap();
            check_sections(case, &out, &native);
            let reported = fast_unsteady_fd1d::report::values(&model, &out, 0.0);
            let inline = reported.inline.into_iter().next().unwrap();
            let rules = inline.rules.unwrap();
            assert_eq!(rules.descriptions.len(), shape[1] as usize);
            assert_native_bits(case, "Rule Operations", rules.samples, &operations);
            assert_native_bits(case, "Structure Variables", inline.blocks[0], &structure);
            if case == "RulePoolAndLat" {
                let path =
                    format!("{SERIES}/Rule Sets/Nittany River Weir Reach 58/Rule Operations");
                let (shape, expected) = native.f32_array(&path).unwrap();
                let lateral = reported.lateral_weir.unwrap().rules.unwrap();
                assert_eq!(shape, [93, 4, 8]);
                assert_eq!(lateral.descriptions.len(), 4);
                assert_native_bits(case, &path, lateral.samples, &expected);
            }
        }
    }
}

#[test]
fn radial_gates_preserve_native_cross_section_series() {
    let Some(root) = fixtures() else {
        eprintln!("Set FAST_UNSTEADY_STRUCTURE_FIXTURES to run the radial differential check.");
        return;
    };
    for (case, project, solves) in [
        ("IG01", "Inline_3Gates", 2215),
        ("IB01", "IBStageFlowTest", 2229),
    ] {
        let input = bundle(&root, case, &format!("{project}.p01.tmp.hdf"));
        let native = root.join(format!("runs/{case}/n1/{project}.p01.hdf"));
        let model = Model::from_bundle(&input, Some(&native)).unwrap();
        let out = Engine::new(&model).run().unwrap();
        assert_eq!(out.solves, solves);
        check_sections(case, &out, &H5::open(&native).unwrap());
        check_both_starts(case, &input, &native);
    }
}

#[test]
fn lateral_gates_preserve_native_cross_section_series() {
    let Some(root) = fixtures() else {
        return;
    };
    let input = bundle(&root, "TG01", "TwoGateGrps.p01.tmp.hdf");
    let native = root.join("runs/TG01/n1/TwoGateGrps.p01.hdf");
    let model = Model::from_bundle(&input, Some(&native)).unwrap();
    let output = Engine::new(&model).run().unwrap();
    assert_eq!(output.solves, 981);
    check_both_starts("TG01", &input, &native);
}

#[test]
fn lateral_flap_culvert_preserves_native_cross_section_series() {
    let Some(root) = fixtures() else {
        return;
    };
    let input = bundle(&root, "CF01", "CulvertFlap.p01.tmp.hdf");
    let native = root.join("runs/CF01/n1/CulvertFlap.p01.hdf");
    let model = Model::from_bundle(&input, Some(&native)).unwrap();
    let output = Engine::new(&model).run().unwrap();
    assert_eq!(output.solves, 1_988);
    check_both_starts("CF01", &input, &native);
}

#[test]
fn variable_lateral_culvert_preserves_native_starting_profile() {
    let Some(root) = fixtures() else {
        return;
    };
    let input = bundle(&root, "LC01", "LatWeirCulverts.p01.tmp.hdf");
    let native = root.join("runs/LC01/n1/LatWeirCulverts.p01.hdf");
    check_both_starts("LC01", &input, &native);
}

#[test]
fn beaver_pool_connection_preserves_native_starting_profile() {
    let Some(root) = fixtures() else {
        return;
    };
    for case in ["SC01", "SCrev", "SCflapForward", "SCflapReverse"] {
        let native = root.join(format!("runs/{case}/n1/Beaver_LS_SAConn.p01.hdf"));
        if case != "SC01" && !native.is_file() {
            continue;
        }
        let input = bundle(&root, case, "Beaver_LS_SAConn.p01.tmp.hdf");
        check_both_starts(case, &input, &native);
    }
}

#[test]
fn river_crossings_preserve_native_cross_section_series() {
    let Some(root) = fixtures() else {
        eprintln!(
            "Set FAST_UNSTEADY_STRUCTURE_FIXTURES to run the river-crossing differential check."
        );
        return;
    };
    for (case, project, plan) in [
        ("JH01", "JunctionHydraulics", "01"),
        ("JH02", "JunctionHydraulics", "02"),
        ("3R01", "3ReachUnsteady", "01"),
        ("UE02", "UnsteadyEncroachment", "02"),
        ("CU01", "Beav_Culvert", "01"),
    ] {
        let b = bundle(&root, case, &format!("{project}.p{plan}.tmp.hdf"));
        let oracle = root.join(format!("runs/{case}/n1/{project}.p{plan}.hdf"));
        check_both_starts(case, &b, &oracle);
    }
}

fn check_both_starts(case: &str, bundle: &Bundle, oracle: &Path) {
    let native = H5::open(oracle).unwrap();
    let summary = XS_TS.replace("Unsteady Time Series", "Summary Output");
    let (_, expected) = native
        .f32_array(&format!("{summary}/Starting Differences WSE"))
        .unwrap();
    let (_, expected_flow) = native
        .f32_array(&format!("{summary}/Starting Differences Q"))
        .unwrap();
    for source in [Some(oracle), None] {
        let model = Model::from_bundle(bundle, source).unwrap();
        let out = Engine::new(&model).run().unwrap();
        let label = format!("{case} {:?}", model.ic.source);
        assert_native_bits(
            &label,
            "initial WSE",
            &out.start_wse[0],
            &expected[..model.net.nodes],
        );
        assert_native_bits(
            &label,
            "initial flow",
            &out.start_q[0],
            &expected_flow[..model.net.nodes],
        );
        check_sections(&label, &out, &native);
    }
}
