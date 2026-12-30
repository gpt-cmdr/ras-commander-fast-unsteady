//! What a run did stands alike in its receipt, in its results and in the summary of a batch.

#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{Scratch, courant, plan, text, wave, write_plan};
use fast_unsteady_bundle::hdf::H5;
use serde_json::{Value, json};
use std::path::Path;

const SUMMARY: &str = "Results/Unsteady/Summary";
const STRICT: &str = "solver.strict_volume";
const SWITCH: &str = "FAST_UNSTEADY_2D_RAIN_SUM_ORDER";

fn run(args: &[&str], settings: &[(&str, &str)]) -> Value {
    let mut command = common::cli();
    let done = command
        .args(args)
        .args(["--solver", "faer"])
        .envs(settings.iter().copied())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&done.stderr);
    assert!(
        matches!(done.status.code(), Some(0 | 4)),
        "{args:?}: {stderr}"
    );
    serde_json::Deserializer::from_slice(&done.stdout)
        .into_iter()
        .last()
        .unwrap()
        .unwrap()
}

/// The marks on the results, in the order of `NAMES`.
const NAMES: [&str; 4] = [
    "Fast Unsteady Unqualified Features Used",
    "Fast Unsteady Assumption Switches",
    "Fast Unsteady Rain Scale",
    "Fast Unsteady Physics",
];

fn marks(result: &Path) -> [Option<String>; 4] {
    let h5 = H5::open(result).unwrap();
    let attrs = h5.attrs(SUMMARY).unwrap();
    NAMES.map(|name| attrs.get(name).map(|v| v.as_text().unwrap().to_owned()))
}

#[test]
fn a_solve_and_its_batches_record_the_same_run() {
    let scratch = Scratch::new("provenance");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let graph = scratch.path("graph.toml");
    let storm = "[[storms]]\nname = \"s\"\nrain_scale = 1.25\n";
    std::fs::write(
        &graph,
        format!("{storm}[nodes.a]\nplan = {:?}\n", text(&plan)),
    )
    .unwrap();
    let alone = scratch.path("alone.hdf");
    let [storms, solves] = ["storms", "solves"].map(|name| scratch.path(name));

    let grant = ["--allow-unqualified-feature", STRICT];
    let on = [("FAST_UNSTEADY_STRICT_VOLUME", "1"), (SWITCH, "1")];
    let solve = [
        "solve",
        text(&plan),
        "--out",
        text(&alone),
        "--rain-scale",
        "1.25",
    ];
    let ensemble = [
        "solve-ensemble",
        text(&plan),
        "--rain-scales",
        "1.25",
        "--out-dir",
    ];
    let dag = [
        "solve-dag",
        "--graph",
        text(&graph),
        "--out-dir",
        text(&solves),
    ];
    let receipt = run(&[&solve[..], &grant].concat(), &on);
    let ensemble = run(&[&ensemble[..], &[text(&storms)], &grant].concat(), &on);
    let dag = run(&[&dag[..], &grant].concat(), &on);

    let provenance = json!({
        "physics": "hecras-702",
        "linear_solver": "faer",
        "execution_target": "host",
        "granted": [STRICT],
        "unqualified_features_used": [STRICT, SWITCH],
        "assumption_switches": [SWITCH],
        "corrections": [],
        "rain_scale": 1.25,
        "solver": "faer",
        "accuracy_tier": "unqualified",
    });
    assert_eq!(receipt["provenance"], provenance);
    assert_eq!(
        receipt["unqualified_features_used"],
        json!([STRICT, SWITCH])
    );
    assert_eq!(receipt["assumption_switches"], json!([SWITCH]));
    let entries = [
        &ensemble["solve_ensemble"]["per_storm"][0],
        &dag["solve_dag"]["per_solve"][0],
    ];
    for entry in entries {
        assert_eq!(entry["provenance"], provenance);
        assert_eq!(entry["rain_scale"], 1.25);
        assert_eq!(entry["exit_code"], receipt["exit_code"]);
        for key in ["unqualified_features_used", "assumption_switches"] {
            assert_eq!(entry[key], receipt[key], "{key}");
        }
        let expected = [
            Some(format!("{STRICT}; {SWITCH}")),
            Some(SWITCH.to_owned()),
            Some("1.25".to_owned()),
            None,
        ];
        assert_eq!(marks(&alone), expected);
        assert_eq!(marks(Path::new(entry["out"].as_str().unwrap())), expected);
    }
}

/// A real solved HDF carries the four permanent attributes on `Results/Unsteady`, valid
/// JSON provenance agreeing with the receipt, and the exact banner at the head of the
/// compute messages — on a plain run and on an unqualified one alike.
#[test]
fn a_solved_hdf_carries_permanent_provenance_and_banner() {
    let scratch = Scratch::new("provenance-hdf");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    for (name, extra, settings) in [
        ("plain.hdf", Vec::new(), Vec::new()),
        ("named.hdf", vec!["--ruleset", "6.6"], Vec::new()),
        (
            "experimental.hdf",
            vec![
                "--allow-unqualified-feature",
                STRICT,
                "--rain-scale",
                "1.25",
            ],
            vec![("FAST_UNSTEADY_STRICT_VOLUME", "1"), (SWITCH, "1")],
        ),
    ] {
        let out = scratch.path(name);
        let receipt = run(
            &[&["solve", text(&plan), "--out", text(&out)][..], &extra].concat(),
            &settings,
        );
        let h5 = H5::open(&out).unwrap();
        let attrs = h5.attrs("Results/Unsteady").unwrap();
        let get = |n: &str| {
            attrs
                .get(n)
                .unwrap_or_else(|| panic!("{name}: {n}"))
                .as_text()
                .unwrap()
                .to_owned()
        };
        assert_eq!(get("Fast Unsteady Solver"), "faer", "{name}");
        assert_eq!(get("Fast Unsteady Execution Target"), "host", "{name}");
        let tier = get("Fast Unsteady Accuracy Tier");
        assert_eq!(
            tier,
            receipt["engine_report"]["accuracy_tier"].as_str().unwrap(),
            "{name}: HDF tier and receipt tier agree"
        );
        assert_eq!(
            tier,
            receipt["provenance"]["accuracy_tier"].as_str().unwrap()
        );
        let parsed: Value = serde_json::from_str(&get("Fast Unsteady Provenance")).unwrap();
        for (key, receipt_key) in [
            ("physics", "physics"),
            ("execution_target", "execution_target"),
            ("accuracy_tier", "accuracy_tier"),
            ("unqualified_features_used", "unqualified_features_used"),
            ("assumption_switches", "assumption_switches"),
            ("corrections", "corrections"),
            ("rain_scale", "rain_scale"),
        ] {
            assert_eq!(
                parsed[key], receipt["provenance"][receipt_key],
                "{name}: {key}"
            );
        }
        assert_eq!(parsed["linear_solver"], "faer", "{name}");
        assert!(
            parsed["producer"]
                .as_str()
                .unwrap()
                .starts_with("ras-commander-fast-unsteady ")
        );
        // The banner heads the compute messages, byte for byte as documented.
        let image = fast_unsteady_h5::image::read_image(&out).unwrap();
        let raw = &image
            .datasets
            .iter()
            .find(|d| d.name == "Results/Summary/Compute Messages (text)")
            .unwrap()
            .data;
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let messages = String::from_utf8(raw[..end].to_vec()).unwrap();
        let version = parsed["producer"]
            .as_str()
            .unwrap()
            .strip_prefix("ras-commander-fast-unsteady ")
            .unwrap();
        let unqualified = receipt["provenance"]["unqualified_features_used"]
            .as_array()
            .unwrap();
        if name == "named.hdf" {
            assert_eq!(receipt["ruleset_requested"], true);
            assert!(unqualified.contains(&json!("ruleset.named")));
            assert_eq!(tier, "unqualified");
        }
        let experimental = tier == "unqualified" || !unqualified.is_empty();
        let mut lines = messages.lines();
        assert_eq!(
            lines.next().unwrap(),
            format!(
                "[ras-commander-fast-unsteady {version} | solver=faer | target=host | physics={} | tier={tier}{}]",
                receipt["provenance"]["physics"].as_str().unwrap(),
                if experimental { " (EXPERIMENTAL)" } else { "" }
            ),
            "{name}"
        );
        if experimental {
            let listed: Vec<&str> = unqualified.iter().map(|v| v.as_str().unwrap()).collect();
            assert_eq!(
                lines.next().unwrap(),
                format!(
                    "*** EXPERIMENTAL / UNQUALIFIED RUN *** (unqualified=[{}], corrections=[])",
                    listed.join(", ")
                ),
                "{name}"
            );
        } else {
            assert!(!messages.contains("(EXPERIMENTAL)"), "{name}");
        }
        if name == "experimental.hdf" {
            assert!(experimental && !unqualified.is_empty());
        }
        // Standard identity on the standalone 2D tree, and no stale prototype mark.
        assert_eq!(get("Program Name"), "ras-commander-fast-unsteady", "{name}");
        assert_eq!(get("Type of Run"), "Unsteady Flow Analysis", "{name}");
        assert!(attrs.contains_key("Simulation Time Window"), "{name}");
        assert!(attrs.contains_key("Plan Title"), "{name}");
        assert!(!attrs.contains_key("Fast Unsteady Not Computed"), "{name}");
        let names: Vec<&str> = image.datasets.iter().map(|d| d.name.as_str()).collect();
        assert!(
            names.contains(&"Results/Summary/Compute Messages (rtf)"),
            "{name}"
        );
        assert!(
            names.contains(&"Results/Summary/Compute Processes"),
            "{name}"
        );
    }
}

/// What is as in HEC-RAS 7.0.2 leaves no mark in the results, and a grant that was not used is
/// named as granted only.
#[test]
fn a_default_run_is_not_marked() {
    let scratch = Scratch::new("provenance-default");
    let plan = write_plan(&scratch.path("plan"), &plan(&wave(500.0)));
    let [plain, spelled] = ["plain.hdf", "spelled.hdf"].map(|name| scratch.path(name));
    let receipt = run(&["solve", text(&plan), "--out", text(&plain)], &[]);
    assert_eq!(receipt["provenance"]["rain_scale"], 1.0);
    assert_eq!(receipt["provenance"]["granted"], json!([]));
    assert!(receipt.get("unqualified_features_used").is_none());

    let more = ["--physics", "auto", "--rain-scale", "1"];
    let grant = ["--allow-unqualified-feature", "physics.swe_sx"];
    let solve = ["solve", text(&plan), "--out", text(&spelled)];
    let receipt = run(&[&solve[..], &more, &grant].concat(), &[]);
    assert_eq!(receipt["provenance"]["physics"], "hecras-702");
    assert_eq!(receipt["provenance"]["granted"], json!(["physics.swe_sx"]));
    assert_eq!(
        receipt["provenance"]["unqualified_features_used"],
        json!([])
    );

    for result in [&plain, &spelled] {
        assert_eq!(marks(result), [None, None, None, None]);
    }
    let (plain, spelled) = (H5::open(&plain).unwrap(), H5::open(&spelled).unwrap());
    assert_eq!(plain.difference(&spelled, "Results").unwrap(), None);
}

/// A slab run ends with a state file and no result. Its receipt names the feature it used, and
/// without the grant nothing is written.
#[test]
fn a_slab_run_names_itself_in_its_receipt() {
    const SLAB: &str = "run.slab_checkpoint";
    let scratch = Scratch::new("provenance-slab");
    let mut stepping = plan(&wave(500.0));
    courant(&mut stepping);
    let plan = write_plan(&scratch.path("plan"), &stepping);
    let [state, out] = ["end.state", "slab.hdf"].map(|name| scratch.path(name));
    let slab = [
        ("FAST_UNSTEADY_STATE_OUT", text(&state)),
        ("FAST_UNSTEADY_SLAB_END_HOURS", "1"),
    ];
    let solve = [
        "solve",
        text(&plan),
        "--out",
        text(&out),
        "--solver",
        "faer",
    ];
    let refused = common::cli().args(solve).envs(slab).output().unwrap();
    assert_eq!(refused.status.code(), Some(3));
    assert!(!state.exists() && !out.exists());

    let grant = ["--allow-unqualified-feature", SLAB];
    let receipt = run(&[&solve[..4], &grant].concat(), &slab);
    assert_eq!(receipt["verdict"], "slab_state_written");
    assert_eq!(receipt["unqualified_features_used"], json!([SLAB]));
    assert_eq!(receipt["provenance"]["execution_target"], "host");
    assert!(state.exists() && !out.exists());
}
