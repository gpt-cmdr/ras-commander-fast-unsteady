//! The native-result hashes line up with the evidence rows they belong to.
//!
//! `equivalence/native-results.json` lists, by row position, the sha256 of the HEC-RAS result file
//! each row of `equivalence/evidence.json` was graded against, or says why no hash is listed. Both
//! files are embedded when this test executable is built, so the checks need no data and run
//! wherever the executable runs.

use serde_json::Value;

const EVIDENCE: &str = include_str!("../../../equivalence/evidence.json");
const NATIVE: &str = include_str!("../../../equivalence/native-results.json");

const STATES: [&str; 5] = [
    "recorded",
    "partial",
    "not_recorded",
    "not_credited",
    "nothing_compared",
];
const TIES: [&str; 4] = [
    "final_sweep_report",
    "credited_report",
    "baseline_search",
    "not_shown",
];

fn evidence_rows() -> Vec<Value> {
    serde_json::from_str(EVIDENCE).expect("evidence.json parses")
}

fn native_rows() -> Vec<Value> {
    let doc: Value = serde_json::from_str(NATIVE).expect("native-results.json parses");
    assert_eq!(doc["schema"], 1, "unknown schema");
    assert!(
        doc["about"].as_str().is_some_and(|text| !text.is_empty()),
        "the file says what it lists"
    );
    doc["rows"].as_array().expect("rows is an array").clone()
}

fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value[key]
        .as_str()
        .unwrap_or_else(|| panic!("{key} is not text in {value}"))
}

fn is_sha256(candidate: &str) -> bool {
    candidate.len() == 64
        && candidate
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

#[test]
fn every_evidence_row_has_one_entry_in_order() {
    let evidence = evidence_rows();
    let native = native_rows();
    assert_eq!(
        native.len(),
        evidence.len(),
        "native-results.json needs one entry per evidence.json row"
    );
    for (index, (evidence_row, native_row)) in evidence.iter().zip(&native).enumerate() {
        let number = index as u64 + 1;
        assert_eq!(
            evidence_row["row"].as_u64(),
            Some(number),
            "evidence row {number}"
        );
        assert_eq!(
            native_row["row"].as_u64(),
            Some(number),
            "entries run 1..n in evidence.json order"
        );
        for key in ["project", "plan", "geom", "hec_version"] {
            assert_eq!(
                text(native_row, key),
                text(evidence_row, key),
                "row {number}: {key} differs from evidence.json"
            );
        }
    }
}

#[test]
fn states_and_hashes_are_well_formed() {
    for row in native_rows() {
        let number = row["row"].as_u64().expect("row number");
        let state = text(&row, "state");
        assert!(
            STATES.contains(&state),
            "row {number}: unknown state {state}"
        );
        assert!(!text(&row, "note").is_empty(), "row {number}: empty note");

        let native = row["native"].as_array().cloned().unwrap_or_default();
        let mut seen: Vec<&str> = Vec::new();
        for item in &native {
            let sha = text(item, "sha256");
            assert!(
                is_sha256(sha),
                "row {number}: {sha} is not a lowercase sha256"
            );
            assert!(!seen.contains(&sha), "row {number}: {sha} is listed twice");
            seen.push(sha);
            let tie = text(item, "tie");
            assert!(TIES.contains(&tie), "row {number}: unknown tie {tie}");
        }
        let shown = native
            .iter()
            .filter(|item| text(item, "tie") != "not_shown")
            .count();
        let not_held = row["not_held_sha256"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        for item in &not_held {
            let sha = item.as_str().unwrap_or("");
            assert!(
                is_sha256(sha),
                "row {number}: {sha} is not a lowercase sha256"
            );
            assert!(
                !seen.contains(&sha),
                "row {number}: {sha} is both held and not held"
            );
        }

        match state {
            "recorded" => assert!(
                !native.is_empty() && shown == native.len() && not_held.is_empty(),
                "row {number}: a recorded row lists only hashes whose tie is shown"
            ),
            "partial" => assert!(
                shown > 0 && (shown < native.len() || !not_held.is_empty()),
                "row {number}: a partial row lists what is held and names what is missing"
            ),
            "not_recorded" => assert!(
                !native.is_empty() && shown == 0,
                "row {number}: a not-recorded row lists held files whose tie is not shown"
            ),
            _ => assert!(
                native.is_empty() && not_held.is_empty(),
                "row {number}: state {state} lists no hash"
            ),
        }
    }
}

#[test]
fn refused_rows_compared_nothing() {
    let evidence = evidence_rows();
    let native = native_rows();
    for (evidence_row, native_row) in evidence.iter().zip(&native) {
        let refused = text(evidence_row, "status") == "refused";
        let nothing = text(native_row, "state") == "nothing_compared";
        assert_eq!(
            refused, nothing,
            "row {}: a refused row compares nothing, and only a refused row does",
            native_row["row"]
        );
    }
}

#[test]
fn the_file_names_no_private_path() {
    for needle in ["/mnt/", ":\\\\", "job "] {
        assert!(
            !NATIVE.contains(needle),
            "native-results.json must not contain {needle:?}"
        );
    }
}
