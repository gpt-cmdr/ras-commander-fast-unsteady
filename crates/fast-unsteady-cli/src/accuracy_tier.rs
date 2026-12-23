//! Accuracy tier of a solve, from the evidence-only qualification table.
//!
//! The tier is looked up by (route, solver, platform) in `accuracy_tiers.json`, the one
//! reviewable file that records which combinations native HEC-RAS comparisons have qualified.
//! It is never inferred from the solver name. A combination the table does not list reports
//! `unqualified`, and so does any solve that uses an unqualified feature.

use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The table source, embedded at build time.
pub const TABLE_JSON: &str = include_str!("accuracy_tiers.json");

/// The tier reported for combinations without qualified evidence.
pub const UNQUALIFIED: &str = "unqualified";

/// Features that are admitted by default but whose native qualification is L2 (WSE 0.01 ft,
/// flow 1e-3 relative, volume error within 0.1% of the native basis), never L1. A solve that
/// uses one is capped at L2 whatever its route entry says: the route entry's L1 rows do not
/// include rainfall or adaptive-step solves (Chippewa_2D p02, docs/2d-rain-adaptive.md). The
/// free-flow broad-crested inline sluice (Q-019) is capped the same way: its retained Linux
/// solves are within the L2 bounds, and lifting the cap needs the Windows CI L1 result. Pump
/// rules and ramps, inline culverts and weirs, encroachment plans and gated same-mesh
/// connections were graded L2 against Linux Wine natives (docs/known-gaps.md).
pub const L2_CAPPED_FEATURES: [&str; 9] = [
    "event.2d_rainfall",
    "plan.2d_adaptive_time_step",
    "geometry.same_mesh_connection",
    "geometry.inline_gate_sluice_broad",
    "bc.pump_rules",
    "geometry.pump_ramps",
    "plan.encroachments",
    "structure.inline_culvert",
    "structure.inline_weir_only",
];

#[derive(Debug, Deserialize)]
pub struct Table {
    // Read by the table tests and by reviewers of the JSON; the CLI itself does not need it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub schema: String,
    #[cfg_attr(not(test), allow(dead_code))]
    pub rule: String,
    pub evidence: BTreeMap<String, Evidence>,
    pub entries: Vec<Entry>,
}

#[derive(Debug, Deserialize)]
pub struct Evidence {
    pub sha256: String,
    // Read by the table tests and by reviewers of the JSON; the CLI itself does not need it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub description: String,
}

#[derive(Debug, Deserialize)]
pub struct Entry {
    pub route: String,
    pub solver: String,
    pub platform: String,
    pub tier: String,
    pub evidence: Vec<String>,
    // Read by the table tests and by reviewers of the JSON; the CLI itself does not need it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub basis: String,
}

/// The parsed table. The tests check that it parses, so a malformed edit fails CI.
pub fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| serde_json::from_str(TABLE_JSON).expect("accuracy_tiers.json parses"))
}

/// The platform key of this build, for example `windows-x86_64` or `linux-x86_64`.
pub fn platform() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// The table entry for one combination, if any.
pub fn lookup(route: &str, solver: &str, platform: &str) -> Option<&'static Entry> {
    table()
        .entries
        .iter()
        .find(|e| e.route == route && e.solver == solver && e.platform == platform)
}

/// The tier for one solve: the table tier, or `unqualified` when the combination is not
/// listed or the solve used an unqualified feature.
#[cfg_attr(not(test), allow(dead_code))]
pub fn tier(
    route: &str,
    solver: &str,
    platform: &str,
    unqualified_features: &[&str],
) -> &'static str {
    tier_for_features(route, solver, platform, unqualified_features, &[])
}

/// As [`tier`], also capping an L1 entry at L2 when the solve uses a feature in
/// [`L2_CAPPED_FEATURES`]. `used_features` lists the supported feature keys of the solve.
pub fn tier_for_features(
    route: &str,
    solver: &str,
    platform: &str,
    unqualified_features: &[&str],
    used_features: &[&str],
) -> &'static str {
    if !unqualified_features.is_empty() {
        return UNQUALIFIED;
    }
    match lookup(route, solver, platform) {
        Some(e) if e.tier == "L1" && capped_by(used_features).is_some() => "L2",
        Some(e) => e.tier.as_str(),
        None => UNQUALIFIED,
    }
}

/// The first used feature that caps the tier at L2, if any.
pub fn capped_by(used_features: &[&str]) -> Option<&'static str> {
    L2_CAPPED_FEATURES
        .iter()
        .copied()
        .find(|k| used_features.contains(k))
}

/// Dataset families a route declares L2-only, whatever its tier says (coordinator ruling D-3,
/// 2026-12-09). Each entry is (route, statement).
///
/// U2D-12: on a standalone 2D area native selects a partial active grid at each step start and
/// writes its percentage per computation row. The diffusion-wave engine's series is declared
/// L2-only; it is not claimed bitwise, and no refusal applies.
pub const L2_ONLY_DATASETS: &[(&str, &str)] = &[(
    "2d_diffusion_wave",
    "Computations/Percent Active Cells (U2D-12, active-grid selection on standalone 2D areas)",
)];

/// Adds `accuracy_tier`, `accuracy_platform` and `accuracy_tier_evidence` to an engine
/// report that names its route and solver, `accuracy_tier_cap` when a used feature caps the
/// tier at L2, and `accuracy_l2_only_datasets` when the route declares dataset families
/// L2-only. Other values are left unchanged.
pub fn annotate(engine_report: &mut Value, unqualified_features: &[&str], used_features: &[&str]) {
    let Some(obj) = engine_report.as_object() else {
        return;
    };
    let (Some(route), Some(solver)) = (
        obj.get("route").and_then(Value::as_str),
        obj.get("solver").and_then(Value::as_str),
    ) else {
        return;
    };
    let platform = platform();
    let tier = tier_for_features(
        route,
        solver,
        &platform,
        unqualified_features,
        used_features,
    );
    let evidence: Vec<Value> = if unqualified_features.is_empty() {
        lookup(route, solver, &platform)
            .map(|e| {
                e.evidence
                    .iter()
                    .map(|id| json!({"id": id, "sha256": table().evidence[id].sha256}))
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let cap = if unqualified_features.is_empty()
        && lookup(route, solver, &platform).is_some_and(|e| e.tier == "L1")
    {
        capped_by(used_features)
    } else {
        None
    };
    let l2_only: Vec<&str> = L2_ONLY_DATASETS
        .iter()
        .filter(|(declared_route, _)| *declared_route == route)
        .map(|(_, statement)| *statement)
        .collect();
    engine_report["accuracy_tier"] = json!(tier);
    engine_report["accuracy_platform"] = json!(platform);
    engine_report["accuracy_tier_evidence"] = json!(evidence);
    if let Some(key) = cap {
        engine_report["accuracy_tier_cap"] = json!({
            "tier": "L2",
            "feature": key,
            "reason": "this feature is qualified against native HEC-RAS at L2, not L1",
        });
    }
    if !l2_only.is_empty() {
        engine_report["accuracy_l2_only_datasets"] = json!(l2_only);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    const TIERS: [&str; 3] = ["L1", "L2", UNQUALIFIED];

    #[test]
    fn table_parses_with_its_schema() {
        assert_eq!(table().schema, "fast-unsteady-accuracy-tiers/v1");
        assert!(!table().rule.is_empty());
        assert!(!table().entries.is_empty());
    }

    #[test]
    fn every_entry_cites_evidence_with_a_sha256() {
        for e in &table().entries {
            assert!(TIERS.contains(&e.tier.as_str()), "bad tier {:?}", e);
            assert!(!e.evidence.is_empty(), "entry without evidence: {:?}", e);
            assert!(!e.basis.is_empty(), "entry without basis: {:?}", e);
            for id in &e.evidence {
                let ev = table()
                    .evidence
                    .get(id)
                    .unwrap_or_else(|| panic!("entry {e:?} cites unknown evidence {id}"));
                assert_eq!(ev.sha256.len(), 64, "evidence {id} sha256 length");
                assert!(
                    ev.sha256
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                    "evidence {id} sha256 is not lowercase hex"
                );
                assert!(
                    !ev.description.is_empty(),
                    "evidence {id} without description"
                );
            }
        }
    }

    #[test]
    fn every_evidence_record_is_cited() {
        let cited: BTreeSet<&str> = table()
            .entries
            .iter()
            .flat_map(|e| e.evidence.iter().map(String::as_str))
            .collect();
        for id in table().evidence.keys() {
            assert!(
                cited.contains(id.as_str()),
                "evidence {id} is not cited by any entry"
            );
        }
    }

    #[test]
    fn keys_are_unique() {
        let mut seen = BTreeSet::new();
        for e in &table().entries {
            assert!(
                seen.insert((e.route.as_str(), e.solver.as_str(), e.platform.as_str())),
                "duplicate entry {e:?}"
            );
        }
    }

    /// The 84502 pair: AQ ran Chippewa p02 SWE-ELM on Linux with GPU AMG and with the default
    /// oneMKL CPU path. Neither matched native HEC-RAS, so neither may report a tier.
    #[test]
    fn pair_84502_swe_elm_on_linux_is_not_qualified() {
        let none: [&str; 0] = [];
        assert_ne!(tier("2d_swe_elm", "gpu-amg", "linux-x86_64", &none), "L2");
        assert_ne!(tier("2d_swe_elm", "gpu-amg", "linux-x86_64", &none), "L1");
        assert_ne!(tier("2d_swe_elm", "mkl", "linux-x86_64", &none), "L1");
        assert_ne!(tier("2d_swe_elm", "mkl", "linux-x86_64", &none), "L2");
        assert_eq!(
            tier("2d_swe_elm", "mkl", "linux-x86_64", &none),
            UNQUALIFIED
        );
    }

    /// The AMG solvers are opt-in and experimental and are capped at L2: no entry may grant
    /// either of them L1, and a combination without an entry reports unqualified.
    #[test]
    fn the_amg_solvers_never_report_l1() {
        for e in &table().entries {
            if e.solver == "amg" || e.solver == "gpu-amg" {
                assert_ne!(e.tier, "L1", "{e:?}");
            }
        }
        let none: [&str; 0] = [];
        assert_eq!(
            tier("2d_swe_elm", "amg", "linux-x86_64", &none),
            UNQUALIFIED
        );
    }

    /// The earlier L2 for GPU AMG on the diffusion wave came from a build that was never
    /// distributed. The row stays unqualified until the release grade of the exact shipped plugin
    /// file is recorded; whoever restores L2 changes this test together with that receipt.
    #[test]
    fn gpu_amg_on_the_diffusion_wave_is_unqualified_until_the_shipped_file_is_graded() {
        let none: [&str; 0] = [];
        assert_eq!(
            tier("2d_diffusion_wave", "gpu-amg", "linux-x86_64", &none),
            UNQUALIFIED
        );
    }

    #[test]
    fn the_solver_name_alone_never_grants_a_tier() {
        let none: [&str; 0] = [];
        // mkl and native-skyline have qualified entries on Windows only.
        assert_eq!(
            tier("fd1d", "native-skyline", "linux-x86_64", &none),
            UNQUALIFIED
        );
        assert_eq!(
            tier("2d_diffusion_wave", "mkl", "linux-x86_64", &none),
            UNQUALIFIED
        );
        assert_eq!(
            tier("2d_diffusion_wave", "faer", "windows-x86_64", &none),
            UNQUALIFIED
        );
        assert_eq!(
            tier("no_such_route", "mkl", "windows-x86_64", &none),
            UNQUALIFIED
        );
    }

    #[test]
    fn windows_entries_carry_their_windows_evidence() {
        let none: [&str; 0] = [];
        assert_eq!(tier("2d_swe_elm", "mkl", "windows-x86_64", &none), "L1");
        assert_eq!(tier("fv1d", "mkl", "windows-x86_64", &none), "L2");
        let e = lookup("2d_swe_elm", "mkl", "windows-x86_64").unwrap();
        assert!(e.evidence.iter().any(|id| id == "rescore-ce73515"));
    }

    /// U2D-12 (ruling D-3): the plan report says the active-cell series is L2-only. The tier
    /// itself is unchanged by the declaration.
    #[test]
    fn the_diffusion_wave_route_declares_percent_active_cells_l2_only() {
        for unqualified in [&[][..], &["plan.breach"][..]] {
            let mut report = json!({"route": "2d_diffusion_wave", "solver": "mkl"});
            annotate(&mut report, unqualified, &[]);
            let declared = report["accuracy_l2_only_datasets"]
                .as_array()
                .expect("a declared L2-only list");
            assert_eq!(declared.len(), 1);
            assert!(
                declared[0]
                    .as_str()
                    .is_some_and(|s| s.contains("Percent Active Cells") && s.contains("U2D-12"))
            );
            assert_eq!(
                report["accuracy_tier"],
                json!(tier("2d_diffusion_wave", "mkl", &platform(), unqualified))
            );
        }
    }

    #[test]
    fn other_routes_declare_no_l2_only_datasets() {
        for route in ["fd1d", "fv1d", "fv1d_crossings", "2d_swe_elm"] {
            let mut report = json!({"route": route, "solver": "mkl"});
            annotate(&mut report, &[], &[]);
            assert!(report.get("accuracy_l2_only_datasets").is_none(), "{route}");
        }
    }

    #[test]
    fn an_unqualified_feature_makes_the_solve_unqualified() {
        let used = ["plan.breach"];
        assert_eq!(
            tier("2d_diffusion_wave", "mkl", "windows-x86_64", &used),
            UNQUALIFIED
        );
    }

    /// Every rescore report with the route and solver the CLI recorded for it, so each Windows
    /// tier can be recomputed instead of trusted. Built from rescore-ce73515 and the #58 gate.
    const ROWS_JSON: &str = include_str!("accuracy_tier_rows.json");
    const RESCORE: &str = "rescore-ce73515";

    #[derive(Debug, Deserialize)]
    struct Rows {
        verdicts: Verdicts,
        not_listed: NotListed,
        rows: Vec<Row>,
    }

    #[derive(Debug, Deserialize)]
    struct Verdicts {
        evidence: String,
        sha256: String,
        reports: usize,
    }

    #[derive(Debug, Deserialize)]
    struct NotListed {
        count: usize,
    }

    #[derive(Debug, Deserialize)]
    struct Row {
        row: String,
        verdict: String,
        route: Option<String>,
        solver: Option<String>,
        platform: String,
        excluded: Option<String>,
    }

    fn rows() -> Rows {
        serde_json::from_str(ROWS_JSON).expect("accuracy_tier_rows.json parses")
    }

    fn strength(tier: &str) -> u8 {
        match tier {
            "L1" => 0,
            "L2" => 1,
            _ => 2,
        }
    }

    #[test]
    fn the_row_list_is_the_cited_rescore_complete() {
        let r = rows();
        assert_eq!(r.verdicts.evidence, RESCORE);
        assert_eq!(r.verdicts.sha256, table().evidence[RESCORE].sha256);
        assert_eq!(r.rows.len() + r.not_listed.count, r.verdicts.reports);
        let names: BTreeSet<&str> = r.rows.iter().map(|x| x.row.as_str()).collect();
        assert_eq!(names.len(), r.rows.len(), "duplicate row name");
    }

    /// The rule says the tier is the weakest verdict across the cited rows. Recompute it for
    /// every entry that cites the rescore, and require the basis to count all of its rows.
    #[test]
    fn each_rescore_entry_is_the_weakest_of_all_its_rows() {
        let r = rows();
        for e in table()
            .entries
            .iter()
            .filter(|e| e.evidence.iter().any(|id| id == RESCORE))
        {
            let mine: Vec<&Row> = r
                .rows
                .iter()
                .filter(|x| {
                    x.route.as_deref() == Some(e.route.as_str())
                        && x.solver.as_deref() == Some(e.solver.as_str())
                        && x.platform == e.platform
                })
                .collect();
            assert!(!mine.is_empty(), "entry {e:?} has no rescore rows");
            let weakest = mine
                .iter()
                .map(|x| x.verdict.as_str())
                .max_by_key(|v| strength(v))
                .unwrap();
            assert_eq!(e.tier, weakest, "entry {e:?} tier is not its weakest row");
            assert!(
                e.basis.starts_with(&format!("{} rows", mine.len())),
                "entry {e:?} basis does not count its {} rows",
                mine.len()
            );
        }
    }

    /// No routed row is left out of the table, and a row without a route says why. An excluded
    /// row that is not L1 must be one the CLI refuses, so it can never report a tier.
    #[test]
    fn every_row_is_counted_or_explicitly_excluded() {
        for x in rows().rows {
            match (&x.route, &x.solver) {
                (Some(route), Some(solver)) => {
                    let e = lookup(route, solver, &x.platform)
                        .unwrap_or_else(|| panic!("row {} has no table entry", x.row));
                    assert!(
                        e.evidence.iter().any(|id| id == RESCORE),
                        "row {} entry does not cite the rescore",
                        x.row
                    );
                    assert!(x.excluded.is_none(), "row {} is routed and excluded", x.row);
                }
                _ => {
                    let why = x
                        .excluded
                        .as_deref()
                        .unwrap_or_else(|| panic!("row {} has no route and no reason", x.row));
                    if x.verdict != "L1" {
                        assert!(
                            why.starts_with("geometry.") || why.starts_with("plan."),
                            "non-L1 row {} is excluded without a CLI refusal key",
                            x.row
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn annotate_adds_the_tier_fields() {
        let mut report = json!({"route": "2d_swe_elm", "solver": "mkl"});
        annotate(&mut report, &[], &[]);
        let expected = tier("2d_swe_elm", "mkl", &platform(), &[]);
        assert_eq!(report["accuracy_tier"], expected);
        assert_eq!(report["accuracy_platform"], platform());
        assert!(report["accuracy_tier_evidence"].is_array());
        let mut null = Value::Null;
        annotate(&mut null, &[], &[]);
        assert!(null.is_null());
    }

    #[test]
    fn rain_and_courant_solves_are_capped_at_l2() {
        let none: [&str; 0] = [];
        let dw = ("2d_diffusion_wave", "mkl", "windows-x86_64");
        assert_eq!(tier(dw.0, dw.1, dw.2, &none), "L1");
        for used in [
            &["event.2d_rainfall"][..],
            &["plan.2d_adaptive_time_step"][..],
            &["event.2d_rainfall", "plan.2d_adaptive_time_step"][..],
        ] {
            assert_eq!(tier_for_features(dw.0, dw.1, dw.2, &none, used), "L2");
        }
        // Unrelated features leave the entry tier alone, and an unqualified feature still wins.
        assert_eq!(
            tier_for_features(dw.0, dw.1, dw.2, &none, &["geometry.2d_flow_areas"]),
            "L1"
        );
        assert_eq!(
            tier_for_features(dw.0, dw.1, dw.2, &["plan.breach"], &["event.2d_rainfall"]),
            UNQUALIFIED
        );
        // A combination with no entry never gains a tier from the cap.
        assert_eq!(
            tier_for_features(
                "2d_diffusion_wave",
                "faer",
                "windows-x86_64",
                &none,
                &["event.2d_rainfall"]
            ),
            UNQUALIFIED
        );
    }

    /// Q-019: a solve that uses the free-flow broad-crested sluice is capped at L2 on every
    /// route entry that would otherwise report L1, and the report names the feature.
    #[test]
    fn a_broad_sluice_solve_is_capped_at_l2() {
        use crate::dispatch::BROAD_SLUICE_KEY;
        let none: [&str; 0] = [];
        assert!(L2_CAPPED_FEATURES.contains(&BROAD_SLUICE_KEY));
        let fd = ("fd1d", "mkl", "windows-x86_64");
        assert_eq!(tier(fd.0, fd.1, fd.2, &none), "L1");
        assert_eq!(
            tier_for_features(fd.0, fd.1, fd.2, &none, &[BROAD_SLUICE_KEY]),
            "L2"
        );
        assert_eq!(capped_by(&[BROAD_SLUICE_KEY]), Some(BROAD_SLUICE_KEY));
        let mut report = json!({"route": fd.0, "solver": fd.1});
        annotate(&mut report, &[], &[BROAD_SLUICE_KEY]);
        if lookup(fd.0, fd.1, &platform()).is_some_and(|e| e.tier == "L1") {
            assert_eq!(report["accuracy_tier"], "L2");
            assert_eq!(report["accuracy_tier_cap"]["feature"], BROAD_SLUICE_KEY);
        }
        // An unqualified feature still wins over the cap; an unlisted solver gains no tier.
        assert_eq!(
            tier_for_features(fd.0, fd.1, fd.2, &["plan.breach"], &[BROAD_SLUICE_KEY]),
            UNQUALIFIED
        );
        assert_eq!(
            tier_for_features(fd.0, "no-such-solver", fd.2, &none, &[BROAD_SLUICE_KEY]),
            UNQUALIFIED
        );
    }

    #[test]
    fn annotate_records_the_l2_cap() {
        let mut report = json!({"route": "2d_diffusion_wave", "solver": "mkl"});
        annotate(&mut report, &[], &["event.2d_rainfall"]);
        let l1_here =
            lookup("2d_diffusion_wave", "mkl", &platform()).is_some_and(|e| e.tier == "L1");
        if l1_here {
            assert_eq!(report["accuracy_tier"], "L2");
            assert_eq!(report["accuracy_tier_cap"]["feature"], "event.2d_rainfall");
        } else {
            assert!(report.get("accuracy_tier_cap").is_none());
        }
        let mut plain = json!({"route": "2d_diffusion_wave", "solver": "mkl"});
        annotate(&mut plain, &[], &[]);
        assert!(plain.get("accuracy_tier_cap").is_none());
    }
}
