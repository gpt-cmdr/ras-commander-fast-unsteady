//! Accuracy tier of a solve, from the evidence-only qualification table.
//!
//! The tier is looked up by (route, solver, platform) in `accuracy_tiers.json`, the one
//! reviewable file that records which combinations native HEC-RAS comparisons have qualified.
//! It is never inferred from the solver name. A combination the table does not list reports
//! `unqualified`, and so does any solve that uses an unqualified feature, a feature in
//! [`UNQUALIFIED_FEATURES`], a feature its entry excludes, or a feature outside the list of an
//! entry that has one. A solve that corrected a native defect is `unqualified` too: the tiers
//! grade runs that reproduce HEC-RAS, defects included.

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
pub const L2_CAPPED_FEATURES: [&str; 10] = [
    "geometry.2d_independent_areas",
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

/// Features that are admitted by default but whose graded solves are not within the L2 bounds of
/// native's own run of the plan. A solve that uses one reports `unqualified` whatever its route
/// entry says, and the report gives the reason. Each entry is (feature, reason).
///
/// `units.si`: an SI plan is solved in US Customary units from tables narrowed to binary32,
/// which is what HEC-RAS computes for the same plan written in US Customary units. Native keeps
/// the converted tables of an SI plan in binary64, and its SI run differs from that
/// computation in the thin-film cells of rain-on-grid plans and in SWE-ELM plans by more than
/// the L2 bounds (docs/si-units.md).
///
/// [`REDONE_STEPS`]: known only when the run is over.
pub const UNQUALIFIED_FEATURES: [(&str, &str); 2] = [
    (
        "units.si",
        "an SI Units plan is solved as HEC-RAS solves the same plan written in US Customary \
         units; native keeps the converted tables of its SI run in double precision, and the \
         graded SI plans are not all within the L2 bounds of that run (docs/si-units.md)",
    ),
    REDONE_STEPS,
];

/// The `feature` that `accuracy_tier_cap` names on a run that took steps again in smaller pieces
/// because they did not converge, and the reason.
pub const REDONE_STEPS: (&str, &str) = (
    "steps.redone",
    "steps that did not converge were taken again in smaller pieces, where HEC-RAS accepts them \
     as they are; the tiers grade runs that repeat HEC-RAS step by step (--follow-ras-exactly, \
     docs/converged-steps.md)",
);

/// The `feature` that `accuracy_tier_cap` names on a corrected run, and the reason.
pub const CORRECTED: (&str, &str) = (
    "corrections",
    "the run corrected a native defect, so it differs from HEC-RAS on purpose; every graded run \
     reproduces the defects (docs/native-defects.md)",
);

/// The reason an entry's feature list gives for a feature outside it.
pub const OUTSIDE_ENTRY_REASON: &str =
    "no qualification row at the tier of this route, solver and platform uses this feature";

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
    /// The capability keys the entry's qualification rows exercised. An entry that lists them
    /// qualifies only solves whose supported features are all in the list; an entry without a
    /// list qualifies its whole route.
    #[serde(default)]
    pub features: Vec<String>,
    /// Capability keys that a graded row of this combination used without reaching the entry's
    /// tier, each with the reason. A solve that uses one reports `unqualified` with that reason.
    #[serde(default)]
    pub excluded: BTreeMap<String, String>,
}

impl Entry {
    /// The first used feature this entry does not qualify, with the reason: an excluded feature
    /// first, then, if the entry has a feature list, a feature outside the list.
    pub fn outside<'a>(&'a self, used_features: &[&'a str]) -> Option<(&'a str, &'a str)> {
        let excluded = used_features
            .iter()
            .copied()
            .find_map(|key| self.excluded.get(key).map(|reason| (key, reason.as_str())));
        if excluded.is_some() || self.features.is_empty() {
            return excluded;
        }
        used_features
            .iter()
            .copied()
            .find(|key| !self.features.iter().any(|listed| listed == key))
            .map(|key| (key, OUTSIDE_ENTRY_REASON))
    }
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
/// [`L2_CAPPED_FEATURES`], and reporting `unqualified` when it uses a feature in
/// [`UNQUALIFIED_FEATURES`] or one outside the list of an entry that has one. `used_features`
/// lists the supported feature keys of the solve.
pub fn tier_for_features(
    route: &str,
    solver: &str,
    platform: &str,
    unqualified_features: &[&str],
    used_features: &[&str],
) -> &'static str {
    if !unqualified_features.is_empty() || disqualified_by(used_features).is_some() {
        return UNQUALIFIED;
    }
    match lookup(route, solver, platform) {
        Some(e) if e.outside(used_features).is_some() => UNQUALIFIED,
        Some(e) if e.tier == "L1" && capped_by(used_features).is_some() => "L2",
        Some(e) => e.tier.as_str(),
        None => UNQUALIFIED,
    }
}

/// The first used feature in [`UNQUALIFIED_FEATURES`], with its reason.
pub fn disqualified_by(used_features: &[&str]) -> Option<(&'static str, &'static str)> {
    UNQUALIFIED_FEATURES
        .iter()
        .copied()
        .find(|(key, _)| used_features.contains(key))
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
/// tier at L2 or makes the solve unqualified, and `accuracy_l2_only_datasets` when the route
/// declares dataset families L2-only. Other values are left unchanged. `corrections` are the
/// corrections of native defects the run applied; with any, no tier and no evidence is claimed.
#[cfg(test)]
pub fn annotate(
    engine_report: &mut Value,
    unqualified_features: &[&str],
    used_features: &[&str],
    corrections: &[String],
) {
    annotate_with_cn_loss_mode(
        engine_report,
        unqualified_features,
        used_features,
        corrections,
        "windows",
    );
}

/// As [`annotate`], also recording `cn_loss_mode` (`"windows"` or `"linux"`) in the tier inputs.
pub fn annotate_with_cn_loss_mode(
    engine_report: &mut Value,
    unqualified_features: &[&str],
    used_features: &[&str],
    corrections: &[String],
    cn_loss_mode: &str,
) {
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
    let corrected = !corrections.is_empty();
    let tier = if corrected {
        UNQUALIFIED
    } else {
        tier_for_features(
            route,
            solver,
            &platform,
            unqualified_features,
            used_features,
        )
    };
    let evidence: Vec<Value> = if unqualified_features.is_empty() && !corrected {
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
    let entry = lookup(route, solver, &platform);
    let cap = if corrected {
        Some((UNQUALIFIED, CORRECTED.0, CORRECTED.1))
    } else if !unqualified_features.is_empty() {
        None
    } else if let Some((key, reason)) = disqualified_by(used_features) {
        Some((UNQUALIFIED, key, reason))
    } else if let Some((key, reason)) = entry
        .filter(|e| e.tier != UNQUALIFIED)
        .and_then(|e| e.outside(used_features))
    {
        Some((UNQUALIFIED, key, reason))
    } else if entry.is_some_and(|e| e.tier == "L1") {
        capped_by(used_features).map(|key| {
            (
                "L2",
                key,
                "this feature is qualified against native HEC-RAS at L2, not L1",
            )
        })
    } else {
        None
    };
    let l2_only: Vec<&str> = L2_ONLY_DATASETS
        .iter()
        .filter(|(declared_route, _)| *declared_route == route)
        .map(|(_, statement)| *statement)
        .collect();
    let route = route.to_owned();
    let solver = solver.to_owned();
    engine_report["accuracy_tier"] = json!(tier);
    engine_report["accuracy_platform"] = json!(platform);
    engine_report["accuracy_tier_evidence"] = json!(evidence);
    engine_report["accuracy_tier_inputs"] = json!({
        "route": route,
        "solver": solver,
        "platform": platform,
        "cn_loss_mode": cn_loss_mode,
    });
    if let Some((tier, key, reason)) = cap {
        engine_report["accuracy_tier_cap"] = json!({
            "tier": tier,
            "feature": key,
            "reason": reason,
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
        // native-skyline has qualified entries on Windows only, and mkl is qualified on Linux
        // for the 2D-only diffusion wave alone.
        assert_eq!(
            tier("fd1d", "native-skyline", "linux-x86_64", &none),
            UNQUALIFIED
        );
        for route in ["fd1d", "fv1d", "2d_swe_elm", "1d_2d_coupled_diffusion_wave"] {
            for solver in ["mkl", "faer"] {
                assert_eq!(
                    tier(route, solver, "linux-x86_64", &none),
                    UNQUALIFIED,
                    "{route} {solver}"
                );
            }
        }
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
            annotate(&mut report, unqualified, &[], &[]);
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
            annotate(&mut report, &[], &[], &[]);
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
        annotate(&mut report, &[], &[], &[]);
        let expected = tier("2d_swe_elm", "mkl", &platform(), &[]);
        assert_eq!(report["accuracy_tier"], expected);
        assert_eq!(report["accuracy_platform"], platform());
        assert!(report["accuracy_tier_evidence"].is_array());
        assert_eq!(report["accuracy_tier_inputs"]["cn_loss_mode"], "windows");
        let mut linux_report = json!({"route": "2d_diffusion_wave", "solver": "faer"});
        annotate_with_cn_loss_mode(&mut linux_report, &[], &[], &[], "linux");
        assert_eq!(
            linux_report["accuracy_tier_inputs"]["cn_loss_mode"],
            "linux"
        );
        let mut null = Value::Null;
        annotate(&mut null, &[], &[], &[]);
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
        annotate(&mut report, &[], &[BROAD_SLUICE_KEY], &[]);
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

    /// A breach or an ungated connection that runs without its opt-in reports no tier on any entry
    /// of the diffusion-wave route, and says why.
    #[test]
    fn a_default_breach_or_levee_reports_no_tier() {
        for e in table()
            .entries
            .iter()
            .filter(|e| e.route == "2d_diffusion_wave" && e.tier != UNQUALIFIED)
        {
            for key in ["plan.breach", fast_unsteady_2d::same_mesh::OVERFLOW_KEY] {
                assert_eq!(
                    tier_for_features(&e.route, &e.solver, &e.platform, &[], &[key]),
                    UNQUALIFIED,
                    "{e:?}"
                );
                assert_eq!(e.outside(&[key]).map(|(used, _)| used), Some(key));
            }
        }
    }

    /// An SI plan reports unqualified on every route entry, with the reason, and an
    /// unqualified feature or a missing entry still gives no cap record of its own.
    #[test]
    fn an_si_solve_is_unqualified_with_its_reason() {
        use fast_unsteady_bundle::capability::SI_UNITS_KEY;
        let none: [&str; 0] = [];
        assert!(
            UNQUALIFIED_FEATURES
                .iter()
                .any(|(key, _)| *key == SI_UNITS_KEY)
        );
        assert!(!L2_CAPPED_FEATURES.contains(&SI_UNITS_KEY));
        for e in &table().entries {
            assert_eq!(
                tier_for_features(&e.route, &e.solver, &e.platform, &none, &[SI_UNITS_KEY]),
                UNQUALIFIED,
                "{e:?}"
            );
        }
        let (key, reason) = disqualified_by(&["bc.normal_depths", SI_UNITS_KEY]).unwrap();
        assert_eq!(key, SI_UNITS_KEY);
        assert!(reason.contains("docs/si-units.md"));
        assert!(disqualified_by(&["units.us_customary"]).is_none());

        let mut report = json!({"route": "2d_diffusion_wave", "solver": "mkl"});
        annotate(&mut report, &[], &[SI_UNITS_KEY, "event.2d_rainfall"], &[]);
        assert_eq!(report["accuracy_tier"], UNQUALIFIED);
        assert_eq!(report["accuracy_tier_cap"]["tier"], UNQUALIFIED);
        assert_eq!(report["accuracy_tier_cap"]["feature"], SI_UNITS_KEY);
        assert_eq!(report["accuracy_tier_cap"]["reason"], reason);

        let mut opted = json!({"route": "2d_diffusion_wave", "solver": "mkl"});
        annotate(&mut opted, &["plan.breach"], &[SI_UNITS_KEY], &[]);
        assert_eq!(opted["accuracy_tier"], UNQUALIFIED);
        assert!(opted.get("accuracy_tier_cap").is_none());
    }

    /// A run that redid steps is not one the evidence rows graded, and says why.
    #[test]
    fn a_solve_with_redone_steps_is_unqualified_with_its_reason() {
        let (key, reason) = REDONE_STEPS;
        let mut report = json!({"route": "2d_diffusion_wave", "solver": "faer"});
        annotate(&mut report, &[], &["event.2d_rainfall", key], &[]);
        assert_eq!(report["accuracy_tier"], UNQUALIFIED);
        assert_eq!(report["accuracy_tier_cap"]["feature"], key);
        assert_eq!(report["accuracy_tier_cap"]["reason"], reason);
        assert!(reason.contains(fast_unsteady_2d::route::FOLLOW_RAS_EXACTLY_FLAG));
    }

    /// An entry with a feature list qualifies only the features its rows exercised.
    #[test]
    fn an_entry_with_a_feature_list_qualifies_only_those_features() {
        let entry = |features: &[&str]| Entry {
            route: "2d_diffusion_wave".into(),
            solver: "mkl".into(),
            platform: "linux-x86_64".into(),
            tier: "L2".into(),
            evidence: vec!["e".into()],
            basis: "1 rows".into(),
            features: features.iter().map(|f| f.to_string()).collect(),
            excluded: BTreeMap::new(),
        };
        let listed = entry(&["bc.normal_depths", "event.2d_rainfall"]);
        assert_eq!(listed.outside(&["bc.normal_depths"]), None);
        assert_eq!(listed.outside(&[]), None);
        assert_eq!(
            listed.outside(&["event.2d_rainfall", "plan.breach", "bc.pump_rules"]),
            Some(("plan.breach", OUTSIDE_ENTRY_REASON))
        );
        // An entry without a list qualifies its whole route.
        assert_eq!(entry(&[]).outside(&["plan.breach"]), None);

        // An excluded feature is reported with its own reason, before a feature that is only
        // outside the list, and also by an entry that has no list.
        let mut excluding = entry(&["bc.normal_depths"]);
        excluding
            .excluded
            .insert("event.2d_rainfall".into(), "a graded row is not L2".into());
        assert_eq!(excluding.outside(&["bc.normal_depths"]), None);
        assert_eq!(
            excluding.outside(&["plan.breach", "event.2d_rainfall"]),
            Some(("event.2d_rainfall", "a graded row is not L2"))
        );
        let mut whole_route = entry(&[]);
        whole_route
            .excluded
            .insert("event.2d_rainfall".into(), "a graded row is not L2".into());
        assert_eq!(whole_route.outside(&["plan.breach"]), None);
        assert_eq!(
            whole_route.outside(&["event.2d_rainfall"]),
            Some(("event.2d_rainfall", "a graded row is not L2"))
        );
    }

    /// Every listed feature of an entry is a key some graded row used, so a list is never empty
    /// by accident and never names an unqualified feature.
    #[test]
    fn entry_feature_lists_name_no_unqualified_feature() {
        for e in &table().entries {
            for key in &e.features {
                assert!(
                    !UNQUALIFIED_FEATURES.iter().any(|(k, _)| k == key),
                    "entry {e:?} lists the unqualified feature {key}"
                );
            }
            let unique: BTreeSet<&str> = e.features.iter().map(String::as_str).collect();
            assert_eq!(unique.len(), e.features.len(), "duplicate feature in {e:?}");
            for (key, reason) in &e.excluded {
                assert!(!e.features.contains(key), "{key} is listed and excluded");
                assert!(!reason.is_empty(), "{key} is excluded without a reason");
            }
        }
    }

    /// The graded Linux rows of the 2D-only diffusion wave, with the capability keys of each
    /// solve, so the Linux tier, its feature list and its exclusions can be recomputed.
    const LINUX_ROWS_JSON: &str = include_str!("accuracy_tier_rows_linux.json");
    const LINUX_QUALIFICATION: &str = "linux-dw-qualification";

    #[derive(Debug, Deserialize)]
    struct LinuxRows {
        verdicts: Verdicts,
        rows: Vec<LinuxRow>,
    }

    #[derive(Debug, Deserialize)]
    struct LinuxRow {
        row: String,
        verdict: String,
        route: String,
        solver: String,
        platform: String,
        features: Vec<String>,
    }

    fn linux_rows() -> LinuxRows {
        serde_json::from_str(LINUX_ROWS_JSON).expect("accuracy_tier_rows_linux.json parses")
    }

    #[test]
    fn the_linux_row_list_is_the_cited_qualification_complete() {
        let r = linux_rows();
        assert_eq!(r.verdicts.evidence, LINUX_QUALIFICATION);
        assert_eq!(
            r.verdicts.sha256,
            table().evidence[LINUX_QUALIFICATION].sha256
        );
        assert_eq!(r.rows.len(), r.verdicts.reports);
        let names: BTreeSet<&str> = r.rows.iter().map(|x| x.row.as_str()).collect();
        assert_eq!(names.len(), r.rows.len(), "duplicate row name");
        for x in &r.rows {
            assert!(
                lookup(&x.route, &x.solver, &x.platform)
                    .is_some_and(|e| e.evidence.iter().any(|id| id == LINUX_QUALIFICATION)),
                "row {} has no entry that cites the qualification",
                x.row
            );
        }
    }

    /// An entry that cites the Linux qualification counts the rows that use none of its excluded
    /// features. Its tier is the weakest of those rows, its feature list is the union of their
    /// capability keys, and every excluded feature is one a weaker row used.
    #[test]
    fn each_linux_entry_is_the_weakest_of_its_counted_rows() {
        let r = linux_rows();
        let entries: Vec<&Entry> = table()
            .entries
            .iter()
            .filter(|e| e.evidence.iter().any(|id| id == LINUX_QUALIFICATION))
            .collect();
        assert!(!entries.is_empty());
        for e in entries {
            assert_eq!(e.platform, "linux-x86_64", "{e:?}");
            let mine: Vec<&LinuxRow> = r
                .rows
                .iter()
                .filter(|x| x.route == e.route && x.solver == e.solver && x.platform == e.platform)
                .collect();
            let (left_out, counted): (Vec<&LinuxRow>, Vec<&LinuxRow>) = mine
                .iter()
                .partition(|x| x.features.iter().any(|key| e.excluded.contains_key(key)));
            assert!(!counted.is_empty(), "entry {e:?} counts no row");
            let weakest = counted
                .iter()
                .map(|x| x.verdict.as_str())
                .max_by_key(|v| strength(v))
                .unwrap();
            assert_eq!(e.tier, weakest, "entry {e:?} tier is not its weakest row");
            assert!(TIERS[..2].contains(&e.tier.as_str()), "{e:?}");
            assert!(
                e.basis.starts_with(&format!("{} rows", counted.len())),
                "entry {e:?} basis does not count its {} rows",
                counted.len()
            );
            let exercised: BTreeSet<&str> = counted
                .iter()
                .flat_map(|x| x.features.iter().map(String::as_str))
                .collect();
            let listed: BTreeSet<&str> = e.features.iter().map(String::as_str).collect();
            assert_eq!(listed, exercised, "entry {e:?} feature list");
            for key in e.excluded.keys() {
                assert!(
                    left_out
                        .iter()
                        .any(|x| x.features.contains(key)
                            && strength(&x.verdict) > strength(&e.tier)),
                    "entry {e:?} excludes {key} without a row below its tier"
                );
            }
        }
    }

    /// What a Linux diffusion-wave solve reports: L2 inside the graded rows, with or without
    /// Courant stepping; unqualified with the reason for rain on grid, for a feature no counted
    /// row used and for an SI plan.
    #[test]
    fn linux_diffusion_wave_reports_its_graded_scope() {
        use fast_unsteady_bundle::capability::SI_UNITS_KEY;
        let none: [&str; 0] = [];
        let plain = [
            "ruleset.hecras_7_0",
            "units.us_customary",
            "plan.2d_only",
            "geometry.2d_flow_areas",
            "bc.flow_hydrographs",
            "bc.normal_depths",
            "engine.2d_diffusion_wave",
        ];
        for solver in ["mkl", "faer"] {
            let dw = ("2d_diffusion_wave", solver, "linux-x86_64");
            let e = lookup(dw.0, dw.1, dw.2).expect("a Linux diffusion-wave entry");
            assert_eq!(tier(dw.0, dw.1, dw.2, &none), "L2");
            assert_eq!(tier_for_features(dw.0, dw.1, dw.2, &none, &plain), "L2");
            let mut courant = plain.to_vec();
            courant.push("plan.2d_adaptive_time_step");
            assert_eq!(tier_for_features(dw.0, dw.1, dw.2, &none, &courant), "L2");
            assert_eq!(e.outside(&courant), None);

            for rain_key in ["event.2d_rainfall", "event.gridded_precipitation"] {
                let mut rain = plain.to_vec();
                rain.push(rain_key);
                assert_eq!(
                    tier_for_features(dw.0, dw.1, dw.2, &none, &rain),
                    UNQUALIFIED
                );
                let (key, reason) = e.outside(&rain).expect("rain is excluded");
                assert_eq!(key, rain_key);
                assert!(reason.contains("0.01 ft"), "{reason}");
                assert_ne!(reason, OUTSIDE_ENTRY_REASON);
            }

            // Reference lines: their series are not written by default, which is below L2.
            let mut lines = plain.to_vec();
            lines.push("geometry.2d_reference_output");
            assert_eq!(
                tier_for_features(dw.0, dw.1, dw.2, &none, &lines),
                UNQUALIFIED
            );
            let (key, reason) = e.outside(&lines).expect("reference lines are excluded");
            assert_eq!(key, "geometry.2d_reference_output");
            assert!(reason.contains("reference lines"), "{reason}");
            assert_ne!(reason, OUTSIDE_ENTRY_REASON);

            let mut unlisted = plain.to_vec();
            unlisted.push("geometry.storage_areas");
            assert_eq!(
                tier_for_features(dw.0, dw.1, dw.2, &none, &unlisted),
                UNQUALIFIED
            );
            assert_eq!(
                e.outside(&unlisted),
                Some(("geometry.storage_areas", OUTSIDE_ENTRY_REASON))
            );

            let mut si = plain.to_vec();
            si.push(SI_UNITS_KEY);
            assert_eq!(tier_for_features(dw.0, dw.1, dw.2, &none, &si), UNQUALIFIED);
            assert_eq!(
                tier_for_features(dw.0, dw.1, dw.2, &["plan.breach"], &plain),
                UNQUALIFIED
            );
        }
    }

    /// Every entry of the table, whatever its tier: a corrected run claims none.
    #[test]
    fn a_corrected_run_has_no_tier_and_no_evidence() {
        let nd4 =
            ["ND-4 draining diffusion-wave cells give no more water than they hold".to_owned()];
        let platform = platform();
        let mut graded = 0;
        for e in table().entries.iter().filter(|e| e.platform == platform) {
            let report = json!({"route": e.route, "solver": e.solver});
            let used: Vec<&str> = e.features.iter().map(String::as_str).collect();
            let (mut plain, mut corrected) = (report.clone(), report);
            annotate(&mut plain, &[], &used, &[]);
            annotate(&mut corrected, &[], &used, &nd4);
            graded += usize::from(plain["accuracy_tier"] != UNQUALIFIED);
            assert_eq!(corrected["accuracy_tier"], UNQUALIFIED, "{e:?}");
            assert_eq!(corrected["accuracy_tier_evidence"], json!([]), "{e:?}");
            let cap = &corrected["accuracy_tier_cap"];
            assert_eq!(cap["feature"], "corrections", "{e:?}");
            assert_eq!(cap["tier"], UNQUALIFIED, "{e:?}");
        }
        if ["windows-x86_64", "linux-x86_64"].contains(&platform.as_str()) {
            assert!(graded > 0, "the table grades no combination on {platform}");
        }
    }

    #[test]
    fn annotate_records_the_l2_cap() {
        let mut report = json!({"route": "2d_diffusion_wave", "solver": "mkl"});
        annotate(&mut report, &[], &["event.2d_rainfall"], &[]);
        // Windows caps the L1 entry at L2. The Linux entry excludes rain on grid, so the solve
        // is unqualified there with the entry's reason. A platform without an entry has no cap.
        match lookup("2d_diffusion_wave", "mkl", &platform()) {
            Some(e) if e.tier == "L1" => {
                assert_eq!(report["accuracy_tier"], "L2");
                assert_eq!(report["accuracy_tier_cap"]["tier"], "L2");
                assert_eq!(report["accuracy_tier_cap"]["feature"], "event.2d_rainfall");
            }
            Some(e) if e.tier != UNQUALIFIED && e.outside(&["event.2d_rainfall"]).is_some() => {
                let (key, reason) = e.outside(&["event.2d_rainfall"]).unwrap();
                assert_eq!(report["accuracy_tier"], UNQUALIFIED);
                assert_eq!(report["accuracy_tier_cap"]["tier"], UNQUALIFIED);
                assert_eq!(report["accuracy_tier_cap"]["feature"], key);
                assert_eq!(report["accuracy_tier_cap"]["reason"], reason);
            }
            _ => assert!(report.get("accuracy_tier_cap").is_none()),
        }
        let mut plain = json!({"route": "2d_diffusion_wave", "solver": "mkl"});
        annotate(&mut plain, &[], &[], &[]);
        assert!(plain.get("accuracy_tier_cap").is_none());
    }
}
