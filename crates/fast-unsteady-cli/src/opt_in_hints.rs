//! The opt-ins that would admit what `capabilities` refuses.
//!
//! A refusal names the feature, not the `--allow-unqualified-feature` key that admits it: a 2D
//! plan with an area precipitation record is refused as `bc.unsupported_type`, and the key that
//! admits it is `bc.2d_precipitation_hydrograph`. The keys act in different places (some waive a
//! refusal of the same name, some admit a form at the route precheck, some select a reader), so
//! a fixed table from refusal to key would drift from the code. Instead the plan is assessed
//! again with the opt-ins switched on, through the same [`crate::dispatch::assess`] that
//! `capabilities` and `solve` use, and the keys that matter are found by elimination:
//!
//! 1. Every key on: the refusals that are gone are the ones some opt-in admits.
//! 2. The smallest key set that still admits them all: first the keys the opted-in report shows
//!    as used, then, if that is not enough, every key; each key whose removal leaves them
//!    admitted is dropped.
//! 3. Each remaining key is removed in turn; the refusals that come back are attributed to it.
//! 4. One assessment with exactly those keys gives the verdict a user would get with them.
//!
//! Admission is all a hint says. A run under an opt-in key is unqualified.

use std::collections::{BTreeMap, BTreeSet};

/// The flag that admits a rule set that is not yet qualified; offered beside the feature keys.
pub const RULESET_FLAG: &str = "--allow-unqualified-ruleset";

/// What one assessment refused, and which opt-in keys it shows as used (supported features named
/// by a key).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Probe {
    /// Refused feature key and detail, in report order.
    pub refused: Vec<(String, String)>,
    /// Keys of supported features.
    pub supported: BTreeSet<String>,
    /// A route build failed after its prechecks passed.
    pub model_rejected: bool,
}

impl Probe {
    fn refused_keys(&self) -> BTreeSet<String> {
        self.refused.iter().map(|(key, _)| key.clone()).collect()
    }
}

/// The opt-ins that admit some of a plan's refusals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hints {
    /// The `--allow-unqualified-feature` keys to pass, in the order the CLI lists them.
    pub keys: Vec<String>,
    /// Whether `--allow-unqualified-ruleset` is needed too.
    pub ruleset: bool,
    /// For each refusal an opt-in admits, the keys (and flag) it needs.
    pub admits: BTreeMap<String, Vec<String>>,
    /// Refusals left with exactly [`Hints::keys`] (and the rule-set flag when needed).
    pub remaining: Vec<(String, String)>,
    /// Assessments made.
    pub assessments: usize,
    /// For each key of [`Hints::keys`] whose feature a comparison showed to differ from HEC-RAS,
    /// what differed. The caller fills it.
    pub known_differences: BTreeMap<String, String>,
}

impl Hints {
    /// The verdict with the keys.
    pub fn verdict(&self) -> &'static str {
        if self.remaining.is_empty() {
            "supported"
        } else {
            "refused"
        }
    }

    /// The flags to add to the command line.
    pub fn flags(&self) -> Vec<String> {
        let mut flags = Vec::new();
        if self.ruleset {
            flags.push(RULESET_FLAG.to_owned());
        }
        for key in &self.keys {
            flags.push("--allow-unqualified-feature".to_owned());
            flags.push(key.clone());
        }
        flags
    }

    /// The `opt_in` block of the capability report.
    pub fn report(&self) -> serde_json::Value {
        serde_json::json!({
            "keys": self.keys,
            "allow_unqualified_ruleset": self.ruleset,
            "flags": self.flags().join(" "),
            "verdict_with_keys": self.verdict(),
            "admits": self.admits,
            "remaining_refusals": self
                .remaining
                .iter()
                .map(|(key, detail)| serde_json::json!({"key": key, "detail": detail}))
                .collect::<Vec<_>>(),
            "assessments": self.assessments,
            "known_differences": self.known_differences,
            "unqualified": !self.keys.is_empty() || self.ruleset,
            "note": "admission only: a run under these keys is unqualified",
        })
    }
}

/// One opt-in a probe can switch on: a feature key, or the rule-set flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum OptIn<'a> {
    Ruleset,
    Key(&'a str),
}

impl OptIn<'_> {
    fn name(&self) -> String {
        match self {
            Self::Ruleset => RULESET_FLAG.to_owned(),
            Self::Key(key) => (*key).to_owned(),
        }
    }
}

/// Finds the opt-ins that admit the refusals of `now`.
///
/// `candidates` are the keys the caller has not passed; `ruleset` says whether the rule-set flag
/// is a candidate too. `probe(keys, ruleset)` assesses the plan with the caller's own options
/// plus `keys` (and the rule-set flag when `ruleset`). `None` when no opt-in admits any refusal.
pub fn find(
    now: &Probe,
    candidates: &[&str],
    ruleset: bool,
    mut probe: impl FnMut(&[&str], bool) -> Result<Probe, String>,
) -> Result<Option<Hints>, String> {
    let refused_now = now.refused_keys();
    if refused_now.is_empty() {
        return Ok(None);
    }
    let mut assessments = 0;
    let mut run = |set: &BTreeSet<OptIn<'_>>| assess(&mut probe, &mut assessments, set);
    let mut every: BTreeSet<OptIn<'_>> = candidates.iter().map(|&k| OptIn::Key(k)).collect();
    if ruleset {
        every.insert(OptIn::Ruleset);
    }
    // A rejected model omits features only a built route could assess. Their
    // absence must not credit the opt-in that let the probe reach the reader.
    let unresolved = |probe: &Probe| {
        let mut keys = probe.refused_keys();
        if probe.model_rejected {
            keys.extend(
                refused_now
                    .iter()
                    .filter(|key| crate::dispatch::provisional_2d_key(key))
                    .cloned(),
            );
        }
        keys
    };
    let all = run(&every)?;
    let admitted: BTreeSet<String> = refused_now.difference(&unresolved(&all)).cloned().collect();
    if admitted.is_empty() {
        return Ok(None);
    }
    // Dropping a key can bring back a precheck with the very same name as
    // the model rejection. Do not stop short of the reader in that case.
    let admits_all = |p: &Probe| {
        (!all.model_rejected || p.model_rejected || p.refused.is_empty())
            && unresolved(p).is_disjoint(&admitted)
    };
    // The keys the opted-in report shows as used, and keys named like a refusal.
    let mut set: BTreeSet<OptIn<'_>> = every
        .iter()
        .copied()
        .filter(|o| match o {
            OptIn::Key(key) => all.supported.contains(*key) || refused_now.contains(*key),
            OptIn::Ruleset => true,
        })
        .collect();
    if set != every && !admits_all(&run(&set)?) {
        set = every.clone();
    }
    for o in set.clone() {
        let mut without = set.clone();
        without.remove(&o);
        if admits_all(&run(&without)?) {
            set = without;
        }
    }
    let mut admits: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if set.len() == 1 {
        let name = set.first().map(OptIn::name).unwrap_or_default();
        for r in &admitted {
            admits.insert(r.clone(), vec![name.clone()]);
        }
    } else {
        for o in &set {
            let mut without = set.clone();
            without.remove(o);
            let back = unresolved(&run(&without)?);
            for r in admitted.intersection(&back) {
                admits.entry(r.clone()).or_default().push(o.name());
            }
        }
        // A refusal no single key brings back needs any of the set.
        for r in &admitted {
            admits
                .entry(r.clone())
                .or_insert_with(|| set.iter().map(OptIn::name).collect());
        }
    }
    let last = run(&set)?;
    let keys = candidates
        .iter()
        .filter(|&&k| set.contains(&OptIn::Key(k)))
        .map(|&k| k.to_owned())
        .collect();
    Ok(Some(Hints {
        keys,
        ruleset: set.contains(&OptIn::Ruleset),
        admits,
        remaining: last.refused,
        assessments,
        known_differences: BTreeMap::new(),
    }))
}

/// One assessment with the opt-ins of `set`.
fn assess(
    probe: &mut impl FnMut(&[&str], bool) -> Result<Probe, String>,
    count: &mut usize,
    set: &BTreeSet<OptIn<'_>>,
) -> Result<Probe, String> {
    *count += 1;
    let keys: Vec<&str> = set
        .iter()
        .filter_map(|o| match o {
            OptIn::Key(key) => Some(*key),
            OptIn::Ruleset => None,
        })
        .collect();
    probe(&keys, set.contains(&OptIn::Ruleset))
}

/// Adds `opt_in_keys` to each refused feature of a serialized capability report that an opt-in
/// admits, and the `opt_in` block.
pub fn annotate(report: &mut serde_json::Value, hints: &Hints) {
    if let Some(features) = report
        .get_mut("features")
        .and_then(serde_json::Value::as_array_mut)
    {
        for feature in features {
            let refused =
                feature.get("support").and_then(serde_json::Value::as_str) == Some("refused");
            let key = feature
                .get("key")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            if let (true, Some(keys)) = (refused, key.and_then(|k| hints.admits.get(&k))) {
                feature["opt_in_keys"] = serde_json::json!(keys);
            }
        }
    }
    report["opt_in"] = hints.report();
}

/// The human-readable lines `capabilities` prints on stderr.
pub fn lines(hints: &Hints) -> Vec<String> {
    let mut out: Vec<String> = hints
        .admits
        .iter()
        .map(|(refusal, keys)| {
            let flags: Vec<String> = keys
                .iter()
                .map(|k| {
                    if k == RULESET_FLAG {
                        k.clone()
                    } else {
                        format!("--allow-unqualified-feature {k}")
                    }
                })
                .collect();
            format!(
                "fast-unsteady: hint: refused {refusal} is admitted (unqualified) by {}",
                flags.join(" ")
            )
        })
        .collect();
    out.extend(hints.known_differences.iter().map(|(key, what)| {
        format!("fast-unsteady: hint: {key} is known to differ from HEC-RAS: {what}")
    }));
    let flags = hints.flags().join(" ");
    out.push(if hints.remaining.is_empty() {
        format!("fast-unsteady: hint: with {flags} the plan is supported (unqualified)")
    } else {
        let left: BTreeSet<&str> = hints.remaining.iter().map(|(k, _)| k.as_str()).collect();
        format!(
            "fast-unsteady: hint: with {flags} the plan is still refused: {}",
            left.into_iter().collect::<Vec<_>>().join(", ")
        )
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake plan: each refusal is admitted when all keys of one of its alternatives are on.
    struct Plan {
        refusals: Vec<(&'static str, Vec<Vec<&'static str>>)>,
        /// Keys the report shows as used when on.
        recorded: Vec<&'static str>,
        /// Refusals the rule-set flag admits.
        ruleset: Vec<&'static str>,
    }

    impl Plan {
        fn probe(&self, keys: &[&str], ruleset: bool) -> Probe {
            let on = |k: &str| keys.contains(&k);
            Probe {
                model_rejected: false,
                refused: self
                    .refusals
                    .iter()
                    .filter(|(name, ways)| {
                        !(ruleset && self.ruleset.contains(name))
                            && !ways.iter().any(|way| way.iter().all(|k| on(k)))
                    })
                    .map(|(name, _)| ((*name).to_owned(), format!("{name} detail")))
                    .collect(),
                supported: self
                    .recorded
                    .iter()
                    .filter(|k| on(k))
                    .map(|k| (*k).to_owned())
                    .collect(),
            }
        }
    }

    const KEYS: [&str; 6] = [
        "event.2d_rainfall",
        "plan.breach",
        "geometry.same_mesh_experimental",
        "geometry.pool_network",
        "bc.2d_precipitation_hydrograph",
        "native_iteration_cap",
    ];

    fn hints(plan: &Plan, ruleset: bool) -> (Option<Hints>, usize) {
        let mut calls = 0;
        let now = plan.probe(&[], false);
        let found = find(&now, &KEYS, ruleset, |keys, rs| {
            calls += 1;
            Ok(plan.probe(keys, rs))
        })
        .unwrap();
        (found, calls)
    }

    /// The CORPUS-0 example: an area precipitation record is refused as `bc.unsupported_type`,
    /// and the key that admits it is named.
    #[test]
    fn a_refusal_is_attributed_to_the_key_that_admits_it() {
        let plan = Plan {
            refusals: vec![(
                "bc.unsupported_type",
                vec![vec!["bc.2d_precipitation_hydrograph"]],
            )],
            recorded: vec!["bc.2d_precipitation_hydrograph", "native_iteration_cap"],
            ruleset: vec![],
        };
        let (h, calls) = hints(&plan, false);
        let h = h.unwrap();
        assert_eq!(h.keys, ["bc.2d_precipitation_hydrograph"]);
        assert!(!h.ruleset);
        assert_eq!(
            h.admits["bc.unsupported_type"],
            ["bc.2d_precipitation_hydrograph"]
        );
        assert_eq!(h.verdict(), "supported");
        assert_eq!(h.assessments, calls);
        // Every key, the used keys, two removals, the final check.
        assert_eq!(calls, 5);
        let lines = lines(&h);
        assert_eq!(
            lines[0],
            "fast-unsteady: hint: refused bc.unsupported_type is admitted (unqualified) by \
             --allow-unqualified-feature bc.2d_precipitation_hydrograph"
        );
        assert!(lines[1].ends_with("the plan is supported (unqualified)"));
    }

    /// Generic companions (`geometry.structures`) are admitted by keys of other names, a pair of
    /// keys is reported together, and a refusal no key admits is left over.
    #[test]
    fn keys_needed_together_and_unadmitted_refusals_are_reported() {
        let plan = Plan {
            refusals: vec![
                ("geometry.structures", vec![vec!["geometry.pool_network"]]),
                (
                    "plan.breach",
                    vec![vec!["plan.breach", "geometry.same_mesh_experimental"]],
                ),
                ("plan.theta_warmup", vec![]),
            ],
            // The pool-network key is not recorded as a feature: found by the full elimination.
            recorded: vec!["plan.breach", "geometry.same_mesh_experimental"],
            ruleset: vec![],
        };
        let (h, _) = hints(&plan, false);
        let h = h.unwrap();
        assert_eq!(
            h.keys,
            [
                "plan.breach",
                "geometry.same_mesh_experimental",
                "geometry.pool_network"
            ]
        );
        assert_eq!(h.admits["geometry.structures"], ["geometry.pool_network"]);
        assert_eq!(
            h.admits["plan.breach"],
            ["geometry.same_mesh_experimental", "plan.breach"]
        );
        assert!(!h.admits.contains_key("plan.theta_warmup"));
        assert_eq!(h.verdict(), "refused");
        assert_eq!(
            h.remaining,
            [(
                "plan.theta_warmup".to_owned(),
                "plan.theta_warmup detail".to_owned()
            )]
        );
        let mut report = serde_json::json!({"features": [
            {"key": "geometry.structures", "support": "refused"},
            {"key": "plan.theta_warmup", "support": "refused"},
            {"key": "units.us_customary", "support": "supported"},
        ]});
        annotate(&mut report, &h);
        assert_eq!(
            report["features"][0]["opt_in_keys"],
            serde_json::json!(["geometry.pool_network"])
        );
        assert!(report["features"][1].get("opt_in_keys").is_none());
        assert!(report["features"][2].get("opt_in_keys").is_none());
        assert_eq!(report["opt_in"]["verdict_with_keys"], "refused");
        assert_eq!(report["opt_in"]["unqualified"], true);
        assert!(
            lines(&h)
                .last()
                .unwrap()
                .ends_with("still refused: plan.theta_warmup")
        );
    }

    #[test]
    fn a_gate_and_its_reader_can_refuse_with_the_same_key() {
        let bridge = "geometry.2d_bridges";
        let line = "bc.2d_internal_line";
        let marker = "geometry.structures";
        let trial = |keys: &[&str]| {
            let mut p = Probe::default();
            if keys.contains(&bridge) && keys.contains(&line) {
                p.model_rejected = true;
                p.refused.push((line.into(), "withdrawal".into()));
            } else {
                for key in [marker, bridge, line] {
                    if !keys.contains(&key) {
                        p.refused.push((key.into(), "precheck".into()));
                    }
                }
            }
            p
        };
        let hints = find(&trial(&[]), &[bridge, line, "unused"], false, |keys, _| {
            Ok(trial(keys))
        })
        .unwrap()
        .unwrap();
        assert_eq!(hints.keys, [bridge, line]);
        assert!(!hints.admits.contains_key(marker));
        assert_eq!(hints.remaining, [(line.into(), "withdrawal".into())]);
    }

    /// The rule-set flag is offered when it admits a refusal, and only then.
    #[test]
    fn the_ruleset_flag_is_a_candidate() {
        let plan = Plan {
            refusals: vec![("ruleset.hecras_6_6", vec![])],
            recorded: vec![],
            ruleset: vec!["ruleset.hecras_6_6"],
        };
        let h = hints(&plan, true).0.unwrap();
        assert!(h.keys.is_empty() && h.ruleset);
        assert_eq!(h.flags(), [RULESET_FLAG]);
        assert_eq!(h.admits["ruleset.hecras_6_6"], [RULESET_FLAG]);
        assert!(hints(&plan, false).0.is_none());
    }

    /// Nothing to say for a supported plan, or when no opt-in changes the verdict.
    #[test]
    fn no_hints_without_an_admitted_refusal() {
        let supported = Plan {
            refusals: vec![],
            recorded: vec![],
            ruleset: vec![],
        };
        assert_eq!(hints(&supported, true), (None, 0));
        let stuck = Plan {
            refusals: vec![("bc.ground_water_interflow", vec![])],
            recorded: vec![],
            ruleset: vec![],
        };
        assert_eq!(hints(&stuck, true), (None, 1));
    }
}
