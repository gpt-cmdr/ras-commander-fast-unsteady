//! Guards of the flag policy (AGENTS.md, "Command-line flags and native defects"). They read the
//! flags from the sources and the defects from docs/native-defects.md, so a new flag or a new
//! defect is held to the policy without a change here.

use crate::{Args, USAGE, dispatch, parse, run_with_warning};
use fast_unsteady_2d::corrections::Corrections;
use std::collections::BTreeSet;

const DEFECTS: &str = include_str!("../../../docs/native-defects.md");
const KNOWN_GAPS: &str = include_str!("../../../docs/known-gaps.md");
const CORRECTIONS: &str = include_str!("../../fast-unsteady-2d/src/corrections.rs");
/// Where the 2D crate refuses a correction.
const REFUSALS: [&str; 2] = [
    include_str!("../../fast-unsteady-2d/src/corrections/coverage.rs"),
    include_str!("../../fast-unsteady-2d/src/route.rs"),
];
/// The sources that read command-line flags.
const PARSERS: [&str; 4] = [
    include_str!("main.rs"),
    include_str!("ensemble.rs"),
    include_str!("dag.rs"),
    include_str!("advise.rs"),
];

/// A source without its unit tests, which close the file. A checkout may end lines with CRLF.
fn code(source: &str) -> &str {
    source.split("\nmod tests {").next().unwrap()
}

/// Every `--flag` of a text.
fn flags(text: &str) -> BTreeSet<&str> {
    text.match_indices("--")
        .filter(|(at, _)| !text[..*at].ends_with(|c: char| c == '-' || c.is_alphanumeric()))
        .filter_map(|(at, _)| {
            let rest = &text[at..];
            let end =
                rest.find(|c: char| !(c == '-' || c.is_ascii_lowercase() || c.is_ascii_digit()));
            let flag = rest[..end.unwrap_or(rest.len())].trim_end_matches('-');
            (flag.len() > 2).then_some(flag)
        })
        .collect()
}

/// The synopsis of a command: from its line in `--help` to the first line of its description.
fn synopsis(command: &str) -> &'static str {
    let start = USAGE
        .find(&format!("\n  fast-unsteady {command} "))
        .unwrap()
        + 1;
    let text = &USAGE[start..];
    // The first line is indented by two, those it goes on in by eight, the description by six.
    let mut end = 0;
    for (k, line) in text.split_inclusive('\n').enumerate() {
        if k > 0 && !line.starts_with("        ") {
            break;
        }
        end += line.len();
    }
    &text[..end]
}

/// The flags that are whole string literals of a source.
fn literal_flags(source: &str) -> BTreeSet<&str> {
    let literals = code(source).split('"').filter(|s| s.starts_with("--"));
    literals.filter(|s| flags(s).contains(s)).collect()
}

/// One row of the table of docs/native-defects.md: the id, the correction flag and the status.
struct Defect {
    id: &'static str,
    flag: &'static str,
    status: &'static str,
}

impl Defect {
    /// `--correct-a-b` is refused with `correction.a_b`.
    fn refusal_key(&self) -> String {
        let name = self.flag.strip_prefix("--correct-").unwrap();
        format!("correction.{}", name.replace('-', "_"))
    }
}

fn defects() -> Vec<Defect> {
    let rows = DEFECTS.lines().filter(|line| line.starts_with("| ND-"));
    rows.map(|line| {
        let cells: Vec<_> = line.trim_matches('|').split('|').map(str::trim).collect();
        let [id, _, _, _, flag, status] = cells[..] else {
            panic!("a defect has six cells: {line}");
        };
        let flag = flag.trim_matches('`');
        Defect { id, flag, status }
    })
    .collect()
}

fn args(given: &[&str]) -> Result<Args, String> {
    parse(&given.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>())
}

/// How many corrections are on and how many are off, whatever they are called.
fn switches(corrections: Corrections) -> [usize; 2] {
    let shown = format!("{corrections:?}");
    [": true", ": false"].map(|value| shown.matches(value).count())
}

#[test]
fn every_native_defect_has_one_correction_flag_and_every_flag_a_defect() {
    let defects = defects();
    assert!(!defects.is_empty());
    for (k, defect) in defects.iter().enumerate() {
        let Defect { id, flag, status } = defect;
        assert_eq!(
            *id,
            format!("ND-{}", k + 1),
            "ids count up and are not reused"
        );
        assert!(!status.is_empty(), "{id} has no status in HEC-RAS");
        let evidence = [format!("Evidence for {id}:"), format!("## {id}:")];
        assert!(
            evidence.iter().any(|title| DEFECTS.contains(title)),
            "docs/native-defects.md gives no evidence for {id}"
        );
        assert!(
            USAGE.contains(&format!("{flag} ({id})")),
            "--help does not describe {flag} ({id})"
        );
        let key = defect.refusal_key();
        assert!(
            REFUSALS
                .iter()
                .any(|s| code(s).contains(&format!("\"{key}\""))),
            "no route refuses {flag} with {key}"
        );
        assert!(
            KNOWN_GAPS.contains(&format!("`{key}`")),
            "docs/known-gaps.md does not list {key}"
        );
    }
    let documented: BTreeSet<_> = defects.iter().map(|d| d.flag).collect();
    assert_eq!(documented.len(), defects.len(), "one flag for each defect");
    assert_eq!(documented, literal_flags(CORRECTIONS));
}

#[test]
fn a_correction_is_off_until_its_own_flag_is_given() {
    let defects = defects();
    let off = [0, defects.len()];
    assert_eq!(switches(Corrections::default()), off);
    assert!(Corrections::default().applied().is_empty());
    let default = args(&["p.hdf"]).unwrap().corrections;
    assert_eq!(default, Corrections::default());

    for Defect { id, flag, .. } in &defects {
        let corrections = args(&["p.hdf", flag]).unwrap().corrections;
        assert_eq!(switches(corrections), [1, defects.len() - 1], "{flag}");
        let applied = corrections.applied();
        assert!(
            applied.len() == 1 && applied[0].starts_with(&format!("{id} ")),
            "{flag} is recorded as {applied:?}"
        );
    }
}

#[test]
fn no_other_flag_and_no_opt_in_key_turns_a_correction_on() {
    let source = PARSERS[0];
    let start = source.find("\nfn parse(").unwrap();
    let end = start + source[start + 1..].find("\nfn ").unwrap();
    let mut others = literal_flags(&source[start..end]);
    others.extend([
        run_with_warning::QUALIFIED_ONLY_FLAG,
        fast_unsteady_2d::route::UNVERIFIED_FIRST_ROW_FLAG,
        fast_unsteady_2d::route::FOLLOW_RAS_EXACTLY_FLAG,
    ]);
    assert!(others.len() > 20, "{others:?}");
    let key = dispatch::UNQUALIFIED_FEATURE_KEYS[0];
    for flag in others {
        // Nothing for a switch, or the first value that the flag takes.
        let values = [
            "", "1", "auto", "full", "strict", "faer", "windows", "6.6", key,
        ];
        let accepted = values.iter().find_map(|value| match *value {
            "" => args(&["p.hdf", flag]).ok(),
            value => args(&["p.hdf", flag, value]).ok(),
        });
        let accepted = accepted.unwrap_or_else(|| panic!("give {flag} a value to test it with"));
        assert_eq!(accepted.corrections, Corrections::default(), "{flag}");
    }
    for key in dispatch::UNQUALIFIED_FEATURE_KEYS {
        assert!(!key.starts_with("correction."), "{key}");
        let given = args(&["p.hdf", "--allow-unqualified-feature", key]).unwrap();
        assert_eq!(given.corrections, Corrections::default(), "{key}");
    }
}

/// The default redoes the 2D steps that HEC-RAS accepts unconverged, which its page and the policy
/// page say; one flag keeps every step as HEC-RAS does.
#[test]
fn unconverged_steps_are_redone_until_the_flag_follows_ras() {
    let flag = fast_unsteady_2d::route::FOLLOW_RAS_EXACTLY_FLAG;
    assert!(!args(&["p.hdf"]).unwrap().switches.follow_ras_exactly);
    let given = args(&["p.hdf", flag]).unwrap();
    assert!(given.switches.follow_ras_exactly);
    assert!(flags(synopsis("solve")).contains(flag));
    let page = include_str!("../../../docs/converged-steps.md");
    for text in [DEFECTS, page] {
        assert!(text.contains(&format!("`{flag}`")));
    }
    assert!(page.contains(fast_unsteady_2d::FOLLOW_RAS_EXACTLY_ENV));
}

#[test]
fn small_mesh_routing_requires_explicit_auto_and_faer() {
    assert!(USAGE.contains("--solver auto"));
    assert!(USAGE.contains("fewer than 8,000"));
    for cells in [0, 685, 5_391, 7_999, 8_000, 80_000] {
        let mut parsed = args(&["p.hdf", "--solver", "auto"]).unwrap();
        parsed.select_small_mesh_solver(cells);
        let direct = cfg!(feature = "faer") && (1..8_000).contains(&cells);
        assert_eq!(parsed.backend.as_deref(), direct.then_some("faer"));
        assert_eq!(parsed.route_switches().force_direct, direct);
    }
    for name in ["gpu-amg-vram", "gpu", "gpu-amg", "mkl"] {
        let mut parsed = args(&["p.hdf", "--solver", name]).unwrap();
        let before = (parsed.backend.clone(), parsed.vram_flag.clone());
        parsed.select_small_mesh_solver(685);
        assert_eq!((parsed.backend, parsed.vram_flag), before);
    }
    let mut parsed = args(&["p.hdf"]).unwrap();
    parsed.select_small_mesh_solver(685);
    assert!(parsed.backend.is_none());
}

#[test]
fn the_help_names_every_flag_and_no_other() {
    let mut accepted: BTreeSet<_> = PARSERS.iter().flat_map(|s| literal_flags(s)).collect();
    accepted.extend(literal_flags(CORRECTIONS));
    accepted.extend([
        run_with_warning::QUALIFIED_ONLY_FLAG,
        fast_unsteady_2d::route::UNVERIFIED_FIRST_ROW_FLAG,
        fast_unsteady_2d::route::FOLLOW_RAS_EXACTLY_FLAG,
    ]);
    let named = flags(USAGE);
    let missing: Vec<_> = accepted.difference(&named).collect();
    let unknown: Vec<_> = named.difference(&accepted).collect();
    assert!(missing.is_empty(), "not in --help: {missing:?}");
    assert!(unknown.is_empty(), "only in --help: {unknown:?}");
}

/// The description alone does not show that a command takes a flag.
#[test]
fn the_synopsis_of_solve_names_every_correction_flag() {
    let named = flags(synopsis("solve"));
    assert!(named.contains("--out") && named.contains("--qualified-only"));
    for Defect { id, flag, .. } in defects() {
        assert!(
            synopsis("solve").contains(&format!("[{flag}]")) && named.contains(flag),
            "the solve synopsis of --help does not name {flag} ({id})"
        );
    }
    // The synopsis ends where the description starts.
    assert!(!synopsis("solve").contains("KEY is one of"));
}

/// The table of docs/native-defects.md and the refusals of the 2D crate name the same corrections.
#[test]
fn every_correction_has_its_refusal_key_in_the_coverage_table() {
    let keys: BTreeSet<_> = defects().iter().map(Defect::refusal_key).collect();
    let refused = fast_unsteady_2d::corrections::REFUSAL_KEYS.map(str::to_owned);
    assert_eq!(keys, BTreeSet::from(refused));
}

#[test]
fn the_help_and_the_known_gaps_list_every_opt_in_key() {
    let (_, list) = USAGE.split_once("KEY is one of:").unwrap();
    let (list, _) = list.split_once(";").unwrap();
    let listed: BTreeSet<_> = list
        .split([',', ' ', '\n'])
        .filter(|s| !s.is_empty())
        .collect();
    let accepted: BTreeSet<_> = dispatch::UNQUALIFIED_FEATURE_KEYS.iter().copied().collect();
    assert_eq!(listed, accepted);
    for key in accepted {
        let family = key
            .split_once('.')
            .map(|(family, _)| format!("`{family}.*`"));
        assert!(
            KNOWN_GAPS.contains(&format!("`{key}`"))
                || family.is_some_and(|family| KNOWN_GAPS.contains(&family)),
            "docs/known-gaps.md does not list {key}"
        );
    }
}
