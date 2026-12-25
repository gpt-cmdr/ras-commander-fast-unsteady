//! A command with the multirate mode on prints one warning on stderr, before the plan is read.

mod common;

use std::path::Path;

const OPT_IN: [&str; 2] = ["--allow-unqualified-feature", "solver.multirate_screening"];
const SWITCHES: [&str; 2] = [
    "FAST_UNSTEADY_SCREENING_MULTIRATE",
    "FAST_UNSTEADY_2D_FLUXREG_IMR",
];
const FILE: &str = "EXPERIMENTAL-MULTIRATE.md";

/// The lines about the mode that `solve` prints for a plan that does not exist.
fn lines(more: &[&str], switch: Option<&str>) -> Vec<String> {
    let mut cli = common::cli();
    for name in SWITCHES {
        cli.env_remove(name);
    }
    if let Some(name) = switch {
        cli.env(name, "1");
    }
    let done = cli
        .args(["solve", "no-such-plan.p01.tmp.hdf", "--out", "unused.hdf"])
        .args(more)
        .output()
        .expect("start fast-unsteady");
    assert!(!done.status.success(), "there is no such plan");
    String::from_utf8_lossy(&done.stderr)
        .lines()
        .filter(|line| line.contains("multirate"))
        .map(str::to_owned)
        .collect()
}

#[test]
fn the_mode_prints_one_warning() {
    for (more, switch) in [
        (&["--screening-ratio", "4"][..], None),
        (&["--screening-macro-dt", "120"], None),
        (&[], Some(SWITCHES[0])),
        (&[], Some(SWITCHES[1])),
    ] {
        let found = lines(&[&OPT_IN, more].concat(), switch);
        assert_eq!(found.len(), 1, "{more:?} {switch:?}: {found:?}");
        for part in [
            "fast-unsteady: WARNING: multirate stepping is on",
            "not for project use",
            "longer steps than the plan asks for",
            FILE,
        ] {
            assert!(found[0].contains(part), "no {part:?} in {}", found[0]);
        }
    }
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(FILE);
    assert!(file.is_file(), "the warning names a file that is missing");
}

#[test]
fn the_default_solver_prints_none() {
    for more in [&[][..], &OPT_IN] {
        let found = lines(more, None);
        assert!(found.is_empty(), "{more:?}: {found:?}");
    }
}
