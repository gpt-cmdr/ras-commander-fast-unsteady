//! The multirate mode was withdrawn. A command that still asks for it stops before anything is read
//! or written, so that an old script cannot get another solver's result without a word.

use crate::solver_env::{Env, SettingRefusal};

/// The opt-in key of the withdrawn mode; its refusal keeps the name.
pub const MULTIRATE_KEY: &str = "solver.multirate_screening";
/// The options of the mode. Either one asked for it.
const MULTIRATE_OPTIONS: [&str; 2] = ["--screening-ratio", "--screening-macro-dt"];
/// The variables that switched the mode on. The others it read only tuned it.
const MULTIRATE_SWITCHES: [&str; 2] = [
    "FAST_UNSTEADY_SCREENING_MULTIRATE",
    "FAST_UNSTEADY_2D_FLUXREG_IMR",
];
/// The options that take a path or a name, which may look like an option: `--out --screening-ratio`
/// names a file. The value of any other option cannot, so an old option there is still refused.
const PATH_OPTIONS: [&str; 7] = [
    "--out",
    "--out-dir",
    "--x",
    "--ic-oracle",
    "--bundles",
    "--manifest",
    "--graph",
];

/// `args` without the options that take a path or a name and without their values.
fn without_paths(args: &[String]) -> Vec<&str> {
    let mut rest = Vec::new();
    let mut it = args.iter().map(String::as_str);
    while let Some(arg) = it.next() {
        if PATH_OPTIONS.contains(&arg) {
            it.next();
        } else {
            rest.push(arg);
        }
    }
    rest
}

/// Everything in the arguments and the environment that asks for the mode.
pub fn multirate_requests(args: &[String], get: Env) -> Vec<String> {
    let args = without_paths(args);
    let mut found = Vec::new();
    if args
        .windows(2)
        .any(|pair| pair[0] == "--allow-unqualified-feature" && pair[1] == MULTIRATE_KEY)
    {
        found.push(format!("--allow-unqualified-feature {MULTIRATE_KEY}"));
    }
    for option in MULTIRATE_OPTIONS {
        if args.contains(&option) {
            found.push(option.to_owned());
        }
    }
    for switch in MULTIRATE_SWITCHES {
        if get(switch).is_some_and(|v| !matches!(v.trim(), "" | "0")) {
            found.push(switch.to_owned());
        }
    }
    found
}

/// The refusal of a command that asks for the mode with `requests`; `None` without one.
pub fn multirate_refusal(requests: &[String]) -> Option<SettingRefusal> {
    if requests.is_empty() {
        return None;
    }
    Some(SettingRefusal {
        key: MULTIRATE_KEY,
        detail: format!(
            "the multirate mode was withdrawn because it could return wrong results without a \
             message; nothing was run or written. Remove {}, and run the plan unchanged: the \
             default solver keeps the plan's own time step. Rerun any result made with the mode. \
             Its code is kept for experiments only, on the branch \
             experimental/multirate-not-for-project-use",
            requests.join(", ")
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn requests(args: &[&str]) -> Vec<String> {
        let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
        multirate_requests(&args, &|_| None)
    }

    /// A path or a name may look like an option. An old option that follows it still counts.
    #[test]
    fn a_path_is_no_request() {
        let allow = "--allow-unqualified-feature";
        for option in PATH_OPTIONS {
            for value in [MULTIRATE_OPTIONS[0], MULTIRATE_OPTIONS[1], allow, option] {
                let command = ["solve", "x.hdf", option, value];
                let with = |more: &[&str]| requests(&[&command[..], more].concat());
                assert!(with(&[]).is_empty(), "{command:?}");
                for old in MULTIRATE_OPTIONS {
                    assert_eq!(with(&[old, "4"]), [old], "{command:?}");
                }
                let key = format!("{allow} {MULTIRATE_KEY}");
                assert_eq!(with(&[allow, MULTIRATE_KEY]), [key], "{command:?}");
            }
        }
    }

    /// Any other option stops at such a value, so the old option in its place is still named.
    #[test]
    fn an_old_option_in_the_place_of_another_value_is_a_request() {
        for option in [
            "--solver",
            "--threads",
            "--jobs",
            "--allow-unqualified-feature",
        ] {
            for old in MULTIRATE_OPTIONS {
                assert_eq!(
                    requests(&["solve", "x.hdf", option, old, "4"]),
                    [old],
                    "{option}"
                );
            }
        }
    }
}
