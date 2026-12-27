//! The multirate mode was withdrawn. A command that still asks for it stops before anything is read
//! or written, so that an old script cannot get another solver's result without a word.

use crate::solver_env::SettingRefusal;
use fast_unsteady_linalg::settings::Env;

/// The opt-in key of the withdrawn mode; its refusal keeps the name.
pub const MULTIRATE_KEY: &str = "solver.multirate_screening";
/// The options of the mode. Either one asked for it.
const MULTIRATE_OPTIONS: [&str; 2] = ["--screening-ratio", "--screening-macro-dt"];
/// The variables that switched the mode on. The others it read only tuned it.
const MULTIRATE_SWITCHES: [&str; 2] = [
    "FAST_UNSTEADY_SCREENING_MULTIRATE",
    "FAST_UNSTEADY_2D_FLUXREG_IMR",
];

/// Everything in the arguments and the environment that asks for the mode.
pub fn multirate_requests(args: &[String], get: Env) -> Vec<String> {
    let mut found = Vec::new();
    if args
        .windows(2)
        .any(|pair| pair[0] == "--allow-unqualified-feature" && pair[1] == MULTIRATE_KEY)
    {
        found.push(format!("--allow-unqualified-feature {MULTIRATE_KEY}"));
    }
    for option in MULTIRATE_OPTIONS {
        if args.iter().any(|a| a == option) {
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
