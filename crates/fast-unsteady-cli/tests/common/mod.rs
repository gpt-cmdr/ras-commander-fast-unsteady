//! Helpers shared by the CLI integration tests. Each test file declares `mod common;`.
//!
//! The tests drive the built `fast-unsteady` binary. Cargo compiles that binary's path into the
//! test executable, so an executable built on one machine (private Windows CI) and run on another,
//! away from its build folder, would look for the binary at the build machine's path.
//! `FAST_UNSTEADY_BIN` names the binary to run instead. Unset, the compiled-in path is used and
//! `cargo test` behaves as before.
//!
//! A data-bound test reads the path of its input from an environment variable. When the variable
//! is unset the test prints one line, `skipping <what>: set <VARIABLE>`, on stderr and returns.
//! A returning test passes, so a run that has to prove data was exercised runs with `--nocapture`
//! and counts those lines as skipped, not passed.

#![allow(dead_code)]

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::Command;

/// Environment variable that names the CLI binary the tests run.
pub const BIN_VARIABLE: &str = "FAST_UNSTEADY_BIN";

/// The CLI binary to run: `override_path` when it is set and not empty, else `compiled_in`.
pub fn resolve_cli(override_path: Option<OsString>, compiled_in: &str) -> PathBuf {
    match override_path.filter(|path| !path.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(compiled_in),
    }
}

/// The CLI binary the tests run.
pub fn cli_path() -> PathBuf {
    resolve_cli(
        std::env::var_os(BIN_VARIABLE),
        env!("CARGO_BIN_EXE_fast-unsteady"),
    )
}

/// A command that runs the CLI binary the tests run.
pub fn cli() -> Command {
    Command::new(cli_path())
}

/// The value of the variable that locates a data-bound test's input, or `None` after printing
/// the `skipping` line. An empty value counts as unset.
pub fn data_variable(variable: &str, what: &str) -> Option<OsString> {
    let value = std::env::var_os(variable).filter(|value| !value.is_empty());
    if value.is_none() {
        eprintln!("skipping {what}: set {variable}");
    }
    value
}
