//! Which CLI binary the integration tests run, and that it can be found.

mod common;

use std::ffi::OsString;
use std::path::PathBuf;

#[test]
fn fast_unsteady_bin_overrides_the_compiled_in_path() {
    assert_eq!(
        common::resolve_cli(
            Some(OsString::from("moved/fast-unsteady")),
            "built/fast-unsteady"
        ),
        PathBuf::from("moved/fast-unsteady")
    );
}

#[test]
fn an_unset_or_empty_override_keeps_the_compiled_in_path() {
    for unset in [None, Some(OsString::new())] {
        assert_eq!(
            common::resolve_cli(unset, "built/fast-unsteady"),
            PathBuf::from("built/fast-unsteady")
        );
    }
}

/// A test executable run away from its build folder finds its binary only through
/// `FAST_UNSTEADY_BIN`. Say so here, once, instead of as a failed spawn in every other test.
#[test]
fn the_cli_binary_exists() {
    let path = common::cli_path();
    assert!(
        path.is_file(),
        "the fast-unsteady binary {path:?} does not exist: when this test executable runs away from \
         its build folder, set {} to the installed binary",
        common::BIN_VARIABLE
    );
}
