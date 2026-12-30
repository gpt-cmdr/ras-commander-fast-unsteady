//! The headers copied from Rattle-proved programs are the files that were compared with them.

use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::Path;

/// Fails when a proved header is edited, added or removed without `mode2_proved/SHA256SUMS`. An edit
/// has to start in the proved crate (see `AGENTS.md`); the new checksum comes last.
#[test]
fn the_proved_headers_match_their_checksums() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("cuda/mode2_proved");
    let sums = std::fs::read_to_string(dir.join("SHA256SUMS")).unwrap();
    let mut listed = BTreeSet::new();
    for line in sums.lines() {
        let (want, name) = line.split_once("  ").expect("checksum, two spaces, file");
        // As in the repository, whatever line ends the checkout has.
        let text = std::fs::read_to_string(dir.join(name)).unwrap();
        let got = format!("{:x}", Sha256::digest(text.replace("\r\n", "\n")));
        assert_eq!(
            got, want,
            "{name} is not the copy that was compared with the proved program"
        );
        listed.insert(name.to_string());
    }
    let mut present = BTreeSet::from(["../cert_enclosure.h".to_string()]);
    for entry in std::fs::read_dir(&dir).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        if name.ends_with(".h") {
            present.insert(name);
        }
    }
    assert_eq!(listed, present, "SHA256SUMS lists every proved header");
}
