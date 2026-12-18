//! Identification of the boundary (`.b##`) and execution (`.x##`) sidecars.
//!
//! P0 reads them only far enough to identify them: the release header, the plan short ID, the
//! section headings and the line-ending convention. Their positional records are decoded in P1,
//! against the pre-compute specification's field catalogue.

use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarKind {
    /// `<project>.b<plan>`: boundary and initial conditions, job control.
    Boundary,
    /// `<project>.x<geometry>`: array sizes and network topology.
    Execution,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LineEndings {
    Crlf,
    Lf,
    Mixed,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarInfo {
    pub kind: SidecarKind,
    pub path: PathBuf,
    pub bytes: u64,
    pub lines: usize,
    pub line_endings: LineEndings,
    /// First line, e.g. `HEC-RAS 7.0.2 October 2026`.
    pub release_header: String,
    /// Plan short ID found in the file, when present.
    pub short_id: Option<String>,
    /// Lines that start a named section (`Section - ...` in `.x##`; titled blocks in `.b##`).
    pub sections: Vec<String>,
    /// FNV-1a 64-bit digest of the bytes, for change detection in reports (not a security hash).
    pub fnv1a64: String,
}

fn fnv1a64(b: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &c in b {
        h ^= u64::from(c);
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

/// Titled blocks observed in boundary sidecars (prose from inspecting our own native captures).
const BOUNDARY_TITLES: &[&str] = &[
    "Initial Conditions Flow Information",
    "Flow and Seasonal Roughness Flag (plan)",
    "Project Title, Plan Title and Plan ShortID",
    "Job Control Information",
];

pub fn identify(path: &Path, kind: SidecarKind) -> Result<SidecarInfo, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let crlf = bytes.windows(2).filter(|w| w == b"\r\n").count();
    let lf = bytes.iter().filter(|&&c| c == b'\n').count();
    let line_endings = if lf == 0 || crlf == lf {
        LineEndings::Crlf
    } else if crlf == 0 {
        LineEndings::Lf
    } else {
        LineEndings::Mixed
    };
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let release_header = lines
        .first()
        .map(|l| l.trim().to_owned())
        .unwrap_or_default();
    if !release_header.starts_with("HEC-RAS ") {
        return Err(format!(
            "{}: first line is not a HEC-RAS release header: {release_header:?}",
            path.display()
        ));
    }
    let mut sections = Vec::new();
    let mut short_id = None;
    match kind {
        SidecarKind::Execution => {
            for (i, l) in lines.iter().enumerate() {
                if let Some(s) = l.strip_prefix("Section - ") {
                    sections.push(s.trim().to_owned());
                    if s.trim() == "Arrays Sizes" && short_id.is_none() {
                        short_id = lines.get(i + 1).map(|v| v.trim().to_owned());
                    }
                }
            }
            if !sections.iter().any(|s| s == "Arrays Sizes") {
                return Err(format!("{}: no 'Section - Arrays Sizes'", path.display()));
            }
        }
        SidecarKind::Boundary => {
            for (i, l) in lines.iter().enumerate() {
                let t = l.trim();
                if BOUNDARY_TITLES.contains(&t) {
                    sections.push(t.to_owned());
                    if t == "Project Title, Plan Title and Plan ShortID" {
                        short_id = lines.get(i + 3).map(|v| v.trim().to_owned());
                    }
                }
            }
            if !sections
                .iter()
                .any(|s| s == "Initial Conditions Flow Information")
            {
                return Err(format!(
                    "{}: no 'Initial Conditions Flow Information' block",
                    path.display()
                ));
            }
        }
    }
    Ok(SidecarInfo {
        kind,
        path: path.to_owned(),
        bytes: bytes.len() as u64,
        lines: lines.len(),
        line_endings,
        release_header,
        short_id,
        sections,
        fnv1a64: fnv1a64(&bytes),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str, body: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("fu-sidecar-{}-{name}", std::process::id()));
        std::fs::write(&p, body).unwrap();
        p
    }

    #[test]
    fn identifies_execution_sidecar() {
        let p = tmp(
            "x03",
            "HEC-RAS 7.0.2 October 2026\r\nSection - Arrays Sizes\r\nSHORT\r\n 1 2\r\nSection - Job Control\r\n 1\r\n",
        );
        let s = identify(&p, SidecarKind::Execution).unwrap();
        assert_eq!(s.release_header, "HEC-RAS 7.0.2 October 2026");
        assert_eq!(s.short_id.as_deref(), Some("SHORT"));
        assert_eq!(s.sections, vec!["Arrays Sizes", "Job Control"]);
        assert_eq!(s.line_endings, LineEndings::Crlf);
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn identifies_boundary_sidecar() {
        let p = tmp(
            "b04",
            "HEC-RAS 7.0.2 October 2026\nInitial Conditions Flow Information\n 3\nProject Title, Plan Title and Plan ShortID\nProj\nPlan\nSHORT  \nJob Control Information\n",
        );
        let s = identify(&p, SidecarKind::Boundary).unwrap();
        assert_eq!(s.short_id.as_deref(), Some("SHORT"));
        assert_eq!(s.line_endings, LineEndings::Lf);
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn rejects_non_sidecar() {
        let p = tmp("bad", "not a sidecar\n");
        assert!(identify(&p, SidecarKind::Boundary).is_err());
        std::fs::remove_file(p).unwrap();
    }
}
