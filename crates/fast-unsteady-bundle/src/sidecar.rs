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

/// Title of the boundary-sidecar block whose first line holds the plan's two roughness-factor
/// switches (`       F       F` when both are off).
pub const ROUGHNESS_FLAG_TITLE: &str = "Flow and Seasonal Roughness Flag (plan)";

/// Capability key refused when the plan enables flow roughness factors (`T` in the first field).
pub const FLOW_ROUGHNESS_KEY: &str = "plan.flow_roughness_factors";

/// Capability key refused when the plan enables seasonal roughness factors (`T` in the second
/// field).
pub const SEASONAL_ROUGHNESS_KEY: &str = "plan.seasonal_roughness_factors";

/// Capability key refused when the switch line cannot be read as two `T`/`F` fields.
pub const ROUGHNESS_FLAGS_UNREADABLE_KEY: &str = "plan.roughness_flags_unreadable";

/// Phase planned to add flow and seasonal roughness factors.
pub const ROUGHNESS_FACTORS_PHASE: &str = "P3";

/// The two switches under [`ROUGHNESS_FLAG_TITLE`]: flow roughness factors (1D cross sections and
/// 2D calibration regions, by discharge) and seasonal roughness factors (by date). No solver
/// applies either factor, so an enabled switch must be refused rather than read as `1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RoughnessFlags {
    pub flow_roughness_factors: bool,
    pub seasonal_roughness_factors: bool,
}

impl RoughnessFlags {
    /// Neither factor is enabled.
    pub const INACTIVE: Self = Self {
        flow_roughness_factors: false,
        seasonal_roughness_factors: false,
    };

    /// Whether either factor is enabled.
    pub fn any(self) -> bool {
        self.flow_roughness_factors || self.seasonal_roughness_factors
    }

    /// The refusal key and a description for each enabled factor, flow first.
    pub fn active(self) -> Vec<(&'static str, &'static str)> {
        let mut out = Vec::new();
        if self.flow_roughness_factors {
            out.push((
                FLOW_ROUGHNESS_KEY,
                "flow roughness factors are enabled (Flow and Seasonal Roughness Flag = T in the boundary sidecar); no solver applies them",
            ));
        }
        if self.seasonal_roughness_factors {
            out.push((
                SEASONAL_ROUGHNESS_KEY,
                "seasonal roughness factors are enabled (Flow and Seasonal Roughness Flag = T in the boundary sidecar); no solver applies them",
            ));
        }
        out
    }

    /// `Err` naming every enabled factor, for callers that report refusals as strings.
    pub fn ensure_inactive(self) -> Result<(), String> {
        let active = self.active();
        if active.is_empty() {
            return Ok(());
        }
        Err(active
            .iter()
            .map(|(key, detail)| format!("{key}: {detail}"))
            .collect::<Vec<_>>()
            .join("; "))
    }
}

fn roughness_flag(field: &str) -> Result<bool, String> {
    match field {
        "T" => Ok(true),
        "F" => Ok(false),
        other => Err(format!(
            "'{ROUGHNESS_FLAG_TITLE}' field {other:?} is neither T nor F"
        )),
    }
}

/// Reads the two switches on the line after [`ROUGHNESS_FLAG_TITLE`]. `Ok(None)` when the block
/// is absent; `Err` when the heading appears more than once or when the switch line is missing or
/// is not exactly two `T`/`F` fields (fail closed: an unreadable or duplicated switch block is
/// never taken as off).
pub fn roughness_flags(text: &str) -> Result<Option<RoughnessFlags>, String> {
    let mut lines = text.lines().map(|l| l.trim_end_matches('\r'));
    let mut found = None;
    while let Some(line) = lines.next() {
        if line.trim() != ROUGHNESS_FLAG_TITLE {
            continue;
        }
        if found.is_some() {
            return Err(format!(
                "'{ROUGHNESS_FLAG_TITLE}' appears more than once in boundary sidecar"
            ));
        }
        let switches = lines
            .next()
            .ok_or_else(|| format!("'{ROUGHNESS_FLAG_TITLE}' has no switch line"))?;
        if !switches.is_ascii() {
            return Err(format!(
                "'{ROUGHNESS_FLAG_TITLE}' switch line {switches:?} contains non-ASCII characters"
            ));
        }
        let fields: Vec<&str> = switches.split_ascii_whitespace().collect();
        let [flow, seasonal] = fields.as_slice() else {
            return Err(format!(
                "'{ROUGHNESS_FLAG_TITLE}' switch line {switches:?} does not hold two T/F fields"
            ));
        };
        found = Some(RoughnessFlags {
            flow_roughness_factors: roughness_flag(flow)?,
            seasonal_roughness_factors: roughness_flag(seasonal)?,
        });
    }
    Ok(found)
}

/// [`roughness_flags`] on raw sidecar bytes using lossy UTF-8 decoding, so unrelated non-UTF-8
/// bytes (for example in a project or plan title) do not spuriously reject a valid ASCII `F F`
/// record while any non-ASCII byte inside the switch line still fails closed.
pub fn roughness_flags_from_bytes(bytes: &[u8]) -> Result<Option<RoughnessFlags>, String> {
    roughness_flags(&String::from_utf8_lossy(bytes))
}

/// [`roughness_flags_from_bytes`] of the sidecar at `path`.
pub fn read_roughness_flags(path: &Path) -> Result<Option<RoughnessFlags>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    roughness_flags_from_bytes(&bytes)
}

/// Requires a single valid [`ROUGHNESS_FLAG_TITLE`] block in a HEC-RAS 7.0.x boundary sidecar.
/// Every supported 7.0.x `.b##` layout emits this block; an absent, duplicated, or malformed
/// block fails closed so capability assessment and every direct solver reader agree.
pub fn require_roughness_flags(text: &str) -> Result<RoughnessFlags, String> {
    roughness_flags(text)?
        .ok_or_else(|| format!("boundary sidecar has no '{ROUGHNESS_FLAG_TITLE}' block"))
}

/// [`require_roughness_flags`] on raw sidecar bytes using lossy UTF-8 decoding.
pub fn require_roughness_flags_from_bytes(bytes: &[u8]) -> Result<RoughnessFlags, String> {
    require_roughness_flags(&String::from_utf8_lossy(bytes))
}

/// [`require_roughness_flags_from_bytes`] of the sidecar at `path`.
pub fn read_required_roughness_flags(path: &Path) -> Result<RoughnessFlags, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    require_roughness_flags_from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Titled blocks observed in boundary sidecars (from our own native runs).
const BOUNDARY_TITLES: &[&str] = &[
    "Initial Conditions Flow Information",
    ROUGHNESS_FLAG_TITLE,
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

    /// Boundary sidecar with the given roughness switch line (native layout: two right-aligned
    /// fields of width 8).
    fn with_roughness(switches: &str) -> String {
        format!(
            "HEC-RAS 7.0.2 October 2026\r\nInitial Conditions Flow Information\r\n 3\r\n{ROUGHNESS_FLAG_TITLE}\r\n{switches}\r\n       3       0  0.001\r\n"
        )
    }

    #[test]
    fn roughness_flags_off_pass() {
        let flags = roughness_flags(&with_roughness("       F       F")).unwrap();
        assert_eq!(flags, Some(RoughnessFlags::INACTIVE));
        assert!(!flags.unwrap().any());
        assert!(flags.unwrap().ensure_inactive().is_ok());
    }

    #[test]
    fn roughness_flags_enabled_are_refused() {
        for (switches, flow, seasonal, keys) in [
            ("       T       F", true, false, vec![FLOW_ROUGHNESS_KEY]),
            (
                "       F       T",
                false,
                true,
                vec![SEASONAL_ROUGHNESS_KEY],
            ),
            (
                "       T       T",
                true,
                true,
                vec![FLOW_ROUGHNESS_KEY, SEASONAL_ROUGHNESS_KEY],
            ),
        ] {
            let flags = roughness_flags(&with_roughness(switches))
                .unwrap()
                .unwrap_or_else(|| panic!("{switches:?}: block not found"));
            assert_eq!(flags.flow_roughness_factors, flow, "{switches:?}");
            assert_eq!(flags.seasonal_roughness_factors, seasonal, "{switches:?}");
            assert!(flags.any(), "{switches:?}");
            let active: Vec<_> = flags.active().into_iter().map(|(k, _)| k).collect();
            assert_eq!(active, keys, "{switches:?}");
            let err = flags.ensure_inactive().unwrap_err();
            for key in keys {
                assert!(err.contains(key), "{switches:?}: {err}");
            }
        }
    }

    #[test]
    fn roughness_flags_unreadable_fail_closed() {
        for switches in [
            "       X       F",
            "       T",
            "       F       F       F",
            "",
        ] {
            assert!(
                roughness_flags(&with_roughness(switches)).is_err(),
                "{switches:?} must not read as off"
            );
        }
        let truncated = format!("HEC-RAS 7.0.2 October 2026\n{ROUGHNESS_FLAG_TITLE}");
        assert!(roughness_flags(&truncated).is_err());
        assert_eq!(
            roughness_flags("HEC-RAS 7.0.2 October 2026\n").unwrap(),
            None
        );
        assert!(require_roughness_flags("HEC-RAS 7.0.2 October 2026\n").is_err());
    }

    #[test]
    fn duplicate_roughness_flag_blocks_are_rejected() {
        for second in [
            format!("{ROUGHNESS_FLAG_TITLE}\r\n       T       T\r\n"),
            format!("{ROUGHNESS_FLAG_TITLE}\r\n       F       F\r\n"),
            format!("{ROUGHNESS_FLAG_TITLE}\r\n       X       F\r\n"),
            ROUGHNESS_FLAG_TITLE.to_owned(),
        ] {
            let combined = format!("{}{second}", with_roughness("       F       F"));
            let err = roughness_flags(&combined)
                .expect_err("duplicate roughness flag block must fail closed");
            assert!(err.contains("more than once"), "{err}");
            assert!(require_roughness_flags(&combined).is_err());
        }
    }

    #[test]
    fn roughness_flags_byte_scanner_handles_non_utf8() {
        let mut valid_with_unrelated_non_utf8 =
            b"HEC-RAS 7.0.2 October 2026\r\nProject Title \xff\xfe\r\n".to_vec();
        valid_with_unrelated_non_utf8.extend_from_slice(
            format!("{ROUGHNESS_FLAG_TITLE}\r\n       F       F\r\n").as_bytes(),
        );
        assert_eq!(
            roughness_flags_from_bytes(&valid_with_unrelated_non_utf8).unwrap(),
            Some(RoughnessFlags::INACTIVE)
        );
        assert_eq!(
            require_roughness_flags_from_bytes(&valid_with_unrelated_non_utf8).unwrap(),
            RoughnessFlags::INACTIVE
        );

        let mut non_ascii_in_switch = b"HEC-RAS 7.0.2 October 2026\r\n".to_vec();
        non_ascii_in_switch
            .extend_from_slice(format!("{ROUGHNESS_FLAG_TITLE}\r\n       F       ").as_bytes());
        non_ascii_in_switch.push(0xff);
        non_ascii_in_switch.extend_from_slice(b"\r\n");
        assert!(roughness_flags_from_bytes(&non_ascii_in_switch).is_err());
        assert!(require_roughness_flags_from_bytes(&non_ascii_in_switch).is_err());

        let nbsp_between_switches =
            format!("HEC-RAS 7.0.2 October 2026\r\n{ROUGHNESS_FLAG_TITLE}\r\nF\u{00A0}F\r\n");
        assert!(roughness_flags(&nbsp_between_switches).is_err());
        assert!(roughness_flags_from_bytes(nbsp_between_switches.as_bytes()).is_err());
        assert!(require_roughness_flags_from_bytes(nbsp_between_switches.as_bytes()).is_err());

        let p =
            std::env::temp_dir().join(format!("fu-sidecar-{}-non-utf8.b06", std::process::id()));
        std::fs::write(&p, &valid_with_unrelated_non_utf8).unwrap();
        assert_eq!(
            read_required_roughness_flags(&p).unwrap(),
            RoughnessFlags::INACTIVE
        );
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn identification_still_accepts_enabled_roughness_flags() {
        // Identification only names the blocks; the capability report refuses the switches.
        let p = tmp("b05", &with_roughness("       T       T"));
        let s = identify(&p, SidecarKind::Boundary).unwrap();
        assert!(s.sections.iter().any(|t| t == ROUGHNESS_FLAG_TITLE));
        assert_eq!(
            read_roughness_flags(&p).unwrap(),
            Some(RoughnessFlags {
                flow_roughness_factors: true,
                seasonal_roughness_factors: true,
            })
        );
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn rejects_non_sidecar() {
        let p = tmp("bad", "not a sidecar\n");
        assert!(identify(&p, SidecarKind::Boundary).is_err());
        std::fs::remove_file(p).unwrap();
    }
}
