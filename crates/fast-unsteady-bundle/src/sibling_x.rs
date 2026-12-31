//! Fail-closed geometry and schematic validation for `--x-from-sibling-plan`.
//!
//! HEC-RAS writes one `<project>.x<g##>` execution sidecar per geometry number and stamps Line 3
//! of `Section - Arrays Sizes` with the `Short Identifier` of whichever plan last preprocessed
//! that geometry. When `--x-from-sibling-plan` is requested, [`validate`] relaxes ONLY that Line 3
//! plan-short-ID match while verifying strict structural invariants between the `.x##` execution
//! sidecar, the plan HDF's geometry/schematic tables, and the target plan's `.b##` boundary
//! sidecar so that a stale, edited, wrong-geometry, ungaged-`NODE 7`, or rule-gate-mismatched
//! `.x##` is always refused.

use crate::execution_nodes::ExecutionNodes;
use crate::hdf::H5;
use crate::ruleset::RuleSet;
use crate::sidecar::SidecarInfo;
use crate::{BundleError, Check, PlanInfo};

/// Characters per numeric field in HEC-RAS fixed-width execution records.
const FIELD: usize = 8;

/// Numeric `NODE` record type of an ungaged Z-Q bound inserted from a `.u##` flow file.
const UNGAGED_ZQ_NODE: i32 = 7;

/// Tolerance for comparing fixed-width execution text floats against HDF f32 attributes.
const FLOAT_TOL: f32 = 1e-3;

/// Top-level `Section - ...` titles that end a preceding top-level section in `.x##`.
const TOP_LEVEL_SECTIONS: &[&str] = &[
    "Arrays Sizes",
    "Expansion and Contraction Coefficients",
    "Expansion and Contraction Coefficients (Unsteady)",
    "Minor Loss Coefficients",
    "Minor Loss Coefficients (Geometry)",
    "Job Control",
    "Junction Information",
    "Reach Boundaries",
    "Encroachment Data",
    "Observed Water Surface Data",
    "Roughness Change Factors",
    "Breach Data",
    "Storage Area Data",
    "Storage Area Connection Data",
    "Pump Station Data",
    "River Reach Data",
    "Modified Puls Routing",
];

fn trim_width(s: &str, width: usize) -> &str {
    let s = s.trim();
    match s.char_indices().nth(width) {
        Some((idx, _)) => s[..idx].trim_end(),
        None => s,
    }
}

fn fixed_field(line: &str, index: usize) -> &str {
    let start = index * FIELD;
    let end = (start + FIELD).min(line.len());
    line.get(start..end).unwrap_or("").trim()
}

/// Parses an integer column from a fixed-8-column Fortran line, falling back to whitespace tokens
/// only when the line is narrower than the fixed column layout.
fn parse_col_usize(line: &str, col: usize) -> Option<usize> {
    let end = (col + 1) * FIELD;
    if line.len() >= end {
        let slice = line.get(col * FIELD..end)?.trim();
        if !slice.is_empty() && !slice.bytes().any(|b| b.is_ascii_whitespace()) {
            return slice.parse().ok();
        }
    }
    line.split_whitespace().nth(col)?.parse().ok()
}

fn parse_col_f32(line: &str, col: usize) -> Option<f32> {
    let end = (col + 1) * FIELD;
    if line.len() >= end {
        let slice = line.get(col * FIELD..end)?.trim();
        if !slice.is_empty() && !slice.bytes().any(|b| b.is_ascii_whitespace()) {
            return slice.parse::<f32>().ok().filter(|v| v.is_finite());
        }
    }
    line.split_whitespace()
        .nth(col)?
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
}

#[derive(Debug, Default)]
struct ParsedExecutionSidecar {
    arrays_schematic_nodes: Option<usize>,
    arrays_schematic_nodes_line9: Option<usize>,
    arrays_junctions: Option<usize>,
    junction_count: Option<usize>,
    reach_boundaries: Vec<ReachBoundary>,
    sa_names: Vec<String>,
    conn_names: Vec<String>,
    pump_names: Vec<String>,
    gate_openings: Vec<GateOpeningRecord>,
}

#[derive(Debug)]
struct ReachBoundary {
    start_node: usize,
    end_node: usize,
    river: String,
}

#[derive(Debug)]
struct GateOpeningRecord {
    line: usize,
    openings: Option<usize>,
    opening_value: Option<f32>,
}

fn is_top_level_section(line: &str) -> Option<&str> {
    let title = line.strip_prefix("Section - ")?.trim();
    TOP_LEVEL_SECTIONS
        .iter()
        .copied()
        .find(|&known| known == title)
}

fn parse_execution_structure(lines: &[&str]) -> Result<ParsedExecutionSidecar, String> {
    let mut out = ParsedExecutionSidecar::default();
    let mut i = 0;
    while i < lines.len() {
        let Some(section) = is_top_level_section(lines[i]) else {
            i += 1;
            continue;
        };
        i += 1;
        match section {
            "Arrays Sizes" => {
                let mut rows = Vec::new();
                while i < lines.len() && !lines[i].starts_with("Section - ") {
                    rows.push(lines[i]);
                    i += 1;
                }
                // Row 0 is Line 3 (Short Identifier); Row 1 is Line 4 (reaches, max nodes,
                // junctions, ...); Row 2 is Line 5 (total schematic nodes, ...); Row 6 is Line 9
                // (col 7 = total schematic nodes).
                if let Some(row1) = rows.get(1) {
                    out.arrays_junctions = parse_col_usize(row1, 2);
                }
                if let Some(row2) = rows.get(2) {
                    out.arrays_schematic_nodes = parse_col_usize(row2, 0);
                }
                if let Some(row6) = rows.get(6) {
                    out.arrays_schematic_nodes_line9 = parse_col_usize(row6, 7);
                }
            }
            "Junction Information" => {
                let mut count = 0usize;
                while i < lines.len() && !lines[i].starts_with("Section - ") {
                    let line = lines[i];
                    if line.trim().is_empty() {
                        i += 1;
                        continue;
                    }
                    let head: Vec<&str> = line.split_whitespace().collect();
                    if head.len() < 3 || !matches!(head[0], "T" | "F") {
                        return Err(format!(
                            "Section - Junction Information line {}: malformed junction header",
                            i + 1
                        ));
                    }
                    let n_up: usize = head[1].parse().map_err(|_| {
                        format!(
                            "Section - Junction Information line {}: unreadable upstream count",
                            i + 1
                        )
                    })?;
                    let n_dn: usize = head[2].parse().map_err(|_| {
                        format!(
                            "Section - Junction Information line {}: unreadable downstream count",
                            i + 1
                        )
                    })?;
                    // Up reach list + down reach list + 3 * max(n_up, n_dn) junction lengths.
                    let multi = n_dn.max(n_up).max(1);
                    let mut vals = 0usize;
                    let mut k = i + 3;
                    if k > lines.len() {
                        return Err(format!(
                            "Section - Junction Information line {}: truncated junction record",
                            i + 1
                        ));
                    }
                    while vals < 3 * multi {
                        let Some(l) = lines.get(k) else {
                            return Err(format!(
                                "Section - Junction Information line {}: truncated junction lengths",
                                i + 1
                            ));
                        };
                        if l.starts_with("Section - ") {
                            return Err(format!(
                                "Section - Junction Information line {}: truncated junction lengths",
                                i + 1
                            ));
                        }
                        vals += count_fields8(l);
                        k += 1;
                    }
                    count += 1;
                    i = k;
                }
                out.junction_count = Some(count);
            }
            "Reach Boundaries" => {
                while i < lines.len() && !lines[i].starts_with("Section - ") {
                    let line = lines[i];
                    if matches!(fixed_field(line, 0), "T" | "F")
                        && matches!(fixed_field(line, 1), "T" | "F")
                    {
                        let start_node = parse_col_usize(line, 2).ok_or_else(|| {
                            format!(
                                "Section - Reach Boundaries line {}: unreadable start node",
                                i + 1
                            )
                        })?;
                        let end_node = parse_col_usize(line, 3).ok_or_else(|| {
                            format!(
                                "Section - Reach Boundaries line {}: unreadable end node",
                                i + 1
                            )
                        })?;
                        let river = line.get(40..56).unwrap_or("").trim().to_owned();
                        out.reach_boundaries.push(ReachBoundary {
                            start_node,
                            end_node,
                            river,
                        });
                    }
                    i += 1;
                }
            }
            "Storage Area Data" => {
                while i < lines.len() && is_top_level_section(lines[i]).is_none() {
                    let line = lines[i];
                    if line.starts_with("SA")
                        && line
                            .get(2..8)
                            .is_some_and(|n| n.trim().parse::<i32>().is_ok())
                    {
                        out.sa_names
                            .push(line.get(64..).unwrap_or("").trim().to_owned());
                    }
                    i += 1;
                }
            }
            "Storage Area Connection Data" => {
                while i < lines.len() && is_top_level_section(lines[i]).is_none() {
                    let line = lines[i];
                    if line.starts_with("Conn")
                        && line
                            .get(4..8)
                            .is_some_and(|n| n.trim().parse::<i32>().is_ok())
                    {
                        out.conn_names
                            .push(line.get(64..).unwrap_or("").trim().to_owned());
                    }
                    if line.trim() == "Section - Gate Opening Data" {
                        out.gate_openings.push(read_gate_opening(lines, i));
                    }
                    i += 1;
                }
            }
            "Pump Station Data" => {
                while i < lines.len() && is_top_level_section(lines[i]).is_none() {
                    let line = lines[i];
                    if line.starts_with("Pump")
                        && line
                            .get(4..8)
                            .is_some_and(|n| n.trim().parse::<i32>().is_ok())
                    {
                        out.pump_names
                            .push(line.get(64..).unwrap_or("").trim().to_owned());
                    }
                    i += 1;
                }
            }
            "River Reach Data" => {
                while i < lines.len() && is_top_level_section(lines[i]).is_none() {
                    if lines[i].trim() == "Section - Gate Opening Data" {
                        out.gate_openings.push(read_gate_opening(lines, i));
                    }
                    i += 1;
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

fn count_fields8(line: &str) -> usize {
    let b = line.as_bytes();
    let mut n = 0;
    let mut i = 0;
    while i < b.len() {
        let j = (i + FIELD).min(b.len());
        if !line[i..j].trim().is_empty() {
            n += 1;
        }
        i = j;
    }
    n
}

fn read_gate_opening(lines: &[&str], header_line: usize) -> GateOpeningRecord {
    let Some(data) = lines.get(header_line + 1) else {
        return GateOpeningRecord {
            line: header_line + 1,
            openings: None,
            opening_value: None,
        };
    };
    let openings = parse_col_usize(data, 0);
    let opening_value = parse_col_f32(data, 1);
    GateOpeningRecord {
        line: header_line + 1,
        openings,
        opening_value,
    }
}

/// Checks whether the target plan's `.b##` boundary sidecar requests non-time-series gate control
/// (e.g. `Rule Gate Data` or elevation-controlled gates), which writes flow-file-dependent initial
/// gate openings into `.x##`.
fn boundary_has_non_timeseries_gates(boundary_text: &str) -> Result<Option<String>, String> {
    const HEADER: &str = "Number of Gate Groups and Internal Boundaries with Gates";
    const LOCATION: &str = "Time Series of Gate Opening Data for:";
    let mut lines = boundary_text.lines().map(|l| l.trim_end_matches('\r'));
    if !lines.any(|l| l.trim() == HEADER) {
        return Ok(None);
    }
    let counts_line = lines
        .next()
        .ok_or_else(|| "missing gate-group counts after header in boundary sidecar".to_owned())?;
    let counts: Vec<usize> = counts_line
        .split_whitespace()
        .map(|s| s.parse::<usize>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("unreadable gate-group counts {counts_line:?} in boundary sidecar"))?;
    if counts.len() < 4 {
        return Err(format!(
            "short gate-group counts {counts_line:?} in boundary sidecar"
        ));
    }
    let locations = counts[2];
    let other = counts[3];
    if other != 0 {
        return Ok(Some(format!(
            "boundary sidecar specifies {other} non-time-series gate control(s) (e.g. Rule Gate Data)"
        )));
    }
    let mut checked = 0usize;
    while checked < locations {
        let Some(line) = lines.next() else {
            return Err("truncated gate opening block in boundary sidecar".to_owned());
        };
        if !line.starts_with(LOCATION) {
            continue;
        }
        let controls = lines
            .next()
            .ok_or_else(|| "missing structure gate controls in boundary sidecar".to_owned())?;
        let fields: Vec<&str> = controls.split_whitespace().collect();
        if fields.len() < 5 || fields[2..5] != ["T", "F", "F"] {
            return Ok(Some(format!(
                "boundary sidecar gate location {line:?} uses non-time-series gate control ({controls:?})"
            )));
        }
        checked += 1;
    }
    Ok(None)
}

fn sorted_prefixes(names: impl IntoIterator<Item = String>, width: usize) -> Vec<String> {
    let mut out: Vec<String> = names
        .into_iter()
        .map(|n| trim_width(&n, width).to_owned())
        .collect();
    out.sort();
    out
}

/// Validates every strict geometry and schematic invariant required to safely reuse a sibling
/// plan's `.x##` execution sidecar under `--x-from-sibling-plan`.
///
/// Returns validation [`Check`] entries to append to `BundleSummary::validation`. Any failed check
/// (`ok == false`) causes `Bundle::open_with_options` to refuse the bundle fail-closed.
#[allow(clippy::too_many_arguments)]
pub fn validate(
    h5: &H5,
    plan: &PlanInfo,
    boundary_sidecar: &SidecarInfo,
    execution_sidecar: &SidecarInfo,
    plan_geometry_number: Option<&str>,
    sidecar_geometry_number: &str,
    geometry_token_given: bool,
    written_by: RuleSet,
) -> Result<Vec<Check>, BundleError> {
    let mut checks = Vec::new();
    let mut check = |item: &str, ok: bool, detail: String| {
        checks.push(Check {
            item: item.into(),
            ok,
            detail,
        });
    };

    // 1. Sibling short ID present and non-empty.
    let sidecar_short_id = execution_sidecar
        .short_id
        .as_deref()
        .map(str::trim)
        .unwrap_or("");
    check(
        "execution sidecar: sibling plan short ID admitted",
        !sidecar_short_id.is_empty(),
        if sidecar_short_id.is_empty() {
            "missing or blank Short Identifier in execution sidecar".to_owned()
        } else {
            format!(
                "sidecar short ID {:?} reused for plan short ID {:?} (--x-from-sibling-plan)",
                sidecar_short_id, plan.plan_short_id
            )
        },
    );

    // 2. Geometry suffix match (g## / x##), unless overridden via --x.
    match plan_geometry_number {
        Some(plan_geom) if plan_geom == sidecar_geometry_number => {
            check(
                "execution sidecar: geometry suffix matches plan geometry",
                true,
                format!("x{sidecar_geometry_number} matches g{plan_geom}"),
            );
        }
        Some(plan_geom) if geometry_token_given => {
            check(
                "execution sidecar: geometry suffix matches plan geometry",
                true,
                format!(
                    "x{sidecar_geometry_number} explicitly selected via --x (plan geometry is \
                     g{plan_geom}); strict schematic invariants enforced"
                ),
            );
        }
        Some(plan_geom) => {
            check(
                "execution sidecar: geometry suffix matches plan geometry",
                false,
                format!("x{sidecar_geometry_number} does not match plan geometry g{plan_geom}"),
            );
        }
        None => {
            check(
                "execution sidecar: geometry suffix matches plan geometry",
                false,
                format!(
                    "cannot extract two-digit geometry suffix from Plan Information Geometry Filename {:?}",
                    plan.geometry_filename
                ),
            );
        }
    }

    // Read execution sidecar text once for all structural checks.
    let raw = std::fs::read(&execution_sidecar.path)
        .map_err(|e| BundleError::Read(format!("{}: {e}", execution_sidecar.path.display())))?;
    let text = String::from_utf8_lossy(&raw);
    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();

    let parsed = match parse_execution_structure(&lines) {
        Ok(p) => p,
        Err(detail) => {
            check(
                "execution sidecar: structural sections parse",
                false,
                detail,
            );
            return Ok(checks);
        }
    };

    // 3. HDF schematic lookup table (`NODE2IBC`) must exist so every schematic count is verified.
    let hdf_schematic = h5
        .shape("Geometry/GeomPreprocess/NODE2ICS/NODE2IBC")?
        .and_then(|s| s.first().copied())
        .map(|n| n as usize);
    let Some(hdf_schematic) = hdf_schematic else {
        check(
            "execution sidecar: HDF NODE2IBC schematic table present",
            false,
            "missing Geometry/GeomPreprocess/NODE2ICS/NODE2IBC; cannot verify sibling execution \
             sidecar schematic invariants"
                .to_owned(),
        );
        return Ok(checks);
    };

    // 4. `Section - Arrays Sizes` schematic node count matches HDF `NODE2IBC`.
    let arrays_ok = parsed.arrays_schematic_nodes == Some(hdf_schematic)
        && parsed
            .arrays_schematic_nodes_line9
            .is_none_or(|n| n == hdf_schematic);
    check(
        "execution sidecar: Section - Arrays Sizes schematic node count matches HDF NODE2IBC",
        arrays_ok,
        format!(
            "Arrays Sizes={:?} (line9={:?}), HDF NODE2IBC={hdf_schematic}",
            parsed.arrays_schematic_nodes, parsed.arrays_schematic_nodes_line9
        ),
    );

    // 5. Parse river NODE records via ExecutionNodes and reject flow-dependent NODE 7 or unknown
    //    NODE kinds.
    let exec_nodes = match ExecutionNodes::parse(&text, hdf_schematic) {
        Ok(nodes) => nodes,
        Err(detail) => {
            check(
                "execution sidecar: ExecutionNodes schematic count matches HDF NODE2IBC",
                false,
                detail,
            );
            return Ok(checks);
        }
    };
    let node7_stations: Vec<&str> = exec_nodes
        .nodes
        .iter()
        .filter(|n| n.kind() == UNGAGED_ZQ_NODE)
        .map(|n| n.station.as_str())
        .collect();
    let unknown_kinds: Vec<i32> = exec_nodes
        .nodes
        .iter()
        .map(|n| n.kind())
        .filter(|&k| !(1..=6).contains(&k) && k != UNGAGED_ZQ_NODE)
        .collect();
    check(
        "execution sidecar: no flow-dependent ungaged NODE 7 records",
        node7_stations.is_empty() && unknown_kinds.is_empty(),
        if !node7_stations.is_empty() {
            format!(
                "found {} flow-dependent ungaged Z-Q bound NODE 7 record(s) at RS {:?}",
                node7_stations.len(),
                node7_stations
            )
        } else if !unknown_kinds.is_empty() {
            format!("found unknown NODE record kind(s): {unknown_kinds:?}")
        } else {
            "0 ungaged NODE 7 records".to_owned()
        },
    );

    // Exact schematic sum: SA/2D + Conn + Pump + River NODEs == HDF NODE2IBC.
    let non_river = parsed.sa_names.len() + parsed.conn_names.len() + parsed.pump_names.len();
    let total_x_schematic = non_river + exec_nodes.nodes.len();
    check(
        "execution sidecar: schematic node count matches HDF NODE2IBC",
        total_x_schematic == hdf_schematic,
        format!(
            "SA/2D({}) + Conn({}) + Pump({}) + River NODE({}) = {total_x_schematic}, HDF NODE2IBC = {hdf_schematic}",
            parsed.sa_names.len(),
            parsed.conn_names.len(),
            parsed.pump_names.len(),
            exec_nodes.nodes.len(),
        ),
    );

    // 6. Cross sections (NODE 1): count, reach name, RS ordering, and Reach Boundaries river name.
    let hdf_xs_count = h5
        .shape("Geometry/Cross Sections/Attributes")?
        .and_then(|s| s.first().copied())
        .unwrap_or(0) as usize;
    let x_xs: Vec<(usize, &crate::execution_nodes::Node)> = exec_nodes
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.is_cross_section())
        .collect();
    if hdf_xs_count > 0 {
        let hdf_xs = h5.compound_strings(
            "Geometry/Cross Sections/Attributes",
            &["River", "Reach", "RS"],
        )?;
        let mut xs_mismatch: Option<String> = None;
        if x_xs.len() != hdf_xs.len() {
            xs_mismatch = Some(format!(
                "sidecar has {} NODE 1 cross sections, HDF has {}",
                x_xs.len(),
                hdf_xs.len()
            ));
        } else {
            for (idx, ((node_idx, x_node), hdf_row)) in x_xs.iter().zip(&hdf_xs).enumerate() {
                let want_reach = trim_width(&hdf_row[1], 16);
                let want_rs = trim_width(&hdf_row[2], 8);
                if x_node.reach != want_reach || x_node.station != want_rs {
                    xs_mismatch = Some(format!(
                        "cross section #{idx} mismatch: sidecar ({:?}, RS {:?}) vs HDF ({:?}, RS {:?})",
                        x_node.reach, x_node.station, want_reach, want_rs
                    ));
                    break;
                }
                if !parsed.reach_boundaries.is_empty() {
                    let snn = non_river + node_idx + 1;
                    let want_river = trim_width(&hdf_row[0], 16);
                    match parsed
                        .reach_boundaries
                        .iter()
                        .find(|rb| (rb.start_node..=rb.end_node).contains(&snn))
                    {
                        Some(rb) if rb.river == want_river => {}
                        Some(rb) => {
                            xs_mismatch = Some(format!(
                                "cross section #{idx} (schematic node {snn}, RS {want_rs:?}) \
                                 river mismatch: sidecar Reach Boundaries {:?} vs HDF {:?}",
                                rb.river, want_river
                            ));
                            break;
                        }
                        None => {
                            xs_mismatch = Some(format!(
                                "cross section #{idx} (schematic node {snn}, RS {want_rs:?}) \
                                 falls outside all Section - Reach Boundaries ranges"
                            ));
                            break;
                        }
                    }
                }
            }
        }
        check(
            "execution sidecar: cross sections match HDF River/Reach/RS order",
            xs_mismatch.is_none(),
            xs_mismatch.unwrap_or_else(|| format!("{} cross section(s) matched", hdf_xs.len())),
        );
    } else {
        // 2D-only plan: verify 2D Flow Areas exist and river nodes contain no non-XS structures.
        let non_xs = exec_nodes
            .nodes
            .iter()
            .filter(|n| !n.is_cross_section())
            .count();
        let two_d_areas = h5
            .shape("Geometry/2D Flow Areas/Attributes")?
            .and_then(|s| s.first().copied())
            .unwrap_or(0);
        check(
            "execution sidecar: 2D-only river nodes contain only placeholder cross sections",
            two_d_areas > 0 && non_xs == 0,
            format!(
                "2D areas={two_d_areas}, placeholder NODE 1={}, non-XS river NODE={non_xs}",
                x_xs.len()
            ),
        );
    }

    // 7. Storage Areas and 2D Flow Areas (`SA` records).
    let mut hdf_sa_names = Vec::new();
    if h5
        .shape("Geometry/Storage Areas/Attributes")?
        .and_then(|s| s.first().copied())
        .unwrap_or(0)
        > 0
    {
        for row in h5.compound_strings("Geometry/Storage Areas/Attributes", &["Name"])? {
            hdf_sa_names.push(row[0].clone());
        }
    }
    if h5
        .shape("Geometry/2D Flow Areas/Attributes")?
        .and_then(|s| s.first().copied())
        .unwrap_or(0)
        > 0
    {
        for row in h5.compound_strings("Geometry/2D Flow Areas/Attributes", &["Name"])? {
            hdf_sa_names.push(row[0].clone());
        }
    }
    let x_sa_sorted = sorted_prefixes(parsed.sa_names.clone(), 16);
    let hdf_sa_sorted = sorted_prefixes(hdf_sa_names, 16);
    check(
        "execution sidecar: storage and 2D areas match HDF",
        x_sa_sorted == hdf_sa_sorted,
        if x_sa_sorted == hdf_sa_sorted {
            format!("{} storage/2D area(s) matched", x_sa_sorted.len())
        } else {
            format!("sidecar SA={x_sa_sorted:?} vs HDF SA/2D={hdf_sa_sorted:?}")
        },
    );

    // 8. Structures (`NODE 2..=6` and `Conn` records) vs `Geometry/Structures/Attributes`.
    const STRUCT_ATTR: &str = "Geometry/Structures/Attributes";
    let hdf_struct_count = h5
        .shape(STRUCT_ATTR)?
        .and_then(|s| s.first().copied())
        .unwrap_or(0) as usize;
    let x_counts =
        [2, 3, 4, 5, 6].map(|kind| exec_nodes.nodes.iter().filter(|n| n.kind() == kind).count());
    if hdf_struct_count == 0 {
        let any_x_struct = x_counts.iter().any(|&c| c != 0) || !parsed.conn_names.is_empty();
        check(
            "execution sidecar: structures match HDF",
            !any_x_struct,
            if any_x_struct {
                format!(
                    "HDF has 0 structures, but sidecar has NODE 2..6 counts {x_counts:?} and {} Conn record(s)",
                    parsed.conn_names.len()
                )
            } else {
                "0 structures matched".to_owned()
            },
        );
    } else {
        let has_snn = h5.has_compound_member(STRUCT_ATTR, "SNN ID")?;
        let has_conn = h5.has_compound_member(STRUCT_ATTR, "Connection")?;
        let rows = h5.compound_strings(STRUCT_ATTR, &["Type", "Reach", "RS"])?;
        let conns = if has_conn {
            h5.compound_strings(STRUCT_ATTR, &["Connection"])?
        } else {
            Vec::new()
        };
        let snn_ids = if has_snn {
            h5.compound_number(STRUCT_ATTR, "SNN ID")?
        } else {
            Vec::new()
        };

        let mut hdf_counts = [0usize; 5]; // [Culvert, Bridge, Multiple Opening, Inline, Lateral]
        let mut hdf_conn_names = Vec::new();
        let mut struct_mismatch: Option<String> = None;

        for (idx, row) in rows.iter().enumerate() {
            let kind = match row[0].as_str() {
                "Culvert" => Some((0usize, 2i32)),
                "Bridge" => Some((1, 3)),
                "Multiple Opening" => Some((2, 4)),
                "Inline" => Some((3, 5)),
                "Lateral" => Some((4, 6)),
                "Connection" => {
                    if let Some(c) = conns.get(idx) {
                        hdf_conn_names.push(c[0].clone());
                    }
                    None
                }
                other => {
                    struct_mismatch = Some(format!(
                        "HDF structure #{idx} has unrecognised Type {other:?}"
                    ));
                    break;
                }
            };
            if let Some((slot, expected_node_kind)) = kind {
                hdf_counts[slot] += 1;
                if let Some(&snn_f) = snn_ids.get(idx) {
                    if !(1.0..=f64::from(u32::MAX)).contains(&snn_f) || snn_f.fract() != 0.0 {
                        struct_mismatch = Some(format!(
                            "HDF structure #{idx} ({}) has invalid SNN ID {snn_f}",
                            row[0]
                        ));
                        break;
                    }
                    let snn = snn_f as usize;
                    let Some(at) = exec_nodes.index(snn) else {
                        struct_mismatch = Some(format!(
                            "HDF structure #{idx} ({}, RS {:?}, SNN ID {snn}) is outside sidecar river nodes",
                            row[0], row[2]
                        ));
                        break;
                    };
                    let node = &exec_nodes.nodes[at];
                    let want_reach = trim_width(&row[1], 16);
                    let want_rs = trim_width(&row[2], 8);
                    if node.kind() != expected_node_kind
                        || node.reach != want_reach
                        || node.station != want_rs
                    {
                        struct_mismatch = Some(format!(
                            "structure #{idx} at SNN ID {snn} mismatch: sidecar (NODE {}, {:?}, RS {:?}) \
                             vs HDF (NODE {expected_node_kind}, {want_reach:?}, RS {want_rs:?})",
                            node.kind(),
                            node.reach,
                            node.station
                        ));
                        break;
                    }
                    // Under 6.6, lateral connectivity comes directly from `.x##`; verify every
                    // lateral record parses and references valid cross-section schematic nodes.
                    if expected_node_kind == 6 && written_by == RuleSet::Hecras66 {
                        match exec_nodes.lateral(snn) {
                            Ok(lat) => {
                                for &(attached, _) in
                                    lat.headwater.iter().chain(lat.tailwater.iter())
                                {
                                    let ok_xs = exec_nodes
                                        .index(attached)
                                        .and_then(|i| exec_nodes.nodes.get(i))
                                        .is_some_and(|n| n.is_cross_section());
                                    if !ok_xs {
                                        struct_mismatch = Some(format!(
                                            "lateral structure at SNN ID {snn} (RS {want_rs:?}) \
                                             references schematic node {attached} which is not a cross section"
                                        ));
                                        break;
                                    }
                                }
                                if struct_mismatch.is_some() {
                                    break;
                                }
                            }
                            Err(detail) => {
                                struct_mismatch = Some(format!(
                                    "lateral structure at SNN ID {snn} (RS {want_rs:?}): {detail}"
                                ));
                                break;
                            }
                        }
                    }
                }
            }
        }

        if struct_mismatch.is_none() && x_counts != hdf_counts {
            struct_mismatch = Some(format!(
                "river structure counts [Culvert, Bridge, MultOpen, Inline, Lateral] mismatch: \
                 sidecar {x_counts:?} vs HDF {hdf_counts:?}"
            ));
        }
        if struct_mismatch.is_none() {
            if has_conn {
                let x_conn_sorted = sorted_prefixes(parsed.conn_names.clone(), 16);
                let hdf_conn_sorted = sorted_prefixes(hdf_conn_names, 16);
                if x_conn_sorted != hdf_conn_sorted {
                    struct_mismatch = Some(format!(
                        "SA/2D connection mismatch: sidecar {x_conn_sorted:?} vs HDF {hdf_conn_sorted:?}"
                    ));
                }
            } else {
                let hdf_conn_count = rows.iter().filter(|r| r[0] == "Connection").count();
                if parsed.conn_names.len() != hdf_conn_count {
                    struct_mismatch = Some(format!(
                        "SA/2D connection count mismatch: sidecar {} vs HDF {hdf_conn_count}",
                        parsed.conn_names.len()
                    ));
                }
            }
        }
        check(
            "execution sidecar: structures and connections match HDF",
            struct_mismatch.is_none(),
            struct_mismatch.unwrap_or_else(|| {
                format!(
                    "{hdf_struct_count} structure(s) matched (river {hdf_counts:?}, conn {})",
                    parsed.conn_names.len()
                )
            }),
        );
    }

    // 9. Pump stations (`Pump` records) and Junctions (`Section - Junction Information`).
    let hdf_pumps = h5
        .shape("Geometry/Pump Stations/Attributes")?
        .and_then(|s| s.first().copied())
        .unwrap_or(0) as usize;
    check(
        "execution sidecar: pump stations match HDF",
        parsed.pump_names.len() == hdf_pumps,
        format!("sidecar={}, HDF={hdf_pumps}", parsed.pump_names.len()),
    );

    let hdf_junctions = h5
        .shape("Geometry/Junctions/Attributes")?
        .and_then(|s| s.first().copied())
        .unwrap_or(0) as usize;
    let junctions_ok = parsed.junction_count.is_none_or(|n| n == hdf_junctions)
        && parsed.arrays_junctions.is_none_or(|n| n == hdf_junctions);
    check(
        "execution sidecar: junctions match HDF",
        junctions_ok,
        format!(
            "sidecar={:?}, Arrays Sizes={:?}, HDF={hdf_junctions}",
            parsed.junction_count, parsed.arrays_junctions
        ),
    );

    // 10. Gate groups and Rule Gate Data guard: ensure `.x##` `Section - Gate Opening Data`
    //     matches HDF `Geometry/Structures/Gate Groups/Attributes` (count, openings, height) and
    //     that the target plan's `.b##` carries no flow-dependent rule-gate control.
    const GATE_GROUPS: &str = "Geometry/Structures/Gate Groups/Attributes";
    let hdf_gate_groups = h5
        .shape(GATE_GROUPS)?
        .and_then(|s| s.first().copied())
        .unwrap_or(0) as usize;
    let mut gate_mismatch: Option<String> = None;
    if parsed.gate_openings.len() != hdf_gate_groups {
        gate_mismatch = Some(format!(
            "sidecar has {} Section - Gate Opening Data block(s), HDF has {hdf_gate_groups} gate group(s)",
            parsed.gate_openings.len()
        ));
    } else if hdf_gate_groups > 0 {
        let hdf_openings = h5.compound_number(GATE_GROUPS, "Openings")?;
        let hdf_heights = h5.compound_f32(GATE_GROUPS, "Height")?;
        for (idx, rec) in parsed.gate_openings.iter().enumerate() {
            let want_openings = hdf_openings[idx] as usize;
            let want_height = hdf_heights[idx];
            if rec.openings != Some(want_openings) {
                gate_mismatch = Some(format!(
                    "gate group #{idx} (line {}): sidecar openings {:?} vs HDF {want_openings}",
                    rec.line, rec.openings
                ));
                break;
            }
            if let Some(val) = rec.opening_value
                && (val - want_height).abs() > FLOAT_TOL
            {
                gate_mismatch = Some(format!(
                    "gate group #{idx} (line {}): Section - Gate Opening Data value {val} differs \
                     from geometry Height {want_height} (possible flow-file Rule Gate Data mismatch)",
                    rec.line
                ));
                break;
            }
        }
        if gate_mismatch.is_none() {
            let b_raw = std::fs::read(&boundary_sidecar.path).map_err(|e| {
                BundleError::Read(format!("{}: {e}", boundary_sidecar.path.display()))
            })?;
            let b_text = String::from_utf8_lossy(&b_raw);
            match boundary_has_non_timeseries_gates(&b_text) {
                Ok(Some(reason)) => gate_mismatch = Some(reason),
                Ok(None) => {}
                Err(reason) => gate_mismatch = Some(reason),
            }
        }
    }
    check(
        "execution sidecar: gate groups and rule-gate controls match HDF",
        gate_mismatch.is_none(),
        gate_mismatch.unwrap_or_else(|| format!("{hdf_gate_groups} gate group(s) matched")),
    );

    Ok(checks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Bundle, OpenOptions};
    use fast_unsteady_h5::build::{
        F32, I32, attr_f32, attr_i32, attr_str, compound_strings_dataset, compound_type,
        contiguous, i32_dataset,
    };
    use fast_unsteady_h5::{File, H5Type, write_new};
    use std::path::PathBuf;

    const RELEASE: &str = "HEC-RAS 6.6 September 2024";

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("fu-sibling-x-{}-{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn padded(text: &str, len: usize) -> Vec<u8> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.resize(len, 0);
        bytes
    }

    fn minimal_1d_hdf(plan_short_id: &str, geom_file: &str, with_gate: bool) -> File {
        let mut file = File {
            attrs: vec![
                attr_str("File Type", "HEC-RAS Results"),
                attr_str("File Version", RELEASE),
                attr_str("Units System", "US Customary"),
            ],
            ..File::default()
        };
        file.group_attrs.push((
            "Plan Data/Plan Information".into(),
            vec![
                attr_str("Plan Name", "Plan 02"),
                attr_str("Plan ShortID", plan_short_id),
                attr_str("Geometry Filename", geom_file),
                attr_str("Simulation Start Time", "01Jan2020 00:00:00"),
                attr_str("Simulation End Time", "01Jan2020 02:00:00"),
                attr_str("Computation Time Step Base", "1MIN"),
                attr_str("Base Output Interval", "10MIN"),
            ],
        ));
        file.group_attrs.push((
            "Plan Data/Plan Parameters".into(),
            vec![
                attr_str("1D Methodology", "Finite Difference"),
                attr_f32("1D Theta", 1.0),
                attr_i32("1D Cores", 1),
            ],
        ));
        file.group_attrs.push((
            "Geometry".into(),
            vec![attr_str("Complete Geometry", "True")],
        ));
        file.group_attrs
            .push(("Geometry/GeomPreprocess".into(), Vec::new()));
        file.group_attrs.push((
            "Event Conditions".into(),
            vec![attr_str("Completed Successfully", "True")],
        ));
        file.group_attrs.push((
            "Event Conditions/Unsteady/Boundary Conditions".into(),
            Vec::new(),
        ));
        file.group_attrs.push((
            "Event Conditions/Unsteady/Initial Conditions".into(),
            vec![attr_str("Startup Mode", "Computed")],
        ));

        // 2 cross sections + optional inline structure = 2 or 3 schematic nodes.
        let n_nodes = if with_gate { 3 } else { 2 };
        let node2ibc = if with_gate { vec![0, 1, 0] } else { vec![0, 0] };
        file.datasets.push(i32_dataset(
            "Geometry/GeomPreprocess/NODE2ICS/NODE2IBC",
            &[n_nodes as u64],
            &node2ibc,
            Vec::new(),
        ));
        file.datasets.push(compound_strings_dataset(
            "Geometry/Cross Sections/Attributes",
            &[("River", 16), ("Reach", 16), ("RS", 8), ("Name", 16)],
            &[
                vec![
                    "SynthRiver".into(),
                    "Main".into(),
                    "1000".into(),
                    String::new(),
                ],
                vec![
                    "SynthRiver".into(),
                    "Main".into(),
                    "500".into(),
                    String::new(),
                ],
            ],
        ));
        if with_gate {
            let mut data = Vec::new();
            data.extend(padded("Inline", 16));
            data.extend(padded("Main", 16));
            data.extend(padded("750", 8));
            data.extend(padded("", 16));
            data.extend(2.0_f32.to_le_bytes());
            file.datasets.push(contiguous(
                "Geometry/Structures/Attributes",
                compound_type(&[
                    ("Type", H5Type::Str { len: 16 }),
                    ("Reach", H5Type::Str { len: 16 }),
                    ("RS", H5Type::Str { len: 8 }),
                    ("Connection", H5Type::Str { len: 16 }),
                    ("SNN ID", F32),
                ]),
                &[1],
                data,
            ));
            let mut gdata = Vec::new();
            gdata.extend(padded("Gate #1", 16));
            gdata.extend(2_i32.to_le_bytes());
            gdata.extend(10.0_f32.to_le_bytes());
            file.datasets.push(contiguous(
                "Geometry/Structures/Gate Groups/Attributes",
                compound_type(&[
                    ("Name", H5Type::Str { len: 16 }),
                    ("Openings", I32),
                    ("Height", F32),
                ]),
                &[1],
                gdata,
            ));
        }
        file
    }

    fn boundary_text(short_id: &str, gate_block: &str) -> String {
        format!(
            "{RELEASE}\r\n\
             Initial Conditions Flow Information\r\n 1\r\n\
             Project Title, Plan Title and Plan ShortID\r\nSynth\r\nPlan 02\r\n{short_id}\r\n\
             Job Control Information\r\n  Computation Interval  = 1MIN\r\n\
             {gate_block}"
        )
    }

    fn execution_text(
        release: &str,
        short_id: &str,
        n_nodes: usize,
        river: &str,
        reach_nodes: &str,
    ) -> String {
        format!(
            "{release}\r\n\
             Section - Arrays Sizes\r\n\
             {short_id:<64}\r\n\
             {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
             {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
             {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
             {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
             {:>8}\r\n\
             {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
             {:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\r\n\
             Section - Junction Information\r\n\
             Section - Reach Boundaries\r\n\
             {:>8}{:>8}{:>8}{:>8}{:>8}{river:<16}{:>8}{:>8}\r\n\
             Section - Storage Area Data\r\n\
             Section - Storage Area Connection Data\r\n\
             Section - Pump Station Data\r\n\
             Section - River Reach Data\r\n\
             {reach_nodes}",
            1,
            2,
            0,
            10,
            20,
            "F",
            n_nodes,
            2,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            "F",
            "T",
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            "F",
            "F",
            0,
            0,
            0,
            "F",
            0,
            0,
            "F",
            0,
            1,
            2,
            0,
            "F",
            "T",
            "F",
            0,
            n_nodes,
            30,
            "F",
            "F",
            "F",
            0,
            0,
            ".01",
            "F",
            ".01",
            20,
            ".3",
            ".01",
            "T",
            5,
            "T",
            "F",
            "T",
            "T",
            1,
            n_nodes,
            "",
            "F",
            "F",
        )
    }

    fn write_case(
        dir: &TempDir,
        plan_short_id: &str,
        x_body: &str,
        with_gate: bool,
        b_gate_block: &str,
    ) -> PathBuf {
        let hdf = dir.0.join("Synth.p02.tmp.hdf");
        write_new(&minimal_1d_hdf(plan_short_id, "Synth.g04", with_gate), &hdf).unwrap();
        std::fs::write(
            dir.0.join("Synth.b02"),
            boundary_text(plan_short_id, b_gate_block),
        )
        .unwrap();
        std::fs::write(dir.0.join("Synth.x04"), x_body).unwrap();
        hdf
    }

    const TWO_XS: &str = "\
NODE   1Main            1000                                   0\r\n\
NODE   1Main            500                                    0\r\n";

    fn short_id_mismatch(err: BundleError) -> String {
        let BundleError::Invalid(checks) = err else {
            panic!("{err}");
        };
        checks
            .into_iter()
            .find(|c| !c.ok && c.item == "execution sidecar: plan short ID matches")
            .expect("short ID mismatch")
            .detail
    }

    #[test]
    fn default_refuses_mismatched_short_id_and_sibling_flag_admits_matching_geometry() {
        let dir = TempDir::new("admit");
        let x = execution_text(RELEASE, "SIBLING_500YR", 2, "SynthRiver", TWO_XS);
        let hdf = write_case(&dir, "TARGET_100YR", &x, false, "");

        // Default mode still refuses mismatched execution sidecar short ID.
        let err = Bundle::open(&hdf, None).err().expect("default must refuse");
        let detail = short_id_mismatch(err);
        for hint in [
            "SIBLING_500YR",
            "TARGET_100YR",
            "overwrote",
            "Synth.x04 has short ID",
            "Re-prepare this plan in HEC-RAS to replace Synth.x04",
            "--x-from-sibling-plan",
            "geometry and schematic checks pass",
            "unqualified",
        ] {
            assert!(detail.contains(hint), "{detail}");
        }

        // With sibling flag, matching geometry/schematic invariants admit the bundle and record
        // both short IDs.
        let bundle = Bundle::open_with_options(
            &hdf,
            None,
            OpenOptions {
                allow_sibling_execution_sidecar: true,
            },
        )
        .expect("sibling sidecar with matching invariants must open");
        let sibling = bundle
            .summary
            .sibling_execution_sidecar
            .as_ref()
            .expect("sibling provenance recorded");
        assert_eq!(sibling.plan_short_id, "TARGET_100YR");
        assert_eq!(sibling.sidecar_short_id, "SIBLING_500YR");
        assert_eq!(sibling.plan_geometry_number, "04");
        assert_eq!(sibling.sidecar_geometry_number, "04");
    }

    #[test]
    fn mismatched_short_id_with_another_geometry_points_to_the_x_override() {
        let dir = TempDir::new("x-override");
        let target = execution_text(RELEASE, "TARGET", 2, "SynthRiver", TWO_XS);
        let hdf = write_case(&dir, "TARGET", &target, false, "");
        let other = execution_text(RELEASE, "OTHER", 2, "SynthRiver", TWO_XS);
        std::fs::write(dir.0.join("Synth.x05"), other).unwrap();

        let err = Bundle::open(&hdf, Some("05")).err().expect("wrong sidecar");
        let detail = short_id_mismatch(err);
        for hint in ["OTHER", "TARGET", ".x05", ".x04", "Remove --x", "--x 04"] {
            assert!(detail.contains(hint), "{detail}");
        }
        assert!(
            !detail.contains("overwrote") && !detail.contains("Re-prepare"),
            "{detail}"
        );
        assert!(Bundle::open(&hdf, None).is_ok());
        assert!(Bundle::open(&hdf, Some("04")).is_ok());
    }

    #[test]
    fn refuses_mismatched_release_header_even_with_sibling_flag() {
        let dir = TempDir::new("bad-release");
        let x = execution_text(
            "HEC-RAS 7.0.2 October 2026",
            "SIBLING_500YR",
            2,
            "SynthRiver",
            TWO_XS,
        );
        let hdf = write_case(&dir, "TARGET_100YR", &x, false, "");
        let err = Bundle::open_with_options(
            &hdf,
            None,
            OpenOptions {
                allow_sibling_execution_sidecar: true,
            },
        )
        .err()
        .expect("mismatched release header must fail closed");
        assert!(
            matches!(err, BundleError::Invalid(ref checks) if checks.iter().any(|c| !c.ok && c.item.contains("release header"))),
            "{err}"
        );
    }

    #[test]
    fn refuses_mismatched_station_ordering_and_node_count() {
        let opts = OpenOptions {
            allow_sibling_execution_sidecar: true,
        };
        // Swapped station order.
        let dir_order = TempDir::new("bad-order");
        let swapped = "\
NODE   1Main            500                                    0\r\n\
NODE   1Main            1000                                   0\r\n";
        let x = execution_text(RELEASE, "SIBLING_500YR", 2, "SynthRiver", swapped);
        let hdf = write_case(&dir_order, "TARGET_100YR", &x, false, "");
        let err = Bundle::open_with_options(&hdf, None, opts)
            .err()
            .expect("swapped RS must fail closed");
        assert!(
            matches!(err, BundleError::Invalid(ref checks) if checks.iter().any(|c| !c.ok && c.item.contains("River/Reach/RS"))),
            "{err}"
        );

        // Wrong river name in Reach Boundaries.
        let dir_river = TempDir::new("bad-river");
        let x = execution_text(RELEASE, "SIBLING_500YR", 2, "OtherRiver", TWO_XS);
        let hdf = write_case(&dir_river, "TARGET_100YR", &x, false, "");
        let err = Bundle::open_with_options(&hdf, None, opts)
            .err()
            .expect("mismatched river name must fail closed");
        assert!(
            matches!(err, BundleError::Invalid(ref checks) if checks.iter().any(|c| !c.ok && c.item.contains("River/Reach/RS"))),
            "{err}"
        );

        // Extra cross section in sidecar.
        let dir_count = TempDir::new("bad-count");
        let three_xs = "\
NODE   1Main            1000                                   0\r\n\
NODE   1Main            750                                    0\r\n\
NODE   1Main            500                                    0\r\n";
        let x = execution_text(RELEASE, "SIBLING_500YR", 3, "SynthRiver", three_xs);
        let hdf = write_case(&dir_count, "TARGET_100YR", &x, false, "");
        assert!(Bundle::open_with_options(&hdf, None, opts).is_err());
    }

    #[test]
    fn refuses_flow_dependent_ungaged_node_7() {
        let dir = TempDir::new("node7");
        let with_node7 = "\
NODE   1Main            1000                                   0\r\n\
NODE   7Main            750                                    0\r\n";
        let x = execution_text(RELEASE, "SIBLING_500YR", 2, "SynthRiver", with_node7);
        let hdf = write_case(&dir, "TARGET_100YR", &x, false, "");
        let err = Bundle::open_with_options(
            &hdf,
            None,
            OpenOptions {
                allow_sibling_execution_sidecar: true,
            },
        )
        .err()
        .expect("ungaged NODE 7 must fail closed");
        assert!(
            matches!(err, BundleError::Invalid(ref checks) if checks.iter().any(|c| !c.ok && c.item.contains("NODE 7"))),
            "{err}"
        );
    }

    #[test]
    fn refuses_rule_gate_opening_mismatch_and_admits_matching_timeseries_gate() {
        let opts = OpenOptions {
            allow_sibling_execution_sidecar: true,
        };
        let ts_gate_b = "Number of Gate Groups and Internal Boundaries with Gates\r\n\
                         \x20      1       2       1       0\r\n\
                         Time Series of Gate Opening Data for:SynthRiver      Main            750\r\n\
                         \x20      2       1       T       F       F\r\n\
                         Gate:Gate #1\r\n\
                         \x20      2\r\n\
                         \x20      0      10       2      10\r\n";
        let nodes_with_gate = |opening: &str| {
            format!(
                "NODE   1Main            1000                                   0\r\n\
                 NODE   5Main            750                                    0\r\n\
                 Section - Gate Opening Data\r\n\
                 {:>8}{:>8}\r\n\
                 NODE   1Main            500                                    0\r\n",
                2, opening
            )
        };

        // Matching opening height (10 == HDF Height 10) with time-series gate control passes.
        let dir_ok = TempDir::new("gate-ok");
        let x_ok = execution_text(
            RELEASE,
            "SIBLING_500YR",
            3,
            "SynthRiver",
            &nodes_with_gate("10"),
        );
        let hdf_ok = write_case(&dir_ok, "TARGET_100YR", &x_ok, true, ts_gate_b);
        assert!(Bundle::open_with_options(&hdf_ok, None, opts).is_ok());

        // Rule Gate Data initial opening (4 != HDF Height 10) fails closed.
        let dir_bad = TempDir::new("gate-rule-x");
        let x_bad = execution_text(
            RELEASE,
            "SIBLING_500YR",
            3,
            "SynthRiver",
            &nodes_with_gate("4"),
        );
        let hdf_bad = write_case(&dir_bad, "TARGET_100YR", &x_bad, true, ts_gate_b);
        let err = Bundle::open_with_options(&hdf_bad, None, opts)
            .err()
            .expect("rule-gate opening mismatch in .x must fail closed");
        assert!(
            matches!(err, BundleError::Invalid(ref checks) if checks.iter().any(|c| !c.ok && c.item.contains("rule-gate"))),
            "{err}"
        );

        // Non-time-series (Rule Gate) control in target .b## also fails closed.
        let dir_rule_b = TempDir::new("gate-rule-b");
        let rule_gate_b = "Number of Gate Groups and Internal Boundaries with Gates\r\n\
                           \x20      1       0       1       1\r\n";
        let hdf_rule_b = write_case(&dir_rule_b, "TARGET_100YR", &x_ok, true, rule_gate_b);
        let err = Bundle::open_with_options(&hdf_rule_b, None, opts)
            .err()
            .expect("rule-gate control in .b must fail closed");
        assert!(
            matches!(err, BundleError::Invalid(ref checks) if checks.iter().any(|c| !c.ok && c.item.contains("rule-gate"))),
            "{err}"
        );
    }
}
