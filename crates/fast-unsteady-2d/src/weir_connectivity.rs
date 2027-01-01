//! Default weir face-point connectivity for SA/2D connections under the bundle's HEC-RAS rule set.
//!
//! HEC-RAS 7.0.2 writes `Geometry/Structures/Default Weir Connectivity` into the plan HDF in
//! addition to the `.x##` execution sidecar. HEC-RAS 6.6 does not write that HDF dataset; for
//! 6.6 and 6.7 bundles the headwater and tailwater `(face_point, station)` tables are taken
//! directly from `Section - Storage Area Connection Data` in the `.x##` execution sidecar.

use fast_unsteady_bundle::{Bundle, ruleset::RuleSet};
use std::collections::BTreeMap;

const DEFAULT_CONNECTIVITY: &str = "Geometry/Structures/Default Weir Connectivity";

/// Headwater and tailwater `(face_point, station)` pairs for one connection.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SideConnectivity {
    pub(crate) headwater: Vec<(usize, f32)>,
    pub(crate) tailwater: Vec<(usize, f32)>,
}

/// Default weir connectivity table for every connection in a bundle.
#[derive(Debug, Clone)]
pub(crate) enum WeirConnectivityTable {
    /// HEC-RAS 7.0.x: `Geometry/Structures/Default Weir Connectivity` in the plan HDF.
    Hdf {
        ids: Vec<f64>,
        tags: Vec<Vec<String>>,
        stations: Vec<f32>,
    },
    /// HEC-RAS 6.6: `Section - Storage Area Connection Data` in the `.x##` execution sidecar,
    /// keyed by trimmed connection name.
    ExecutionSidecar(BTreeMap<String, SideConnectivity>),
}

impl WeirConnectivityTable {
    /// Read the connection face-point/station map from where the release that wrote the bundle puts it.
    pub(crate) fn read(bundle: &Bundle) -> Result<Self, String> {
        match bundle.summary.written_by {
            RuleSet::Hecras70 => Self::read_hdf(bundle),
            RuleSet::Hecras66 => Self::read_execution_sidecar(bundle),
        }
    }

    fn read_hdf(bundle: &Bundle) -> Result<Self, String> {
        let h = &bundle.h5;
        if !h.exists(DEFAULT_CONNECTIVITY)? {
            return Err(format!(
                "{DEFAULT_CONNECTIVITY}: requires the geometry-completed face-point map"
            ));
        }
        Ok(Self::Hdf {
            ids: h.compound_number(DEFAULT_CONNECTIVITY, "SID")?,
            tags: h.compound_strings(DEFAULT_CONNECTIVITY, &["HW/TW", "RS/FP"])?,
            stations: h.compound_f32(DEFAULT_CONNECTIVITY, "Station")?,
        })
    }

    fn read_execution_sidecar(bundle: &Bundle) -> Result<Self, String> {
        let path = &bundle.summary.execution_sidecar.path;
        let bytes = std::fs::read(path)
            .map_err(|e| format!("{}: could not read execution sidecar: {e}", path.display()))?;
        let text = String::from_utf8_lossy(&bytes);
        parse_execution_sidecar(&text)
            .map(Self::ExecutionSidecar)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Ordered `(face_point, station)` rows for one side (`"HW"` or `"TW"`) of a connection.
    pub(crate) fn side(
        &self,
        structure_id: usize,
        connection_name: &str,
        tag: &str,
    ) -> Result<Vec<(usize, f32)>, String> {
        match self {
            Self::Hdf {
                ids,
                tags,
                stations,
            } => tags
                .iter()
                .zip(ids)
                .zip(stations)
                .filter(|&((row, &sid), _)| sid == structure_id as f64 && row[0] == tag)
                .map(|((row, _), &station)| {
                    let point = row[1].parse::<usize>().map_err(|_| {
                        format!("{connection_name}: invalid {tag} face-point {}", row[1])
                    })?;
                    Ok((point, station))
                })
                .collect(),
            Self::ExecutionSidecar(map) => {
                let entry = map.get(connection_name.trim()).ok_or_else(|| {
                    format!(
                        "{connection_name}: missing connection in execution sidecar \
                         'Section - Storage Area Connection Data'"
                    )
                })?;
                Ok(match tag {
                    "HW" => entry.headwater.clone(),
                    "TW" => entry.tailwater.clone(),
                    other => {
                        return Err(format!(
                            "{connection_name}: unknown connectivity side {other:?}"
                        ));
                    }
                })
            }
        }
    }
}

/// Fixed-width 8-character Fortran field slice (`index` is 0-based).
fn field8(line: &str, index: usize) -> &str {
    let start = index * 8;
    if start >= line.len() {
        return "";
    }
    let end = (start + 8).min(line.len());
    line[start..end].trim()
}

fn parse_fortran_bool(raw: &str, context: &str) -> Result<bool, String> {
    match raw {
        "T" => Ok(true),
        "F" | "" => Ok(false),
        other => Err(format!(
            "{context}: expected Fortran logical T/F, got {other:?}"
        )),
    }
}

fn parse_fortran_i32(raw: &str, context: &str) -> Result<i32, String> {
    if raw.is_empty() {
        return Ok(0);
    }
    raw.parse::<i32>()
        .map_err(|e| format!("{context}: invalid integer {raw:?}: {e}"))
}

fn parse_fortran_usize(raw: &str, context: &str) -> Result<usize, String> {
    if raw.is_empty() {
        return Ok(0);
    }
    raw.parse::<usize>()
        .map_err(|e| format!("{context}: invalid unsigned integer {raw:?}: {e}"))
}

fn parse_fortran_f32(raw: &str, context: &str) -> Result<f32, String> {
    raw.parse::<f32>()
        .map_err(|e| format!("{context}: invalid float {raw:?}: {e}"))
}

/// Read `count` `(face_point, station)` pairs formatted as `5(I8, F8.0)` across `ceil(count / 5)`
/// lines of fixed 8-character Fortran fields.
fn read_fp_station_pairs(
    lines: &[&str],
    cursor: &mut usize,
    count: usize,
    context: &str,
) -> Result<Vec<(usize, f32)>, String> {
    let mut pairs = Vec::with_capacity(count);
    while pairs.len() < count {
        let line = *lines
            .get(*cursor)
            .ok_or_else(|| format!("{context}: unexpected end of file reading face-point pairs"))?;
        *cursor += 1;
        let on_line = (count - pairs.len()).min(5);
        for slot in 0..on_line {
            let fp = parse_fortran_usize(field8(line, slot * 2), context)?;
            let station = parse_fortran_f32(field8(line, slot * 2 + 1), context)?;
            pairs.push((fp, station));
        }
    }
    Ok(pairs)
}

/// Parse the weir records inside `Section - Storage Area Connection Data` of a `.x##`
/// execution sidecar, in the fixed-width record layout HEC-RAS 6.6 writes.
pub(crate) fn parse_execution_sidecar(
    text: &str,
) -> Result<BTreeMap<String, SideConnectivity>, String> {
    let lines: Vec<&str> = text.lines().collect();
    let Some(section_start) = lines
        .iter()
        .position(|line| line.trim() == "Section - Storage Area Connection Data")
    else {
        return Ok(BTreeMap::new());
    };

    let mut result = BTreeMap::new();
    let mut reads = Vec::new();
    let mut i = section_start + 1;
    while i < lines.len() {
        let line = lines[i];
        if let Some(rest) = line.strip_prefix("Section - ") {
            // Sub-sections belonging to a connection record (gates, culverts, bridges, etc.)
            // appear between consecutive `Conn` records; stop at the next top-level section.
            if matches!(
                rest.trim(),
                "Pump Station Data" | "River Reach Data" | "Inline Structure Data"
            ) {
                break;
            }
            i += 1;
            continue;
        }
        // The bridge's "Connectivity Stationing Maps" is not another Conn header.
        if !line.starts_with("Conn") || line.starts_with("Connectivity ") {
            i += 1;
            continue;
        }
        // Resume at the next header even if a bad count led the reader into the
        // next record. A single bad record keeps its original refusal.
        let header = i;
        let read = (|| {
            let name = line
                .get(64..)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("line {}: Conn header missing connection name", i + 1))?
                .to_owned();
            let kind = line.get(4..8).unwrap_or_default().trim();
            let kind = kind
                .parse::<i32>()
                .map_err(|_| format!("{name}: invalid Conn type {kind:?} on line {}", i + 1))?;
            i += 1;
            match kind {
                // bridge::read_centerline reads the mode-32 lists. Keep scanning through
                // the bridge's nested XS roughness sections until the next record.
                32 => return Ok(()),
                6 => {}
                other => return Err(format!("{name}: unsupported Conn type {other}")),
            }

            // Line +1: weir header (10 fixed 8-char fields, plus an optional 2nd line when field 7 is T).
            let wer_line = *lines
                .get(i)
                .ok_or_else(|| format!("{name}: missing weir header line"))?;
            i += 1;
            if parse_fortran_bool(field8(wer_line, 6), &format!("{name} weir header"))? {
                if i >= lines.len() {
                    return Err(format!("{name}: missing extended weir header line"));
                }
                i += 1;
            }

            // Line +2: 20 fixed 8-char fields (first connection flags record).
            let line2 = *lines
                .get(i)
                .ok_or_else(|| format!("{name}: missing connection flags line 1"))?;
            i += 1;
            let has_first_prof = parse_fortran_bool(field8(line2, 7), &format!("{name} line 2"))?;
            if has_first_prof {
                return Err(format!(
                    "{name}: unsupported optional first-profile block before connectivity in .x sidecar"
                ));
            }
            let is_us_sa_or_2d = parse_fortran_bool(field8(line2, 18), &format!("{name} line 2"))?;
            let us_sa_index = parse_fortran_i32(field8(line2, 19), &format!("{name} line 2"))?;

            // Line +3: 13 fixed 8-char fields (second connection flags record).
            let line3 = *lines
                .get(i)
                .ok_or_else(|| format!("{name}: missing connection flags line 2"))?;
            i += 1;
            let is_ds_sa_or_2d = parse_fortran_bool(field8(line3, 0), &format!("{name} line 3"))?;
            let ds_sa_index = parse_fortran_i32(field8(line3, 1), &format!("{name} line 3"))?;
            let override_hw = parse_fortran_usize(field8(line3, 7), &format!("{name} line 3"))?;
            let override_tw = parse_fortran_usize(field8(line3, 8), &format!("{name} line 3"))?;
            if override_hw != 0 || override_tw != 0 {
                return Err(format!(
                    "{name}: override connectivity tables ({override_hw}, {override_tw}) are unsupported"
                ));
            }
            let n_hw_fp = parse_fortran_usize(field8(line3, 10), &format!("{name} line 3"))?;
            let n_tw_fp = parse_fortran_usize(field8(line3, 11), &format!("{name} line 3"))?;
            let is_same_2d_area =
                is_us_sa_or_2d && is_ds_sa_or_2d && us_sa_index > 0 && us_sa_index == ds_sa_index;

            let headwater = read_fp_station_pairs(&lines, &mut i, n_hw_fp, &format!("{name} HW"))?;
            if is_same_2d_area && n_hw_fp > 1 {
                let skip = (n_hw_fp - 1).div_ceil(10);
                if i + skip > lines.len() {
                    return Err(format!("{name}: missing HW internal face table"));
                }
                i += skip;
            }
            let tailwater = read_fp_station_pairs(&lines, &mut i, n_tw_fp, &format!("{name} TW"))?;
            if is_same_2d_area && n_tw_fp > 1 {
                let skip = (n_tw_fp - 1).div_ceil(10);
                if i + skip > lines.len() {
                    return Err(format!("{name}: missing TW internal face table"));
                }
                i += skip;
            }
            result.insert(
                name,
                SideConnectivity {
                    headwater,
                    tailwater,
                },
            );
            Ok(())
        })();
        if read.is_err() {
            i = header + 1;
        }
        reads.push(read);
    }
    crate::same_mesh::collect_reads("connection records", reads.into_iter())?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::{SideConnectivity, parse_execution_sidecar};

    #[test]
    fn only_weirs_supply_connectivity_in_a_mixed_section() {
        let bridge = "\
Conn  32                                                        Crossing
       1
Mesh Connectivity - Faces, FacePoints, Cells US, Cells DS
Connectivity Stationing Maps - Face Stationing, XSUS Stationing
Section - XS Manning's/Roughness Data
Section - XS Manning's/Roughness Data
";
        let weir = "\
Conn   6                                                        Spill
       F     2.6     .98       F                       F       F       T       F
     2.6       2       T       4               F       0       F     .02       F       F       F       F                      10               F       T       1
       T       1       F       0       F       F       F       0       0       F       2       2       F
       7       0       9     100
       3
       7       0       9     100
       4
Section - Gate Data
";
        for (first, second) in [(bridge, weir), (weir, bridge)] {
            let text = format!(
                "Section - Storage Area Connection Data\n{first}{second}Section - Pump Station Data\nConn  99"
            );
            let map = parse_execution_sidecar(&text).unwrap();
            assert_eq!(map.len(), 1);
            assert_eq!(map["Spill"].headwater, [(7, 0.0), (9, 100.0)]);
            assert_eq!(map["Spill"].tailwater, map["Spill"].headwater);
            let unknown = text.replace("Conn   6", "Conn  17");
            assert_eq!(
                parse_execution_sidecar(&unknown).unwrap_err(),
                "Spill: unsupported Conn type 17"
            );
            let malformed = text.replace("Conn  32", "Conn  XX");
            assert!(
                parse_execution_sidecar(&malformed)
                    .unwrap_err()
                    .contains("Crossing: invalid Conn type")
            );
        }
    }

    #[test]
    fn reports_each_bad_record_even_after_a_truncated_one() {
        let text = format!(
            "Section - Storage Area Connection Data\n{:<64}Upper\n{:<64}Lower\n",
            "Conn   6", "Conn  17"
        );
        let why = parse_execution_sidecar(&text).unwrap_err();
        assert!(why.contains("2 of 2 connection records"), "{why}");
        assert!(why.contains("Upper") && why.contains("Lower"), "{why}");
    }

    #[test]
    fn parses_two_mesh_connection_from_66_execution_sidecar() {
        // Excerpt from HEC-RAS 6.6 BaldEagleDamBrk.x11 (p18, 2D-to-2D Dam connection).
        let x11 = "\
HEC-RAS 6.6 September 2024
Section - Storage Area Connection Data
Conn   6                                                        Dam             
       T    3.82     .98       F              20       F       F       F       F
    3.82       6       T       4               T       1       F     .02       F       F       F       F                      25               F       T       2
       T       1       F       0       F       F       F       0       0       F      12      13       F
    1217   -8.31       3  514.34      10 1183.68      13  1928.4      15  2468.9
      17 3304.97      29 4084.11      43 4797.01      61 5504.55      80 6212.07
     103 6919.59    1218 7615.54
    3934       0    3731 1838.43    3732 1953.76    3755 2719.66    3756 3223.86
    3757 3614.88    3758 3796.93    3775 4423.51    3787  4689.2    3796 5472.04
    3804 6179.87    3810  6887.2    3935  7513.3
       0     683    2250     683    2250     657    2850     657    2850     683
    7440     683
 3.4E+38
Section - Gate Data
Gate #1               15       7   592.4      .8       F       2       F
Section - Pump Station Data
Section - River Reach Data
";
        let map = parse_execution_sidecar(x11).unwrap();
        assert_eq!(map.len(), 1);
        let dam = &map["Dam"];
        // Exact match with 7.0.2 Geometry/Structures/Default Weir Connectivity for p18.
        assert_eq!(
            dam.headwater,
            vec![
                (1217, -8.31),
                (3, 514.34),
                (10, 1183.68),
                (13, 1928.4),
                (15, 2468.9),
                (17, 3304.97),
                (29, 4084.11),
                (43, 4797.01),
                (61, 5504.55),
                (80, 6212.07),
                (103, 6919.59),
                (1218, 7615.54),
            ]
        );
        assert_eq!(
            dam.tailwater,
            vec![
                (3934, 0.0),
                (3731, 1838.43),
                (3732, 1953.76),
                (3755, 2719.66),
                (3756, 3223.86),
                (3757, 3614.88),
                (3758, 3796.93),
                (3775, 4423.51),
                (3787, 4689.2),
                (3796, 5472.04),
                (3804, 6179.87),
                (3810, 6887.2),
                (3935, 7513.3),
            ]
        );
    }

    #[test]
    fn parses_pool_to_2d_connection_from_66_execution_sidecar() {
        // Excerpt from HEC-RAS 6.6 BaldEagleDamBrk.x12 (p19, SA-to-2D Dam connection).
        let x12 = "\
Section - Storage Area Connection Data
Conn   6                                                        Dam             
       T    3.82     .98       F              20       F       F       F       F
    3.82       6       T       4               T       1       F     .02       F       F       F       F                     100               F       T       2
       T       1       F       0       F       F       F       0       0       F       0      13       F
    4020       0    3815 1821.24    3816 2209.57    3817 2702.47    3818 2750.31
    3839 3597.69    3841 3779.74    3857 4406.32    3869 5100.81    3878 5632.14
    3888 5983.73    3886 6516.35    4021 7496.11
       0     683    2250     683    2250     657    2850     657    2850     683
    7423     683
 3.4E+38
Section - Pump Station Data
";
        let map = parse_execution_sidecar(x12).unwrap();
        let dam = &map["Dam"];
        assert!(dam.headwater.is_empty());
        assert_eq!(dam.tailwater.len(), 13);
        assert_eq!(dam.tailwater[0], (4020, 0.0));
        assert_eq!(dam.tailwater[12], (4021, 7496.11));
    }

    #[test]
    fn parses_adjacent_fixed_width_fields_and_skips_same_mesh_internal_faces() {
        // Same-mesh connection (BaldEagleDamBrk.x09 pattern): no whitespace between `19315` and
        // `-8.0E-02`, plus `n_hw_fp - 1` internal face IDs between HW and TW tables.
        let x09 = "\
Section - Storage Area Connection Data
Conn   6                                                        Sayers Dam      
       T     3.1     .98       F              20       F       F       F       F
     3.1       7       T       4               T       1       F     .02       F       F       F       F                      80               F       T       1
       T       1       F       0       F       F       F       0       0       F       3       3       T
   19315-8.0E-02   19316262.2394   19317504.0602
   17727   17729
   19315-8.0E-02   19316262.2394   19317504.0602
   17726   17728
Section - Pump Station Data
";
        let map = parse_execution_sidecar(x09).unwrap();
        let expected = vec![
            (19315, -0.08_f32),
            (19316, 262.2394_f32),
            (19317, 504.0602_f32),
        ];
        assert_eq!(
            map["Sayers Dam"],
            SideConnectivity {
                headwater: expected.clone(),
                tailwater: expected,
            }
        );
    }

    #[test]
    fn parses_multiple_connections_with_gate_subsections_between_them() {
        let x = "\
Section - Storage Area Connection Data
Conn   6                                                        First           
       T    3.82     .98       F              20       T       F       F       F
       0       0       0
    3.82       2       T       4               T       1       F     .02       F       F       F       F                      25               F       T       2
       T       1       F       0       F       F       F       0       0       F       2       2       F
      10     0.0      11   100.0
      20     0.0      21   100.0
Section - Gate Data
Gate #1               15       7   592.4      .8       F       2       F
Conn   6                                                        Second          
       T    3.82     .98       F              20       F       F       F       F
    3.82       2       T       4               F       0       F     .02       F       F       F       F                      25               F       T       3
       T       1       F       0       F       F       F       0       0       F       0       2       F
      30     5.0      31    55.0
Section - Pump Station Data
";
        let map = parse_execution_sidecar(x).unwrap();
        assert_eq!(map["First"].headwater, vec![(10, 0.0), (11, 100.0)]);
        assert_eq!(map["First"].tailwater, vec![(20, 0.0), (21, 100.0)]);
        assert!(map["Second"].headwater.is_empty());
        assert_eq!(map["Second"].tailwater, vec![(30, 5.0), (31, 55.0)]);
    }
}
