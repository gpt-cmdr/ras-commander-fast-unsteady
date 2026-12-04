//! Section state in native Windows HEC-RAS 7.0.2 restart files.

use crate::{Bundle, hdf::Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const FORMAT_MARKER: &[u8; 9] = b"21May2021";
const SECTION_COUNT: usize = 361;
const SECTION_START: usize = SECTION_COUNT + 8;
const SECTION_BYTES: usize = 70;

const CROSSING_COUNT: usize = 36;
const CROSSING_BYTES: usize = 84;

pub struct RestartState {
    pub stage: Vec<f64>,
    pub flow: Vec<f32>,
    /// Saved stage pairs keyed by the one-based schematic node.
    pub crossing_stages: BTreeMap<usize, [f32; 2]>,
}

/// Resolve the restart named in the plan's initial conditions beside its other input files.
pub fn input_path(b: &Bundle, attrs: &BTreeMap<String, Value>) -> Result<PathBuf, String> {
    let name = attrs
        .get("Restart Filename")
        .and_then(Value::as_text)
        .filter(|name| !name.is_empty())
        .ok_or("Restart File mode requires a Restart Filename")?;
    if name.contains(['/', '\\', ':']) || matches!(name, "." | "..") {
        return Err(format!(
            "restart file {name:?} must be staged beside the plan bundle"
        ));
    }
    let path = b.summary.hdf.with_file_name(name);
    if !path.is_file() {
        return Err(format!("missing restart file: {}", path.display()));
    }
    Ok(path)
}

/// Read the saved accepted stage and discharge in geometry order.
pub fn read(path: &Path, release: &str, sections: &[[String; 4]]) -> Result<RestartState, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode(&bytes, release, sections).map_err(|e| format!("{}: {e}", path.display()))
}

fn text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes)
        .unwrap_or("")
        .trim_end_matches([' ', '\0'])
}

fn decode(bytes: &[u8], release: &str, sections: &[[String; 4]]) -> Result<RestartState, String> {
    if bytes.get(..64).map(text) != Some(release)
        || !release.starts_with("HEC-RAS 7.0.2 ")
        || bytes.get(64..73) != Some(FORMAT_MARKER)
    {
        return Err(format!(
            "restart header does not match the {release} Windows format"
        ));
    }
    let header = bytes
        .get(SECTION_COUNT..SECTION_START)
        .ok_or("truncated restart section header")?;
    let count = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
    if count != sections.len() || header[4..] != [0; 4] {
        return Err(format!(
            "restart section header gives {count} sections, expected {}",
            sections.len()
        ));
    }
    let size = count
        .checked_mul(SECTION_BYTES)
        .and_then(|size| size.checked_add(SECTION_START))
        .ok_or("restart section table is too large")?;
    // The section table is followed by the storage, crossing, and boundary state.
    let records = bytes
        .get(SECTION_START..size)
        .ok_or("truncated restart section table")?;
    let trailer = bytes
        .get(size..)
        .filter(|trailer| trailer.len() >= 101)
        .ok_or("truncated restart trailer")?;

    let mut stage = Vec::with_capacity(count);
    let mut flow = Vec::with_capacity(count);
    for (record, [river, reach, station, _]) in
        records.as_chunks::<SECTION_BYTES>().0.iter().zip(sections)
    {
        let saved_station = text(&record[20..28]);
        let saved_river = text(&record[28..44]);
        let saved_reach = text(&record[45..61]);
        if (saved_river, saved_reach, saved_station) != (river, reach, station) {
            return Err(format!(
                "restart section identity {saved_river:?}/{saved_reach:?}/{saved_station:?} \
                 differs from geometry {river:?}/{reach:?}/{station:?}"
            ));
        }

        let z = f64::from_le_bytes(record[..8].try_into().unwrap());
        let q = f32::from_le_bytes(record[8..12].try_into().unwrap());
        if !(z as f32).is_finite() || !q.is_finite() {
            return Err(format!(
                "non-finite restart state at {river}/{reach}/{station}"
            ));
        }
        stage.push(z);
        flow.push(q);
    }
    let crossing_stages = crossing_stages(trailer)?;
    Ok(RestartState {
        stage,
        flow,
        crossing_stages,
    })
}

fn crossing_stages(trailer: &[u8]) -> Result<BTreeMap<usize, [f32; 2]>, String> {
    let records_start = CROSSING_COUNT + 4;
    let count = u32::from_le_bytes(trailer[CROSSING_COUNT..records_start].try_into().unwrap());
    let size = (count as usize)
        .checked_mul(CROSSING_BYTES)
        .and_then(|size| size.checked_add(records_start))
        .ok_or("restart crossing table is too large")?;
    let records = trailer
        .get(records_start..size)
        .ok_or("truncated restart crossing table")?;
    let mut stages = BTreeMap::new();
    for row in records.as_chunks::<CROSSING_BYTES>().0 {
        let stage = [
            f32::from_le_bytes(row[..4].try_into().unwrap()),
            f32::from_le_bytes(row[4..8].try_into().unwrap()),
        ];
        let kind = u32::from_le_bytes(row[24..28].try_into().unwrap());
        let node = u32::from_le_bytes(row[28..32].try_into().unwrap()) as usize;
        if kind != 3 || node == 0 || stage.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "unsupported restart crossing record at schematic node {node}"
            ));
        }
        if stages.insert(node, stage).is_some() {
            return Err(format!(
                "duplicate restart crossing at schematic node {node}"
            ));
        }
    }
    Ok(stages)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_current_state_and_validates_geometry() {
        let release = "HEC-RAS 7.0.2 October 2026";
        let mut bytes = vec![0; SECTION_START + SECTION_BYTES + 101];
        bytes[..64].fill(b' ');
        bytes[..release.len()].copy_from_slice(release.as_bytes());
        bytes[64..73].copy_from_slice(FORMAT_MARKER);
        bytes[SECTION_COUNT..SECTION_COUNT + 4].copy_from_slice(&1u32.to_le_bytes());

        let record = &mut bytes[SECTION_START..][..SECTION_BYTES];
        let stage = 12.000_000_004_f64;
        record[..8].copy_from_slice(&stage.to_le_bytes());
        record[8..12].copy_from_slice(&201.25_f32.to_le_bytes());
        record[12..16].copy_from_slice(&11.0_f32.to_le_bytes());
        record[16..20].copy_from_slice(&200.0_f32.to_le_bytes());
        record[20..].fill(b' ');
        record[20..23].copy_from_slice(b"21*");
        record[28..33].copy_from_slice(b"River");
        record[45..61].copy_from_slice(b"Sixteen char rch");

        let sections = [["River", "Sixteen char rch", "21*", ""].map(str::to_owned)];
        let state = decode(&bytes, release, &sections).unwrap();
        assert_eq!(state.stage, [stage]);
        assert_eq!(state.flow, [201.25]);
        assert!(
            decode(
                &bytes[..SECTION_START + SECTION_BYTES - 1],
                release,
                &sections
            )
            .is_err()
        );

        bytes[20 + SECTION_START] = b'3';
        assert!(decode(&bytes, release, &sections).is_err());
    }
}
