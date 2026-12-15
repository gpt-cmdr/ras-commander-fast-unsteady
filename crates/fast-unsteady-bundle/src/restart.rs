//! Section state in native Windows HEC-RAS 7.0.2 restart files.

use crate::restart_write::{Timing, write_timing};
use crate::{Bundle, hdf::Value};
use std::collections::BTreeMap;
use std::mem::size_of;
use std::ops::Range;
use std::path::{Path, PathBuf};

const FORMAT_MARKER: &[u8; 9] = b"21May2021";
const SECTION_COUNT: usize = 361;
const SECTION_START: usize = SECTION_COUNT + 8;
const SECTION_BYTES: usize = 70;

const CROSSING_COUNT: usize = 36;
const CROSSING_BYTES: usize = 84;
const RELEASE_DW: &str = "HEC-RAS 7.0.2 October 2026";
const DW_MIN_PREFIX: usize = 1465;
const DW_DIMENSION_BYTES: usize = 3 * size_of::<u32>();
const DW_SECTION_SEPARATOR: usize = size_of::<u32>();
const DW_FOOTER_BYTES: usize = 17;
const DW_ELAPSED: usize = 281;
const DW_CLOCK: usize = DW_ELAPSED + 4;
const DW_COUNTER: usize = DW_ELAPSED + 24;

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

/// State saved in the observed Windows 7.0.2 single-mesh DW restart.
#[derive(Debug)]
pub struct DwRestart {
    pub stage: Vec<f64>,
    pub face_velocity: Vec<f64>,
}

/// Read and validate the standalone DW checkpoint for a plan that starts at `plan_start`
/// (the bundle's `Simulation Start Time` text, for example `02Apr2019 00:20:00`).
///
/// A checkpoint is only the saved state at one clock time. The plan must start there, so a
/// name or recorded clock time that disagrees with the plan start refuses instead of replaying
/// the state at the wrong time.
pub fn read_dw(
    path: &Path,
    release: &str,
    dimensions: [usize; 3],
    plan_start: &str,
) -> Result<DwRestart, String> {
    let (token, clock_hours) = plan_clock(plan_start)?;
    if let Some(named) = name_clock_token(path)
        && named != token
    {
        return Err(format!(
            "{}: restart file name carries {named} but the plan starts at {token}",
            path.display()
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_dw(&bytes, release, dimensions, clock_hours)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// The plan start as the `DDMMMYYYY HHMM` token a native checkpoint name carries, and as hours of
/// the day.
fn plan_clock(plan_start: &str) -> Result<(String, f64), String> {
    let text = plan_start.trim();
    let (date, time) = text
        .split_once(' ')
        .ok_or_else(|| format!("plan start {text:?} has no time of day"))?;
    let mut parts = time.trim().split(':');
    let mut field = |what: &str| -> Result<u32, String> {
        parts
            .next()
            .and_then(|part| part.parse::<u32>().ok())
            .ok_or_else(|| format!("plan start {text:?} has no {what}"))
    };
    let (hour, minute, second) = (field("hour")?, field("minute")?, field("second")?);
    if date.len() != 9 || hour > 23 || minute > 59 || second > 59 {
        return Err(format!("plan start {text:?} is not a valid date and time"));
    }
    Ok((
        format!("{} {hour:02}{minute:02}", date.to_ascii_uppercase()),
        f64::from(hour) + f64::from(minute) / 60.0 + f64::from(second) / 3600.0,
    ))
}

/// The `DDMMMYYYY HHMM` token that ends a native checkpoint's file stem, when it has one. A
/// renamed file carries none and is checked against the recorded clock time alone.
fn name_clock_token(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?;
    let token = stem.get(stem.len().checked_sub(14)?..)?;
    let b = token.as_bytes();
    let shape = b[..2].iter().all(u8::is_ascii_digit)
        && b[2..5].iter().all(u8::is_ascii_alphabetic)
        && b[5..9].iter().all(u8::is_ascii_digit)
        && b[9] == b' '
        && b[10..].iter().all(u8::is_ascii_digit);
    shape.then(|| token.to_ascii_uppercase())
}

fn decode_dw(
    bytes: &[u8],
    release: &str,
    dimensions: [usize; 3],
    plan_clock_hours: f64,
) -> Result<DwRestart, String> {
    let (stages, velocities) = dw_layout(bytes, release, dimensions, plan_clock_hours)?;
    let state = |range: Range<usize>| {
        bytes[range]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| f64::from_le_bytes(*word))
    };
    let stage: Vec<_> = state(stages).collect();
    let face_velocity: Vec<_> = state(velocities).collect();
    check_dw_state(stage.iter().chain(&face_velocity))?;
    Ok(DwRestart {
        stage,
        face_velocity,
    })
}

fn dw_layout(
    bytes: &[u8],
    release: &str,
    dimensions: [usize; 3],
    plan_clock_hours: f64,
) -> Result<(Range<usize>, Range<usize>), String> {
    if release != RELEASE_DW
        || bytes.get(..64).map(text) != Some(release)
        || bytes.get(64..73) != Some(FORMAT_MARKER)
        || bytes.get(SECTION_COUNT..SECTION_START) != Some(&[2, 0, 0, 0, 0, 0, 0, 0])
    {
        return Err("unsupported Windows 7.0.2 DW restart header".into());
    }
    let elapsed = bytes
        .get(DW_ELAPSED..DW_ELAPSED + 4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()));
    let (Some(elapsed), Some(clock), Some(counter)) = (
        elapsed,
        dw_word(bytes, DW_CLOCK),
        dw_word(bytes, DW_COUNTER),
    ) else {
        return Err("truncated DW restart clock record".into());
    };
    if !(0.0..24.0).contains(&clock)
        || !(counter.is_finite() && counter >= 0.0)
        || !elapsed.is_finite()
        || (f64::from(elapsed) - counter).abs() > 1e-6 * counter.max(1.0)
    {
        return Err("unsupported DW restart clock record".into());
    }
    let gap = (clock - plan_clock_hours).abs();
    if gap.min(24.0 - gap) > 1.0 / 3600.0 {
        return Err(format!(
            "DW restart was saved at clock hour {clock:.6} but the plan starts at hour \
             {plan_clock_hours:.6}"
        ));
    }
    for (i, station) in ["100", "0"].into_iter().enumerate() {
        let start = SECTION_START + i * SECTION_BYTES;
        let row = bytes
            .get(start..start + SECTION_BYTES)
            .ok_or("truncated DW restart placeholder sections")?;
        if text(&row[20..28]) != station
            || text(&row[28..44]) != "Fake River"
            || text(&row[45..61]) != "Fake Reach"
        {
            return Err("DW restart section identity differs from the placeholder reach".into());
        }
    }
    let footer = bytes.get(bytes.len().saturating_sub(DW_FOOTER_BYTES)..);
    if footer.is_none_or(|tail| {
        tail.len() != DW_FOOTER_BYTES || tail[..16] != [0; 16] || tail[16] != 0x44
    }) {
        return Err("unsupported DW restart state footer".into());
    }
    // The prefix can contain additional records. Locate the mesh state from the end,
    // where its two arrays have known lengths, and verify its delimiter and dimensions.
    let [cells, _, faces] = dimensions;
    let state_bytes = cells
        .checked_add(faces)
        .and_then(|values| values.checked_mul(size_of::<f64>()))
        .and_then(|size| {
            size.checked_add(DW_DIMENSION_BYTES + DW_SECTION_SEPARATOR + DW_FOOTER_BYTES)
        })
        .ok_or("DW restart state size overflow")?;
    let mesh_start = bytes
        .len()
        .checked_sub(state_bytes)
        .filter(|&start| start >= DW_MIN_PREFIX)
        .ok_or("truncated DW restart mesh dimensions")?;
    let stage_start = mesh_start + DW_DIMENSION_BYTES;
    if bytes[mesh_start - 4..mesh_start] != [0xff; 4] {
        return Err("unsupported DW restart mesh delimiter".into());
    }
    let header = &bytes[mesh_start..stage_start];
    let recorded = header
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_le_bytes(*v) as usize);
    if !recorded.eq(dimensions) {
        return Err("DW restart cell, face point, or face count differs from the bundle".into());
    }
    let stage_end = stage_start + cells * size_of::<f64>();
    let face_start = stage_end + DW_SECTION_SEPARATOR;
    let face_end = bytes.len() - DW_FOOTER_BYTES;
    if bytes[stage_end..face_start] != [0; DW_SECTION_SEPARATOR] {
        return Err("unsupported DW restart state separator".into());
    }
    Ok((stage_start..stage_end, face_start..face_end))
}

fn dw_word(bytes: &[u8], at: usize) -> Option<f64> {
    bytes
        .get(at..at + 8)
        .map(|word| f64::from_le_bytes(word.try_into().unwrap()))
}

fn check_dw_state<'a>(mut state: impl Iterator<Item = &'a f64>) -> Result<(), String> {
    if state.any(|&value| !(value as f32).is_finite()) {
        return Err("non-finite DW restart state".into());
    }
    Ok(())
}

/// Verify the opaque template before attempting a simulation that requests a checkpoint.
pub fn validate_dw_template(
    template: &[u8],
    release: &str,
    dimensions: [usize; 3],
) -> Result<(), String> {
    let clock = dw_word(template, DW_CLOCK).ok_or("truncated DW restart template clock")?;
    dw_layout(template, release, dimensions, clock).map(|_| ())
}

/// Write a checkpoint using the opaque format fields of a retained native checkpoint for the
/// same mesh and release. Only the observed clock and hydraulic-state records are replaced.
pub fn encode_dw(
    template: &[u8],
    release: &str,
    dimensions: [usize; 3],
    timing: &Timing,
    state: &DwRestart,
) -> Result<Vec<u8>, String> {
    let template_clock =
        dw_word(template, DW_CLOCK).ok_or("truncated DW restart template clock")?;
    let (stages, velocities) = dw_layout(template, release, dimensions, template_clock)?;
    if state.stage.len() != dimensions[0] || state.face_velocity.len() != dimensions[2] {
        return Err("DW checkpoint dimensions differ from the template".into());
    }
    check_dw_state(state.stage.iter().chain(&state.face_velocity))?;
    if !timing.elapsed_hours.is_finite()
        || timing.elapsed_hours < 0.0
        || !timing.following_hours.is_finite()
        || timing.following_hours < timing.elapsed_hours
        || !(0.0..24.0).contains(&timing.clock_hours)
    {
        return Err("invalid DW checkpoint clock".into());
    }
    let mut bytes = template.to_vec();
    write_timing(&mut bytes, timing);
    for (range, values) in [(stages, &state.stage), (velocities, &state.face_velocity)] {
        for (slot, value) in bytes[range].as_chunks_mut::<8>().0.iter_mut().zip(values) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dw_restart_requires_the_named_file() {
        let directory =
            std::env::temp_dir().join(format!("fu-no-dw-restart-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let error = read_dw(
            &directory.join("missing.rst"),
            RELEASE_DW,
            [1, 2, 1],
            "02APR2019 00:20:00",
        )
        .unwrap_err();
        std::fs::remove_dir(directory).unwrap();
        assert!(error.contains("missing.rst"), "{error}");
    }

    #[test]
    fn dw_restart_loads_elevations_and_validates_mesh_and_velocity() {
        let release = "HEC-RAS 7.0.2 October 2026";
        let dimensions = [1, 2, 1];
        let mut bytes = vec![0; 1514];
        bytes[..64].fill(b' ');
        bytes[..release.len()].copy_from_slice(release.as_bytes());
        bytes[64..73].copy_from_slice(FORMAT_MARKER);
        bytes[SECTION_COUNT] = 2;
        for (i, station) in [b"100".as_slice(), b"0".as_slice()].into_iter().enumerate() {
            let start = SECTION_START + i * SECTION_BYTES;
            let row = &mut bytes[start..start + SECTION_BYTES];
            row[20..].fill(b' ');
            row[20..20 + station.len()].copy_from_slice(station);
            row[28..38].copy_from_slice(b"Fake River");
            row[45..55].copy_from_slice(b"Fake Reach");
        }
        bytes[1461..1465].fill(0xff);
        for (word, n) in bytes[1465..1477]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(dimensions)
        {
            word.copy_from_slice(&(n as u32).to_le_bytes());
        }
        bytes[1477..1485].copy_from_slice(&11.75_f64.to_le_bytes());
        bytes[1489..1497].copy_from_slice(&(-1.25_f64).to_le_bytes());
        bytes[1513] = 0x44;
        // Saved at 00:20 after 20 minutes: elapsed hours, clock hour and the elapsed counter.
        let twenty_minutes = 20.0_f64 / 60.0;
        bytes[281..285].copy_from_slice(&(twenty_minutes as f32).to_le_bytes());
        bytes[285..293].copy_from_slice(&twenty_minutes.to_le_bytes());
        bytes[305..313].copy_from_slice(&twenty_minutes.to_le_bytes());

        let state = decode_dw(&bytes, release, dimensions, twenty_minutes).unwrap();
        assert_eq!(state.stage, [11.75]);
        assert_eq!(state.face_velocity, [-1.25]);
        let resaved = encode_dw(
            &bytes,
            release,
            dimensions,
            &Timing {
                elapsed_hours: 0.5,
                following_hours: 0.5 + 10.0 / 3600.0,
                clock_hours: 0.5,
                date: [2019, 4, 2],
            },
            &DwRestart {
                stage: vec![15.0],
                face_velocity: vec![0.5],
            },
        )
        .unwrap();
        let resumed = decode_dw(&resaved, release, dimensions, 0.5).unwrap();
        assert_eq!(resumed.stage, [15.0]);
        assert_eq!(resumed.face_velocity, [0.5]);
        assert_eq!(
            &resaved[SECTION_START..DW_MIN_PREFIX],
            &bytes[SECTION_START..DW_MIN_PREFIX]
        );
        let mut expanded = bytes.clone();
        expanded.splice(DW_MIN_PREFIX - 4..DW_MIN_PREFIX - 4, [0; 20]);
        let expanded_state = decode_dw(&expanded, release, dimensions, twenty_minutes).unwrap();
        assert_eq!(expanded_state.stage, state.stage);
        assert_eq!(expanded_state.face_velocity, state.face_velocity);
        assert!(
            decode_dw(&bytes, release, [1, 3, 1], twenty_minutes)
                .unwrap_err()
                .contains("count")
        );
        assert!(
            decode_dw(&bytes[..1513], release, dimensions, twenty_minutes)
                .unwrap_err()
                .contains("footer")
        );
        // A plan that starts ten minutes before or thirty minutes after the checkpoint refuses.
        for hours in [10.0 / 60.0, 0.5, 12.0] {
            assert!(
                decode_dw(&bytes, release, dimensions, hours)
                    .unwrap_err()
                    .contains("saved at clock hour"),
                "start hour {hours}"
            );
        }
        // The clock compares across midnight.
        let mut near_midnight = bytes.clone();
        near_midnight[285..293].copy_from_slice(&(24.0_f64 - 1.0e-6).to_le_bytes());
        assert!(decode_dw(&near_midnight, release, dimensions, 0.0).is_ok());
        // A clock record outside the observed layout refuses.
        let mut garbled = bytes.clone();
        garbled[285..293].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(
            decode_dw(&garbled, release, dimensions, twenty_minutes)
                .unwrap_err()
                .contains("clock record")
        );
        garbled[285..293].copy_from_slice(&twenty_minutes.to_le_bytes());
        garbled[305..313].copy_from_slice(&5.0_f64.to_le_bytes());
        assert!(
            decode_dw(&garbled, release, dimensions, twenty_minutes)
                .unwrap_err()
                .contains("clock record")
        );
        bytes[1489..1497].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(
            decode_dw(&bytes, release, dimensions, twenty_minutes)
                .unwrap_err()
                .contains("non-finite")
        );
    }

    #[test]
    fn plan_start_and_checkpoint_name_carry_the_same_clock_token() {
        let (token, hours) = plan_clock("02Apr2019 00:20:00").unwrap();
        assert_eq!(token, "02APR2019 0020");
        assert!((hours - 20.0 / 60.0).abs() < 1e-12);
        assert_eq!(
            plan_clock("03JAN1999 12:00:30").unwrap().0,
            "03JAN1999 1200"
        );
        assert!(plan_clock("02Apr2019").is_err());
        assert!(plan_clock("02Apr2019 24:00:00").is_err());
        assert!(plan_clock("2Apr2019 00:20:00").is_err());

        let named = |name: &str| name_clock_token(Path::new(name));
        assert_eq!(
            named("Chippewa_2D.p02.02APR2019 0020.rst").as_deref(),
            Some("02APR2019 0020")
        );
        assert_eq!(
            named("Chippewa_2D.p02.02Apr2019 0020.rst").as_deref(),
            Some("02APR2019 0020")
        );
        // A renamed checkpoint carries no token, so only the recorded clock identifies it.
        assert_eq!(named("restart-state.rst"), None);
        assert_eq!(named("a.rst"), None);
        assert_eq!(named("Chippewa_2D.p02.02APR2019_0020.rst"), None);
    }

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
