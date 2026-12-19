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
/// The release text of the only qualified DW restart form.
pub const RELEASE_DW: &str = "HEC-RAS 7.0.2 October 2026";
const DW_MIN_PREFIX: usize = 1465;
const DW_DIMENSION_BYTES: usize = 3 * size_of::<u32>();
const DW_SECTION_SEPARATOR: usize = size_of::<u32>();
const DW_FOOTER_BYTES: usize = 17;
const DW_ELAPSED: usize = 281;
const DW_CLOCK: usize = DW_ELAPSED + 4;
const DW_COUNTER: usize = DW_ELAPSED + 24;
const DW_FOLLOWING: usize = DW_ELAPSED + 32;

/// Start of the loss-state trailer of a DW restart for a plan with a curve-number infiltration
/// layer (observed in native 7.0.2 files): 20 zero bytes, an all-ones delimiter and the byte 3.
const CN_LEAD: [u8; 25] = {
    let mut lead = [0; 25];
    lead[20] = 0xff;
    lead[21] = 0xff;
    lead[22] = 0xff;
    lead[23] = 0xff;
    lead[24] = 3;
    lead
};
/// Values per physical cell in the first loss record (see [`CurveNumberRestart`]).
const CN_FIRST_FIELDS: usize = 5;
/// Values per physical cell in the second loss record (see [`CurveNumberRestart::surface`]).
const CN_SECOND_FIELDS: usize = 10;
const CN_DELIMITER: [u8; 4] = [0xff; 4];
const CN_END: [u8; 5] = [0, 0, 0, 0, 0x44];

/// The 52-word allocation table of a single-area DW restart: the 1D table sized for the
/// placeholder reach (3 nodes, 8 station points, 2 roughness segments, theta 1). Identical in
/// every retained native 7.0.2 DW file (fixed and Courant steps, with and without rain or a
/// curve-number layer, meshes of 433 and 295,111 cells).
const DW_TABLE: [u32; 52] = {
    let mut t = [0_u32; 52];
    t[0] = 3;
    t[1] = 13;
    t[2] = 1;
    t[3] = 13;
    t[4] = 208;
    t[5] = 22;
    let ones: [usize; 28] = [
        6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
        34, 36, 44, 45,
    ];
    let mut i = 0;
    while i < ones.len() {
        t[ones[i]] = 1;
        i += 1;
    }
    t[49] = 0x3f80_0000;
    t[50] = 0x3f80_0000;
    t
};
const DW_TABLE_AT: usize = 73;
/// The placeholder reach of a DW restart: station, stage (`f64` bits), stage at the start of the
/// step (`f32` bits); both flows are 100 cfs.
const DW_PLACEHOLDER: [(&str, u64, u32); 2] = [
    ("100", 0x3ff8_d686_4000_0000, 0x3fc6_b432),
    ("0", 0x3ff8_ad8d_0000_0000, 0x3fc5_6c68),
];
const DW_PLACEHOLDER_FLOW: f32 = 100.0;
/// Constant words between the placeholder reach and the mesh state (offset, value).
const DW_PREFIX_WORDS: [(usize, u32); 7] = [
    (537, 1944),
    (541, 848),
    (557, 1504),
    (577, 1),
    (581, 200),
    (1401, 0xc61c_3c00),
    (1405, 0xc61c_3c00),
];
/// The 2D area's `Initial Storage Elev` (`f32`), or [`DW_NO_INITIAL_ELEVATION`].
const DW_INITIAL_ELEVATION: usize = 1385;
/// 3.1E+38 as `f32`: the plan sets no initial elevation for the area.
const DW_NO_INITIAL_ELEVATION: u32 = 0x7f69_37d4;
/// The step the plan starts with, in hours (`f64`): the base computation interval of a fixed-step
/// plan, the starting step of the Courant ladder otherwise.
const DW_BASE_STEP: usize = 1421;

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
    /// The step the file records after its save time, in seconds: the base step of a fixed-step
    /// plan, the ladder's step in force when a Courant-stepped plan saved it (zero at the end of
    /// its window). HEC-RAS 7.0.2 does not continue with it: a restarted Courant plan starts its
    /// ladder at the starting step. `None` for a state built here, and for a file whose
    /// next-step time does not follow its save time.
    pub next_step_seconds: Option<f64>,
    /// The curve-number loss state of each physical cell, when the file carries it.
    pub loss: Option<CurveNumberRestart>,
}

/// Curve-number loss state per physical cell in a DW restart of a plan with a curve-number
/// infiltration layer. Depths are in feet, rates in feet per second.
///
/// The file holds two per-cell records. The first gives, in order, the infiltration rate of the
/// last step, the infiltrated depth, the rainfall less infiltration and the rainfall since the
/// last reset, and the seconds without rain counted towards the next reset; the reported
/// cumulative infiltration and precipitation of the same time match it to `f32` rounding.
#[derive(Debug, Clone, PartialEq)]
pub struct CurveNumberRestart {
    pub infiltration_rate: Vec<f64>,
    pub infiltrated: Vec<f64>,
    pub excess: Vec<f64>,
    pub rainfall: Vec<f64>,
    pub dry_seconds: Vec<f64>,
    /// The second record, ten values per cell in file order. Value 3 is the cell's water volume
    /// over its surface area at the start of the last step (ft), value 7 the surface excess rate
    /// of the last step, value 8 the running excess total (bitwise the reported cumulative
    /// excess depth) and value 9 the excess rate times the cell's surface area (ft³/s, bitwise in
    /// every native sample). The others were zero in every sample. All of it is kept so the record
    /// is never approximated.
    pub surface: Vec<[f64; CN_SECOND_FIELDS]>,
}

impl CurveNumberRestart {
    pub const AVERAGE_DEPTH: usize = 3;
    pub const EXCESS_RATE: usize = 7;
    pub const EXCESS_TOTAL: usize = 8;
    pub const EXCESS_FLOW: usize = 9;

    pub fn cells(&self) -> usize {
        self.rainfall.len()
    }

    /// Surface excess rate of the last step per cell.
    pub fn excess_rate(&self) -> impl Iterator<Item = f64> + '_ {
        self.surface.iter().map(|cell| cell[Self::EXCESS_RATE])
    }

    /// Running excess total per cell (never reset).
    pub fn excess_total(&self) -> impl Iterator<Item = f64> + '_ {
        self.surface.iter().map(|cell| cell[Self::EXCESS_TOTAL])
    }
}

/// Read and validate the standalone DW checkpoint for a plan that starts at `plan_start`
/// (the bundle's `Simulation Start Time` text, for example `02Apr2019 00:20:00`).
///
/// A checkpoint is only the saved state at one clock time. The plan must start there, so a
/// name or recorded clock time that disagrees with the plan start refuses instead of replaying
/// the state at the wrong time. `physical_cells` sizes the loss records of a plan with a
/// curve-number infiltration layer.
pub fn read_dw(
    path: &Path,
    release: &str,
    dimensions: [usize; 3],
    physical_cells: usize,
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
    decode_dw(
        &bytes,
        release,
        dimensions,
        Some(physical_cells),
        clock_hours,
    )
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

fn words(bytes: &[u8], range: Range<usize>) -> impl Iterator<Item = f64> + '_ {
    bytes[range]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| f64::from_le_bytes(*word))
}

/// `physical_cells` admits the curve-number loss trailer; without it only the plain form reads.
fn decode_dw(
    bytes: &[u8],
    release: &str,
    dimensions: [usize; 3],
    physical_cells: Option<usize>,
    plan_clock_hours: f64,
) -> Result<DwRestart, String> {
    let layout = dw_layout(bytes, release, dimensions, physical_cells, plan_clock_hours)?;
    let stage: Vec<_> = words(bytes, layout.stages).collect();
    let face_velocity: Vec<_> = words(bytes, layout.velocities).collect();
    check_dw_state(stage.iter().chain(&face_velocity))?;
    let loss = layout
        .loss
        .map(|loss| decode_loss(bytes, &loss))
        .transpose()?;
    // Both words were checked finite by the layout.
    let [Some(saved), Some(following)] = [DW_COUNTER, DW_FOLLOWING].map(|at| dw_word(bytes, at))
    else {
        return Err("truncated DW restart clock record".into());
    };
    let next_step_seconds =
        (following.is_finite() && following >= saved).then_some((following - saved) * 3600.0);
    Ok(DwRestart {
        stage,
        face_velocity,
        next_step_seconds,
        loss,
    })
}

fn decode_loss(bytes: &[u8], layout: &LossLayout) -> Result<CurveNumberRestart, String> {
    let first: Vec<f64> = words(bytes, layout.first.clone()).collect();
    let second: Vec<f64> = words(bytes, layout.second.clone()).collect();
    if first.iter().chain(&second).any(|v| !v.is_finite()) {
        return Err("non-finite DW restart loss state".into());
    }
    let n = layout.cells;
    let mut loss = CurveNumberRestart {
        infiltration_rate: Vec::with_capacity(n),
        infiltrated: Vec::with_capacity(n),
        excess: Vec::with_capacity(n),
        rainfall: Vec::with_capacity(n),
        dry_seconds: Vec::with_capacity(n),
        surface: second.as_chunks::<CN_SECOND_FIELDS>().0.to_vec(),
    };
    for &[rate, infiltrated, excess, rainfall, dry] in first.as_chunks::<CN_FIRST_FIELDS>().0 {
        if dry < 0.0 {
            return Err("negative DW restart dry-period time".into());
        }
        loss.infiltration_rate.push(rate);
        loss.infiltrated.push(infiltrated);
        loss.excess.push(excess);
        loss.rainfall.push(rainfall);
        loss.dry_seconds.push(dry);
    }
    Ok(loss)
}

/// Where the state arrays of a DW restart lie.
struct DwLayout {
    stages: Range<usize>,
    velocities: Range<usize>,
    loss: Option<LossLayout>,
}

struct LossLayout {
    cells: usize,
    first: Range<usize>,
    second: Range<usize>,
}

fn dw_layout(
    bytes: &[u8],
    release: &str,
    dimensions: [usize; 3],
    physical_cells: Option<usize>,
    plan_clock_hours: f64,
) -> Result<DwLayout, String> {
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
    let following = dw_word(bytes, DW_FOLLOWING);
    if following.is_none_or(|hours| !hours.is_finite()) {
        return Err("unsupported DW restart clock record".into());
    }
    // A plain state ends in a 17-byte footer; a plan with a curve-number layer ends in the
    // loss trailer instead. Each form is checked in full; one that does not hold refuses.
    let plain_footer = bytes
        .get(bytes.len().saturating_sub(DW_FOOTER_BYTES)..)
        .is_some_and(|tail| {
            tail.len() == DW_FOOTER_BYTES && tail[..16] == [0; 16] && tail[16] == 0x44
        });
    let plain = plain_footer.then(|| {
        mesh_ranges(bytes, dimensions, DW_FOOTER_BYTES).map(|(stages, velocities)| DwLayout {
            stages,
            velocities,
            loss: None,
        })
    });
    let with_loss = physical_cells.map(|cells| loss_layout(bytes, dimensions, cells));
    match (plain, with_loss) {
        (Some(Ok(_)), Some(Ok(_))) => Err("ambiguous DW restart trailer".into()),
        (Some(Ok(layout)), _) | (_, Some(Ok(layout))) => Ok(layout),
        (Some(Err(error)), _) => Err(error),
        (None, Some(Err(error))) if bytes.ends_with(&CN_END) => Err(error),
        _ => Err("unsupported DW restart state footer".into()),
    }
}

/// Locate the mesh state that ends `trailer` bytes before the end of the file. The prefix can
/// contain additional records, so the state is found from the end, where its two arrays have
/// known lengths, and its delimiter and dimensions are verified.
fn mesh_ranges(
    bytes: &[u8],
    dimensions: [usize; 3],
    trailer: usize,
) -> Result<(Range<usize>, Range<usize>), String> {
    let [cells, _, faces] = dimensions;
    let state_bytes = cells
        .checked_add(faces)
        .and_then(|values| values.checked_mul(size_of::<f64>()))
        .and_then(|size| size.checked_add(DW_DIMENSION_BYTES + DW_SECTION_SEPARATOR))
        .and_then(|size| size.checked_add(trailer))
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
    let face_end = bytes.len() - trailer;
    if bytes[stage_end..face_start] != [0; DW_SECTION_SEPARATOR] {
        return Err("unsupported DW restart state separator".into());
    }
    Ok((stage_start..stage_end, face_start..face_end))
}

/// The layout of a DW restart that ends in the curve-number loss trailer for `cells` physical
/// cells: [`CN_LEAD`], the cell count, the first record, [`CN_DELIMITER`], the cell count, the
/// second record and [`CN_END`].
fn loss_layout(bytes: &[u8], dimensions: [usize; 3], cells: usize) -> Result<DwLayout, String> {
    if cells == 0 || cells > dimensions[0] {
        return Err("DW restart physical cell count exceeds the mesh".into());
    }
    let record = |fields: usize| {
        cells
            .checked_mul(fields * size_of::<f64>())
            .ok_or("DW restart loss record size overflow")
    };
    let (first_len, second_len) = (record(CN_FIRST_FIELDS)?, record(CN_SECOND_FIELDS)?);
    let count = size_of::<u32>();
    let trailer = [
        CN_LEAD.len(),
        count,
        first_len,
        CN_DELIMITER.len(),
        count,
        second_len,
        CN_END.len(),
    ]
    .into_iter()
    .try_fold(0usize, usize::checked_add)
    .ok_or("DW restart loss record size overflow")?;
    let (stages, velocities) = mesh_ranges(bytes, dimensions, trailer)?;
    let unsupported = || "unsupported DW restart loss record".to_string();
    let count_at = |at: usize| -> Result<(), String> {
        let word = u32::from_le_bytes(bytes[at..at + count].try_into().unwrap());
        if word as usize != cells {
            return Err(format!(
                "DW restart loss record holds {word} cells, expected {cells}"
            ));
        }
        Ok(())
    };
    let mut at = velocities.end;
    if bytes[at..at + CN_LEAD.len()] != CN_LEAD {
        return Err(unsupported());
    }
    at += CN_LEAD.len();
    count_at(at)?;
    at += count;
    let first = at..at + first_len;
    at = first.end;
    if bytes[at..at + CN_DELIMITER.len()] != CN_DELIMITER {
        return Err(unsupported());
    }
    at += CN_DELIMITER.len();
    count_at(at)?;
    at += count;
    let second = at..at + second_len;
    if bytes[second.end..] != CN_END {
        return Err(unsupported());
    }
    Ok(DwLayout {
        stages,
        velocities,
        loss: Some(LossLayout {
            cells,
            first,
            second,
        }),
    })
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

/// The plan values a DW restart records besides its clock and state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DwPlanFields {
    /// The area's initial water surface (`Initial Storage Elev` of the unsteady flow file), when
    /// the plan sets one.
    pub initial_elevation: Option<f32>,
    /// The step the plan starts with, hours: the base computation interval of a fixed-step plan
    /// (`base / 3600`), the starting step of the Courant ladder
    /// (`(sync / 3600) / divisor`) otherwise. Kept in hours, as recorded, so it round-trips.
    pub step_hours: f64,
}

impl DwPlanFields {
    /// The fields recorded in a DW restart file.
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        let elevation = bytes
            .get(DW_INITIAL_ELEVATION..DW_INITIAL_ELEVATION + 4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .ok_or("truncated DW restart prefix")?;
        let step_hours = dw_word(bytes, DW_BASE_STEP).ok_or("truncated DW restart prefix")?;
        Ok(Self {
            initial_elevation: (elevation != DW_NO_INITIAL_ELEVATION)
                .then_some(f32::from_bits(elevation)),
            step_hours,
        })
    }
}

/// Write a standalone single-area DW restart in the native Windows 7.0.2 form, without a
/// template: the constant prefix of a single-area DW file (release, allocation table,
/// placeholder reach and its trailer), the clock, the plan fields, the mesh state, and either the
/// plain footer or, when the state carries one, the curve-number loss trailer.
pub fn encode_dw(
    release: &str,
    dimensions: [usize; 3],
    plan: &DwPlanFields,
    timing: &Timing,
    state: &DwRestart,
) -> Result<Vec<u8>, String> {
    if release != RELEASE_DW {
        return Err(format!(
            "{release:?} is not the qualified DW restart release"
        ));
    }
    let [cells, _, faces] = dimensions;
    if state.stage.len() != cells || state.face_velocity.len() != faces {
        return Err("DW checkpoint dimensions differ from the mesh".into());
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
    if !(plan.step_hours.is_finite() && plan.step_hours > 0.0)
        || plan
            .initial_elevation
            .is_some_and(|z| !z.is_finite() || z.to_bits() == DW_NO_INITIAL_ELEVATION)
    {
        return Err("invalid DW restart plan fields".into());
    }
    let dims = dimensions
        .map(u32::try_from)
        .into_iter()
        .collect::<Result<Vec<u32>, _>>()
        .map_err(|_| "DW restart mesh dimension exceeds u32")?;
    let loss_cells = match &state.loss {
        Some(loss) => {
            let n = loss.cells();
            if n == 0
                || n > cells
                || [
                    loss.infiltration_rate.len(),
                    loss.infiltrated.len(),
                    loss.excess.len(),
                    loss.dry_seconds.len(),
                    loss.surface.len(),
                ]
                .iter()
                .any(|&len| len != n)
            {
                return Err("DW restart loss state does not cover the physical cells".into());
            }
            let mut values = loss
                .infiltration_rate
                .iter()
                .chain(&loss.infiltrated)
                .chain(&loss.excess)
                .chain(&loss.rainfall)
                .chain(&loss.dry_seconds)
                .chain(loss.surface.iter().flatten());
            if values.any(|v| !v.is_finite()) || loss.dry_seconds.iter().any(|&v| v < 0.0) {
                return Err("non-finite DW restart loss state".into());
            }
            Some(u32::try_from(n).map_err(|_| "DW restart loss cell count exceeds u32")?)
        }
        None => None,
    };

    let mut bytes = vec![0_u8; DW_MIN_PREFIX];
    bytes[..64].fill(b' ');
    bytes[..release.len()].copy_from_slice(release.as_bytes());
    bytes[64..73].copy_from_slice(FORMAT_MARKER);
    for (i, word) in DW_TABLE.iter().enumerate() {
        bytes[DW_TABLE_AT + 4 * i..][..4].copy_from_slice(&word.to_le_bytes());
    }
    write_timing(&mut bytes, timing);
    bytes[SECTION_COUNT..][..4].copy_from_slice(&(DW_PLACEHOLDER.len() as u32).to_le_bytes());
    for (i, (station, stage, start_stage)) in DW_PLACEHOLDER.into_iter().enumerate() {
        let row = &mut bytes[SECTION_START + i * SECTION_BYTES..][..SECTION_BYTES];
        row[..8].copy_from_slice(&stage.to_le_bytes());
        row[8..12].copy_from_slice(&DW_PLACEHOLDER_FLOW.to_le_bytes());
        row[12..16].copy_from_slice(&start_stage.to_le_bytes());
        row[16..20].copy_from_slice(&DW_PLACEHOLDER_FLOW.to_le_bytes());
        row[20..].fill(b' ');
        row[20..20 + station.len()].copy_from_slice(station.as_bytes());
        row[28..38].copy_from_slice(b"Fake River");
        row[45..55].copy_from_slice(b"Fake Reach");
        row[62..62 + station.len()].copy_from_slice(station.as_bytes());
    }
    for (at, word) in DW_PREFIX_WORDS {
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    let elevation = plan
        .initial_elevation
        .map_or(DW_NO_INITIAL_ELEVATION, f32::to_bits);
    bytes[DW_INITIAL_ELEVATION..][..4].copy_from_slice(&elevation.to_le_bytes());
    bytes[DW_BASE_STEP..][..8].copy_from_slice(&plan.step_hours.to_le_bytes());
    bytes[DW_MIN_PREFIX - 4..].fill(0xff);

    let mut size = DW_DIMENSION_BYTES + (cells + faces) * 8 + DW_SECTION_SEPARATOR;
    size += match loss_cells {
        None => DW_FOOTER_BYTES,
        Some(n) => CN_LEAD.len() + 8 + n as usize * (CN_FIRST_FIELDS + CN_SECOND_FIELDS) * 8 + 9,
    };
    bytes.reserve_exact(size);
    bytes.extend(dims.iter().flat_map(|n| n.to_le_bytes()));
    bytes.extend(state.stage.iter().flat_map(|v| v.to_le_bytes()));
    bytes.extend([0; DW_SECTION_SEPARATOR]);
    bytes.extend(state.face_velocity.iter().flat_map(|v| v.to_le_bytes()));
    match (&state.loss, loss_cells) {
        (Some(loss), Some(n)) => {
            bytes.extend(CN_LEAD);
            bytes.extend(n.to_le_bytes());
            for i in 0..n as usize {
                for value in [
                    loss.infiltration_rate[i],
                    loss.infiltrated[i],
                    loss.excess[i],
                    loss.rainfall[i],
                    loss.dry_seconds[i],
                ] {
                    bytes.extend(value.to_le_bytes());
                }
            }
            bytes.extend(CN_DELIMITER);
            bytes.extend(n.to_le_bytes());
            bytes.extend(loss.surface.iter().flatten().flat_map(|v| v.to_le_bytes()));
            bytes.extend(CN_END);
        }
        _ => {
            bytes.extend([0; DW_FOOTER_BYTES - 1]);
            bytes.push(0x44);
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain file read as `read_dw` reads it (for one physical cell) must give the same state
    /// as a read that admits only the plain form.
    fn decode_plain(
        bytes: &[u8],
        release: &str,
        dimensions: [usize; 3],
        plan_clock_hours: f64,
    ) -> Result<DwRestart, String> {
        let plain = decode_dw(bytes, release, dimensions, None, plan_clock_hours);
        let as_read = decode_dw(bytes, release, dimensions, Some(1), plan_clock_hours);
        match (&plain, &as_read) {
            (Ok(a), Ok(b)) => {
                assert_eq!((&a.stage, &a.face_velocity), (&b.stage, &b.face_velocity));
                assert!(b.loss.is_none());
            }
            (Err(a), Err(b)) => assert_eq!(a, b),
            _ => panic!("plain {plain:?} but as read {as_read:?}"),
        }
        plain
    }

    #[test]
    fn dw_restart_requires_the_named_file() {
        let directory =
            std::env::temp_dir().join(format!("fu-no-dw-restart-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let error = read_dw(
            &directory.join("missing.rst"),
            RELEASE_DW,
            [1, 2, 1],
            1,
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

        let state = decode_plain(&bytes, release, dimensions, twenty_minutes).unwrap();
        assert_eq!(state.stage, [11.75]);
        assert_eq!(state.face_velocity, [-1.25]);
        let plan = DwPlanFields {
            initial_elevation: Some(679.0),
            step_hours: 120.0 / 3600.0,
        };
        let resaved = encode_dw(
            release,
            dimensions,
            &plan,
            &Timing {
                elapsed_hours: 0.5,
                following_hours: 0.5 + 10.0 / 3600.0,
                clock_hours: 0.5,
                date: [2019, 4, 2],
            },
            &DwRestart {
                stage: vec![15.0],
                face_velocity: vec![0.5],
                next_step_seconds: None,
                loss: None,
            },
        )
        .unwrap();
        let resumed = decode_plain(&resaved, release, dimensions, 0.5).unwrap();
        assert_eq!(resumed.stage, [15.0]);
        assert_eq!(resumed.face_velocity, [0.5]);
        // The next step the writer recorded: ten seconds.
        assert!((resumed.next_step_seconds.unwrap() - 10.0).abs() < 1e-9);
        // The source has no later step recorded (zero), so it carries none.
        assert_eq!(state.next_step_seconds, None);
        assert_eq!(DwPlanFields::read(&resaved).unwrap(), plan);
        assert_eq!(resaved.len(), bytes.len());
        let mut expanded = bytes.clone();
        expanded.splice(DW_MIN_PREFIX - 4..DW_MIN_PREFIX - 4, [0; 20]);
        let expanded_state = decode_plain(&expanded, release, dimensions, twenty_minutes).unwrap();
        assert_eq!(expanded_state.stage, state.stage);
        assert_eq!(expanded_state.face_velocity, state.face_velocity);
        assert!(
            decode_plain(&bytes, release, [1, 3, 1], twenty_minutes)
                .unwrap_err()
                .contains("count")
        );
        assert!(
            decode_plain(&bytes[..1513], release, dimensions, twenty_minutes)
                .unwrap_err()
                .contains("footer")
        );
        // A plan that starts ten minutes before or thirty minutes after the checkpoint refuses.
        for hours in [10.0 / 60.0, 0.5, 12.0] {
            assert!(
                decode_plain(&bytes, release, dimensions, hours)
                    .unwrap_err()
                    .contains("saved at clock hour"),
                "start hour {hours}"
            );
        }
        // The clock compares across midnight.
        let mut near_midnight = bytes.clone();
        near_midnight[285..293].copy_from_slice(&(24.0_f64 - 1.0e-6).to_le_bytes());
        assert!(decode_plain(&near_midnight, release, dimensions, 0.0).is_ok());
        // A clock record outside the observed layout refuses.
        let mut garbled = bytes.clone();
        garbled[285..293].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(
            decode_plain(&garbled, release, dimensions, twenty_minutes)
                .unwrap_err()
                .contains("clock record")
        );
        garbled[285..293].copy_from_slice(&twenty_minutes.to_le_bytes());
        garbled[305..313].copy_from_slice(&5.0_f64.to_le_bytes());
        assert!(
            decode_plain(&garbled, release, dimensions, twenty_minutes)
                .unwrap_err()
                .contains("clock record")
        );
        bytes[1489..1497].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(
            decode_plain(&bytes, release, dimensions, twenty_minutes)
                .unwrap_err()
                .contains("non-finite")
        );
    }

    /// A DW restart: the minimal prefix with its placeholder sections and clock record (saved
    /// `hours` after the start, at clock hour `hours`, next step at `next_hours`), the mesh state
    /// and `trailer`.
    fn dw_file(
        dimensions: [usize; 3],
        stage: &[f64],
        velocity: &[f64],
        [hours, next_hours]: [f64; 2],
        trailer: &[u8],
    ) -> Vec<u8> {
        let mut bytes = vec![0; DW_MIN_PREFIX];
        bytes[..64].fill(b' ');
        bytes[..RELEASE_DW.len()].copy_from_slice(RELEASE_DW.as_bytes());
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
        bytes[DW_ELAPSED..DW_ELAPSED + 4].copy_from_slice(&(hours as f32).to_le_bytes());
        for (at, value) in [
            (DW_CLOCK, hours),
            (DW_COUNTER, hours),
            (DW_FOLLOWING, next_hours),
        ] {
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        bytes[DW_MIN_PREFIX - 4..].fill(0xff);
        for n in dimensions {
            bytes.extend((n as u32).to_le_bytes());
        }
        bytes.extend(stage.iter().flat_map(|v| v.to_le_bytes()));
        bytes.extend([0; DW_SECTION_SEPARATOR]);
        bytes.extend(velocity.iter().flat_map(|v| v.to_le_bytes()));
        bytes.extend(trailer);
        bytes
    }

    fn loss_trailer(
        first: &[[f64; CN_FIRST_FIELDS]],
        second: &[[f64; CN_SECOND_FIELDS]],
    ) -> Vec<u8> {
        let mut trailer = CN_LEAD.to_vec();
        trailer.extend((first.len() as u32).to_le_bytes());
        trailer.extend(first.iter().flatten().flat_map(|v| v.to_le_bytes()));
        trailer.extend(CN_DELIMITER);
        trailer.extend((second.len() as u32).to_le_bytes());
        trailer.extend(second.iter().flatten().flat_map(|v| v.to_le_bytes()));
        trailer.extend(CN_END);
        trailer
    }

    #[test]
    fn a_curve_number_restart_reads_the_loss_records_and_the_next_step() {
        // Two physical cells, one ghost cell and one face, saved at 02:00 with a 120 s step next.
        let dimensions = [3, 2, 1];
        let clock = [2.0, 2.0 + 120.0 / 3600.0];
        let (stage, velocity) = ([10.0, 11.0, 12.0], [0.25]);
        // Records of two sampled cells: one taking all the rain, one shedding excess (with a
        // dry-period time added here; the sample's storm never paused).
        let first = [
            [3.372363760506374e-6, 0.0223904212, 0.0, 0.0223904212, 0.0],
            [
                2.794267314e-7,
                7.743654372e-3,
                1.557908697e-2,
                2.332274134e-2,
                600.0,
            ],
        ];
        let mut second = [[0.0; CN_SECOND_FIELDS]; 2];
        second[1][3] = 1.036907262e-3;
        second[1][CurveNumberRestart::EXCESS_RATE] = 3.233352835e-6;
        second[1][CurveNumberRestart::EXCESS_TOTAL] = 1.557908697e-2;
        second[1][9] = 5.898306239e-2;
        let bytes = dw_file(
            dimensions,
            &stage,
            &velocity,
            clock,
            &loss_trailer(&first, &second),
        );

        let state = decode_dw(&bytes, RELEASE_DW, dimensions, Some(2), clock[0]).unwrap();
        assert_eq!(state.stage, stage);
        assert_eq!(state.face_velocity, velocity);
        assert!((state.next_step_seconds.unwrap() - 120.0).abs() < 1e-6);
        let loss = state.loss.unwrap();
        assert_eq!(loss.cells(), 2);
        let field = |k: usize| first.map(|cell| cell[k]).to_vec();
        assert_eq!(loss.infiltration_rate, field(0));
        assert_eq!(loss.infiltrated, field(1));
        assert_eq!(loss.excess, field(2));
        assert_eq!(loss.rainfall, field(3));
        assert_eq!(loss.dry_seconds, field(4));
        assert_eq!(
            loss.excess_rate().collect::<Vec<_>>(),
            [0.0, 3.233352835e-6]
        );
        assert_eq!(
            loss.excess_total().collect::<Vec<_>>(),
            [0.0, 1.557908697e-2]
        );
        assert_eq!(loss.surface, second);

        // Without the physical cell count only the plain form reads, and it does not hold.
        let plain_only = decode_dw(&bytes, RELEASE_DW, dimensions, None, clock[0]);
        assert!(plain_only.unwrap_err().contains("footer"));
        // A record sized for another cell count refuses.
        let one_cell = dw_file(
            dimensions,
            &stage,
            &velocity,
            clock,
            &loss_trailer(&first[..1], &second[..1]),
        );
        assert!(decode_dw(&one_cell, RELEASE_DW, dimensions, Some(2), clock[0]).is_err());
        assert!(decode_dw(&one_cell, RELEASE_DW, dimensions, Some(1), clock[0]).is_ok());
        assert!(decode_dw(&bytes, RELEASE_DW, dimensions, Some(4), clock[0]).is_err());
        // Each marker of the trailer is checked: the method byte, the counts, the delimiter and
        // the end byte.
        let lead = DW_MIN_PREFIX + DW_DIMENSION_BYTES + 3 * 8 + DW_SECTION_SEPARATOR + 8;
        let delimiter = lead + CN_LEAD.len() + 4 + 2 * CN_FIRST_FIELDS * 8;
        for at in [
            lead + 24,
            lead + 25,
            delimiter,
            delimiter + 4,
            bytes.len() - 1,
        ] {
            let mut damaged = bytes.clone();
            damaged[at] ^= 0x10;
            assert!(
                decode_dw(&damaged, RELEASE_DW, dimensions, Some(2), clock[0]).is_err(),
                "byte {at}"
            );
        }
        // Non-finite loss values and a negative dry-period time refuse.
        let mut bad = first;
        bad[1][1] = f64::NAN;
        let nan = dw_file(
            dimensions,
            &stage,
            &velocity,
            clock,
            &loss_trailer(&bad, &second),
        );
        let error = decode_dw(&nan, RELEASE_DW, dimensions, Some(2), clock[0]).unwrap_err();
        assert!(error.contains("non-finite"), "{error}");
        bad[1][1] = 0.0;
        bad[1][4] = -1.0;
        let negative = dw_file(
            dimensions,
            &stage,
            &velocity,
            clock,
            &loss_trailer(&bad, &second),
        );
        let error = decode_dw(&negative, RELEASE_DW, dimensions, Some(2), clock[0]).unwrap_err();
        assert!(error.contains("dry-period"), "{error}");

        // The encoder writes the loss trailer back as read.
        let timing = Timing {
            elapsed_hours: 2.0,
            following_hours: clock[1],
            clock_hours: 2.0,
            date: [2020, 1, 1],
        };
        let plan = DwPlanFields {
            initial_elevation: None,
            step_hours: 120.0 / 3600.0,
        };
        let mut saved = DwRestart {
            stage: stage.to_vec(),
            face_velocity: velocity.to_vec(),
            next_step_seconds: None,
            loss: Some(loss.clone()),
        };
        let encoded = encode_dw(RELEASE_DW, dimensions, &plan, &timing, &saved).unwrap();
        let reread = decode_dw(&encoded, RELEASE_DW, dimensions, Some(2), 2.0).unwrap();
        assert_eq!(reread.loss.as_ref(), Some(&loss));
        assert_eq!(&encoded[DW_MIN_PREFIX..], &bytes[DW_MIN_PREFIX..]);
        // A loss state that does not cover every physical cell refuses.
        saved.loss.as_mut().unwrap().surface.pop();
        let error = encode_dw(RELEASE_DW, dimensions, &plan, &timing, &saved).unwrap_err();
        assert!(error.contains("loss state"), "{error}");
    }

    /// The prefix of a written file: constant words, clock, plan fields and delimiter.
    #[test]
    fn the_written_prefix_holds_the_native_constants_and_plan_fields() {
        let dimensions = [2, 3, 1];
        let timing = Timing {
            elapsed_hours: 0.75,
            following_hours: 0.75 + 20.0 / 3600.0,
            clock_hours: 0.75,
            date: [2019, 4, 1],
        };
        let state = DwRestart {
            stage: vec![680.5, 679.25],
            face_velocity: vec![1.5],
            next_step_seconds: None,
            loss: None,
        };
        let courant_start = (225.0 / 3600.0) / 22.0;
        let plan = DwPlanFields {
            initial_elevation: Some(679.0),
            step_hours: courant_start,
        };
        let bytes = encode_dw(RELEASE_DW, dimensions, &plan, &timing, &state).unwrap();
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!(text(&bytes[..64]), RELEASE_DW);
        assert_eq!(&bytes[64..73], FORMAT_MARKER);
        assert_eq!(u32_at(DW_TABLE_AT), 3);
        assert_eq!(u32_at(DW_TABLE_AT + 4 * 4), 208);
        assert_eq!(u32_at(DW_TABLE_AT + 4 * 49), 0x3f80_0000);
        assert_eq!(u32_at(1401), 0xc61c_3c00);
        assert_eq!(u32_at(DW_INITIAL_ELEVATION), 0x4429_c000);
        // The Courant ladder's starting step round-trips bitwise (0x3f6745d1745d1746).
        assert_eq!(
            dw_word(&bytes, DW_BASE_STEP).unwrap().to_bits(),
            0x3f67_45d1_745d_1746
        );
        assert_eq!(u32_at(1461), u32::MAX);
        assert_eq!(u32_at(293), 2019);
        assert_eq!(&bytes[bytes.len() - DW_FOOTER_BYTES..][..16], &[0; 16]);
        assert_eq!(bytes[bytes.len() - 1], 0x44);
        let read = decode_dw(&bytes, RELEASE_DW, dimensions, Some(2), 0.75).unwrap();
        assert_eq!(read.stage, state.stage);
        assert!((read.next_step_seconds.unwrap() - 20.0).abs() < 1e-9);
        let unset = DwPlanFields {
            initial_elevation: None,
            ..plan
        };
        let bytes = encode_dw(RELEASE_DW, dimensions, &unset, &timing, &state).unwrap();
        assert_eq!(
            u32_at_of(&bytes, DW_INITIAL_ELEVATION),
            DW_NO_INITIAL_ELEVATION
        );
        assert_eq!(DwPlanFields::read(&bytes).unwrap(), unset);
        // Another release, a step of zero or a clock past midnight refuses.
        assert!(encode_dw("HEC-RAS 6.6", dimensions, &plan, &timing, &state).is_err());
        let zero = DwPlanFields {
            step_hours: 0.0,
            ..plan
        };
        assert!(encode_dw(RELEASE_DW, dimensions, &zero, &timing, &state).is_err());
        let late = Timing {
            clock_hours: 24.0,
            ..timing
        };
        assert!(encode_dw(RELEASE_DW, dimensions, &plan, &late, &state).is_err());
    }

    fn u32_at_of(bytes: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    /// Re-encode retained native DW restarts and compare every byte. `FAST_UNSTEADY_DW_RESTARTS`
    /// holds `;`-separated groups `<cells>x<face points>x<faces>;<physical cells or 0>;<file>...`
    /// joined by `|`; each file is named with its save time (`... DDMMMYYYY HHMM.rst`). A
    /// physical cell count of 0 reads the plain form only.
    #[test]
    #[ignore = "requires retained native DW restart files"]
    fn retained_native_dw_restarts_reencode_byte_for_byte() {
        let spec = std::env::var("FAST_UNSTEADY_DW_RESTARTS").unwrap();
        let mut files = 0;
        for group in spec.split('|') {
            let mut parts = group.split(';');
            let dimensions: [usize; 3] = parts
                .next()
                .unwrap()
                .split('x')
                .map(|n| n.trim().parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let physical: usize = parts.next().unwrap().trim().parse().unwrap();
            for file in parts {
                let path = Path::new(file);
                let token = name_clock_token(path).unwrap();
                let hours = f64::from(token[10..12].parse::<u32>().unwrap())
                    + f64::from(token[12..].parse::<u32>().unwrap()) / 60.0;
                let bytes = std::fs::read(path).unwrap();
                let state = decode_dw(
                    &bytes,
                    RELEASE_DW,
                    dimensions,
                    (physical > 0).then_some(physical),
                    hours,
                )
                .unwrap_or_else(|e| panic!("{file}: {e}"));
                let word = |at: usize| dw_word(&bytes, at).unwrap();
                let timing = Timing {
                    elapsed_hours: word(DW_COUNTER),
                    following_hours: word(DW_FOLLOWING),
                    clock_hours: word(DW_CLOCK),
                    date: [0, 1, 2].map(|i| {
                        i32::from_le_bytes(bytes[293 + 4 * i..297 + 4 * i].try_into().unwrap())
                    }),
                };
                let plan = DwPlanFields::read(&bytes).unwrap();
                let encoded = encode_dw(RELEASE_DW, dimensions, &plan, &timing, &state)
                    .unwrap_or_else(|e| panic!("{file}: {e}"));
                let first = encoded.iter().zip(&bytes).position(|(a, b)| a != b);
                assert!(
                    encoded.len() == bytes.len() && first.is_none(),
                    "{file}: {} bytes written, {} native, first difference at {first:?}",
                    encoded.len(),
                    bytes.len()
                );
                eprintln!("{file}: {} bytes identical", bytes.len());
                files += 1;
            }
        }
        assert!(files > 0);
    }

    /// The decoder on retained native curve-number restarts. `FAST_UNSTEADY_CN_RESTARTS` holds
    /// `<cells>x<face points>x<faces>;<physical cells>;<file>[;<file>...]`, each file named with
    /// its save time (`... DDMMMYYYY HHMM.rst`).
    #[test]
    #[ignore = "requires retained native curve-number restart files"]
    fn retained_native_curve_number_restarts_decode() {
        let spec = std::env::var("FAST_UNSTEADY_CN_RESTARTS").unwrap();
        let mut parts = spec.split(';');
        let dimensions: [usize; 3] = parts
            .next()
            .unwrap()
            .split('x')
            .map(|n| n.trim().parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let physical: usize = parts.next().unwrap().trim().parse().unwrap();
        for file in parts {
            let path = Path::new(file);
            let token = name_clock_token(path).unwrap();
            let hours = f64::from(token[10..12].parse::<u32>().unwrap())
                + f64::from(token[12..].parse::<u32>().unwrap()) / 60.0;
            let bytes = std::fs::read(path).unwrap();
            let state = decode_dw(&bytes, RELEASE_DW, dimensions, Some(physical), hours)
                .unwrap_or_else(|e| panic!("{file}: {e}"));
            assert!(
                decode_dw(&bytes, RELEASE_DW, dimensions, None, hours).is_err(),
                "{file}: also reads as the plain form"
            );
            let loss = state.loss.unwrap();
            assert_eq!(loss.cells(), physical);
            let mut worst = 0.0_f64;
            for (i, total) in loss.excess_total().enumerate() {
                let (p, f, e) = (loss.rainfall[i], loss.infiltrated[i], loss.excess[i]);
                assert!(
                    p >= 0.0 && f >= 0.0 && e >= 0.0 && total >= 0.0,
                    "{file}: cell {i}"
                );
                worst = worst.max((e - (p - f)).abs());
            }
            // The excess since the reset is the rainfall less the infiltrated depth.
            assert!(
                worst < 1e-12,
                "{file}: excess differs from P - F by {worst}"
            );
            let total: f64 = loss.rainfall.iter().sum();
            eprintln!(
                "{file}: next step {:?} s, mean rainfall {:.6} ft, max dry {} s, worst |E-(P-F)| {worst:e}",
                state.next_step_seconds,
                total / physical as f64,
                loss.dry_seconds.iter().copied().fold(0.0, f64::max),
            );
        }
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
