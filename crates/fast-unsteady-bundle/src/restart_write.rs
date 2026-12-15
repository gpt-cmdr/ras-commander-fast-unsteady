//! Restart (`.rst`) output in the native Windows HEC-RAS 7.0.2 form for a 1D finite-difference
//! plan without river crossings, storage, lateral structures or junctions.
//!
//! Layout (little endian; observed on native 7.0.2 files, see `docs/restart-write.md`):
//!
//! | Bytes | Content |
//! |---|---|
//! | 0..64 | release text, space padded |
//! | 64..73 | format marker `21May2021` |
//! | 73..281 | 52 `u32` allocation counts of the section tables, the plan theta and flags |
//! | 281..321 | timing record: elapsed hours (`f32`), clock hour (`f64`), start date (3 `i32`), elapsed hours and the next step's elapsed hours (2 `f64`) |
//! | 321..361 | five `f64` volume-accounting accumulators (acre-ft) |
//! | 361..369 | section count (`u32`) and four zero bytes |
//! | 369.. | one 70-byte record per section |
//! | then | 101-byte trailer for a plan without crossings |
//!
//! Anything this writer cannot reproduce from a validated native sample is refused with a typed
//! [`WriteRefusal`]; no field is approximated.

use crate::Bundle;
pub use crate::omitted_outputs::RestartWritten;
use std::path::PathBuf;

/// Release prefix of the only qualified writer form.
pub const RELEASE_PREFIX: &str = "HEC-RAS 7.0.2 ";

const MARKER: &[u8; 9] = b"21May2021";
const RELEASE_BYTES: usize = 64;
const TABLE_AT: usize = 73;
const TABLE_LEN: usize = 52;
const TIMING_AT: usize = 281;
const VOLUMES_AT: usize = 321;
const COUNT_AT: usize = 361;
const RECORDS_AT: usize = COUNT_AT + 8;
const RECORD_BYTES: usize = 70;
const TRAILER_BYTES: usize = 101;

/// A restart output that was requested but cannot be written exactly.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct WriteRefusal {
    pub key: &'static str,
    pub detail: String,
}

impl WriteRefusal {
    pub fn new(key: &'static str, detail: impl Into<String>) -> Self {
        Self {
            key,
            detail: detail.into(),
        }
    }
}

impl std::fmt::Display for WriteRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.key, self.detail)
    }
}

/// The restart writes a compiled plan asks for.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct WriteRequest {
    /// Hours after the simulation start (`Write IC File` with a time).
    pub fixed_hours: Option<f64>,
    /// `Write IC File at Sim End`.
    pub at_end: bool,
}

fn flags(line: &str) -> Option<Vec<&str>> {
    Some(line.split_once('=')?.1.split_whitespace().collect())
}

impl WriteRequest {
    /// Reads the `Write Restart File` and `Time to write IC` records of a compiled boundary file.
    ///
    /// Returns `None` when the plan requests no restart. The second number of `Time to write IC`
    /// is zero in every retained compiled file; a nonzero value is refused as a recurrence
    /// because its meaning is unobserved.
    pub fn parse(boundary: &str) -> Result<Option<Self>, WriteRefusal> {
        let mut write = None;
        let mut time = None;
        for line in boundary.lines() {
            let name = line.split('=').next().unwrap_or("").trim();
            match name {
                "Write Restart File" => write = flags(line),
                "Time to write IC" => time = flags(line),
                _ => {}
            }
        }
        let Some(write) = write else {
            return Ok(None);
        };
        let flag = |text: &str| match text {
            "T" => Ok(true),
            "F" => Ok(false),
            other => Err(WriteRefusal::new(
                "restart.write_request",
                format!("unrecognised Write Restart File flag {other:?}"),
            )),
        };
        let [at_time, at_end] = write[..] else {
            return Err(WriteRefusal::new(
                "restart.write_request",
                "Write Restart File does not carry two flags",
            ));
        };
        let (at_time, at_end) = (flag(at_time)?, flag(at_end)?);
        let fixed_hours = if at_time {
            let [hours, recurrence] = time.as_deref().unwrap_or_default()[..] else {
                return Err(WriteRefusal::new(
                    "restart.write_request",
                    "a timed write needs a Time to write IC record with two numbers",
                ));
            };
            let number = |text: &str| {
                text.parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        WriteRefusal::new(
                            "restart.write_request",
                            format!("Time to write IC value {text:?} is not a number"),
                        )
                    })
            };
            let (hours, recurrence) = (number(hours)?, number(recurrence)?);
            if recurrence != 0.0 {
                return Err(WriteRefusal::new(
                    "restart.write_recurrence",
                    format!("Time to write IC second value {recurrence} (recurring writes)"),
                ));
            }
            if hours < 0.0 {
                return Err(WriteRefusal::new(
                    "restart.write_request",
                    format!("negative write time {hours} h"),
                ));
            }
            Some(hours)
        } else {
            None
        };
        if fixed_hours.is_none() && !at_end {
            return Ok(None);
        }
        Ok(Some(Self {
            fixed_hours,
            at_end,
        }))
    }

    /// The restart files this request asks for, in the vocabulary of the omitted-output record.
    pub fn outputs(&self) -> RestartWritten {
        RestartWritten {
            at_time: self.fixed_hours.is_some(),
            at_end: self.at_end,
        }
    }

    /// Reads the request from the bundle's compiled boundary file.
    pub fn read(b: &Bundle) -> Result<Option<Self>, WriteRefusal> {
        let path = &b.summary.boundary_sidecar.path;
        let bytes = std::fs::read(path).map_err(|e| {
            WriteRefusal::new("restart.write_request", format!("{}: {e}", path.display()))
        })?;
        // The compiled file is ASCII text; Latin-1 keeps every byte.
        let text: String = bytes.iter().map(|&b| char::from(b)).collect();
        Self::parse(&text)
    }
}

/// `<project>.p<plan>.<DDMMMYYYY HHMM>.rst`, the native name of a restart written at `stamp`
/// (`16AUG1998 18:00:00`). Seconds and midnight are refused: the native convention for them is
/// unobserved.
pub fn file_name(project: &str, plan: &str, stamp: &str) -> Result<String, WriteRefusal> {
    let (date, time) = stamp.split_once(' ').unwrap_or((stamp, ""));
    let parts: Vec<&str> = time.split(':').collect();
    let [hh, mm, ss] = parts[..] else {
        return Err(WriteRefusal::new(
            "restart.write_time_name",
            format!("unrecognised time stamp {stamp:?}"),
        ));
    };
    if ss != "00" || (hh, mm) == ("00", "00") {
        return Err(WriteRefusal::new(
            "restart.write_time_name",
            format!("file name for {stamp} (seconds or midnight) is unobserved"),
        ));
    }
    Ok(format!("{project}.p{plan}.{date} {hh}{mm}.rst"))
}

/// As [`file_name`], but a write at midnight is named `DDMMMYYYY 2400` with the date of the day
/// that ends, the form held HEC-RAS 6.3.1 and 6.5 restart files carry. No 7.0.2 restart written
/// at midnight has been held (assumption), so callers use it only under the
/// `restart.write_time_name` opt-in.
pub fn file_name_midnight_2400(
    project: &str,
    plan: &str,
    stamp: &str,
) -> Result<String, WriteRefusal> {
    let (date, time) = stamp.split_once(' ').unwrap_or((stamp, ""));
    if time != "00:00:00" {
        return file_name(project, plan, stamp);
    }
    let previous = previous_day(date).ok_or_else(|| {
        WriteRefusal::new(
            "restart.write_time_name",
            format!("unrecognised date {date:?}"),
        )
    })?;
    Ok(format!("{project}.p{plan}.{previous} 2400.rst"))
}

/// `DDMMMYYYY` of the day before `date` (Gregorian), keeping the month text's case.
fn previous_day(date: &str) -> Option<String> {
    const MONTHS: [&str; 12] = [
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    ];
    let (day, month_text, year) = (date.get(..2)?, date.get(2..5)?, date.get(5..)?);
    if year.len() != 4 {
        return None;
    }
    let (day, year): (u32, i32) = (day.parse().ok()?, year.parse().ok()?);
    let month = MONTHS
        .iter()
        .position(|m| m.eq_ignore_ascii_case(month_text))?;
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let february = if leap { 29 } else { 28 };
    let lengths = [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if day == 0 || day > lengths[month] {
        return None;
    }
    let (y, m, d) = match (day, month) {
        (1, 0) => (year - 1, 11, 31),
        (1, m) => (year, m - 1, lengths[m - 1]),
        (d, m) => (year, m, d - 1),
    };
    let text = if month_text.bytes().all(|b| b.is_ascii_uppercase()) {
        MONTHS[m].to_owned()
    } else {
        format!("{}{}", &MONTHS[m][..1], MONTHS[m][1..].to_ascii_lowercase())
    };
    Some(format!("{d:02}{text}{y:04}"))
}

/// Path of the restart beside `result`.
pub fn output_path(result: &std::path::Path, name: &str) -> PathBuf {
    result.with_file_name(name)
}

/// Table sizes the section tables are allocated with.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Fd1dCounts {
    /// Cross sections, including interpolated ones.
    pub sections: usize,
    /// Station-elevation points summed over every section.
    pub station_points: usize,
    /// Manning's n segments summed over every section.
    pub manning_segments: usize,
}

/// Fixed-point timing record (hours since the plan start).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Timing {
    pub elapsed_hours: f64,
    pub following_hours: f64,
    pub clock_hours: f64,
    /// Plan start year, month, day (the `2400` convention puts midnight on the previous day).
    pub date: [i32; 3],
}

/// Writes the timing record common to the two restart layouts.
pub(crate) fn write_timing(out: &mut [u8], timing: &Timing) {
    out[TIMING_AT..][..4].copy_from_slice(&(timing.elapsed_hours as f32).to_le_bytes());
    out[TIMING_AT + 4..][..8].copy_from_slice(&timing.clock_hours.to_le_bytes());
    for (index, part) in timing.date.iter().enumerate() {
        out[TIMING_AT + 12 + 4 * index..][..4].copy_from_slice(&part.to_le_bytes());
    }
    out[TIMING_AT + 24..][..8].copy_from_slice(&timing.elapsed_hours.to_le_bytes());
    out[TIMING_AT + 32..][..8].copy_from_slice(&timing.following_hours.to_le_bytes());
}

/// One saved cross section.
#[derive(Debug, Clone, PartialEq)]
pub struct Fd1dSection<'a> {
    pub river: &'a str,
    pub reach: &'a str,
    pub station: &'a str,
    pub stage: f64,
    pub flow: f32,
    pub stage_aux: f32,
    pub flow_aux: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fd1dRestart<'a> {
    pub release: &'a str,
    pub counts: Fd1dCounts,
    /// Plan theta.
    pub theta: f32,
    pub timing: Timing,
    /// Volume-accounting accumulators in acre-ft, in file order.
    pub volumes: [f64; 5],
    pub sections: Vec<Fd1dSection<'a>>,
}

fn table(counts: &Fd1dCounts, theta: f32) -> Result<[u32; TABLE_LEN], WriteRefusal> {
    let big = |value: usize, what: &str| {
        u32::try_from(value).map_err(|_| {
            WriteRefusal::new(
                "restart.write_layout",
                format!("{what} {value} exceeds u32"),
            )
        })
    };
    let nodes = big(counts.sections, "section count")?;
    let mut t = [0u32; TABLE_LEN];
    t[0] = nodes;
    t[1] = nodes + 10;
    t[2] = 1;
    t[3] = nodes + 10;
    t[4] = big(counts.station_points + 200, "station-point total")?;
    // 1.1 times the segment total, truncated, plus 20.
    t[5] = big(
        counts.manning_segments + counts.manning_segments / 10 + 20,
        "Manning segment total",
    )?;
    for index in (6..=12)
        .chain(14..=18)
        .chain([20])
        .chain(22..=32)
        .chain([34, 36, 44, 45])
    {
        t[index] = 1;
    }
    t[49] = theta.to_bits();
    t[50] = 1.0f32.to_bits();
    Ok(t)
}

fn padded(dst: &mut [u8], text: &str, what: &str) -> Result<(), WriteRefusal> {
    if !text.is_ascii() || text.len() > dst.len() {
        return Err(WriteRefusal::new(
            "restart.write_identity",
            format!("{what} {text:?} does not fit {} ASCII bytes", dst.len()),
        ));
    }
    dst.fill(b' ');
    dst[..text.len()].copy_from_slice(text.as_bytes());
    Ok(())
}

/// Serializes the restart of a 1D finite-difference plan.
pub fn encode_fd1d(r: &Fd1dRestart<'_>) -> Result<Vec<u8>, WriteRefusal> {
    if !r.release.starts_with(RELEASE_PREFIX) {
        return Err(WriteRefusal::new(
            "restart.write_version",
            format!("{:?} is not a qualified HEC-RAS 7.0.2 release", r.release),
        ));
    }
    if r.counts.sections != r.sections.len() {
        return Err(WriteRefusal::new(
            "restart.write_layout",
            "section count differs from the saved sections",
        ));
    }
    let mut out = vec![0u8; RECORDS_AT + RECORD_BYTES * r.sections.len() + TRAILER_BYTES];
    padded(&mut out[..RELEASE_BYTES], r.release, "release text")?;
    out[RELEASE_BYTES..RELEASE_BYTES + MARKER.len()].copy_from_slice(MARKER);
    for (index, value) in table(&r.counts, r.theta)?.iter().enumerate() {
        out[TABLE_AT + 4 * index..][..4].copy_from_slice(&value.to_le_bytes());
    }
    write_timing(&mut out, &r.timing);
    for (index, value) in r.volumes.iter().enumerate() {
        out[VOLUMES_AT + 8 * index..][..8].copy_from_slice(&value.to_le_bytes());
    }
    out[COUNT_AT..][..4].copy_from_slice(&(r.sections.len() as u32).to_le_bytes());
    for (index, s) in r.sections.iter().enumerate() {
        if !s.stage.is_finite() || !s.flow.is_finite() {
            return Err(WriteRefusal::new(
                "restart.write_state",
                format!("non-finite state at {}/{}/{}", s.river, s.reach, s.station),
            ));
        }
        let record = &mut out[RECORDS_AT + RECORD_BYTES * index..][..RECORD_BYTES];
        record[..8].copy_from_slice(&s.stage.to_le_bytes());
        record[8..12].copy_from_slice(&s.flow.to_le_bytes());
        record[12..16].copy_from_slice(&s.stage_aux.to_le_bytes());
        record[16..20].copy_from_slice(&s.flow_aux.to_le_bytes());
        padded(&mut record[20..28], s.station, "station")?;
        padded(&mut record[28..44], s.river, "river")?;
        record[44] = b' ';
        padded(&mut record[45..61], s.reach, "reach")?;
        record[61] = b' ';
        padded(&mut record[62..70], s.station, "station")?;
    }
    let trailer = &mut out[RECORDS_AT + RECORD_BYTES * r.sections.len()..];
    trailer[8..12].copy_from_slice(&1944u32.to_le_bytes());
    trailer[28..32].copy_from_slice(&1504u32.to_le_bytes());
    trailer[TRAILER_BYTES - 1] = 0x44;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOUNDARY_END: &str =
        "  Write Restart File    =        F       T\n  Echo Input TS         =        F\n";
    const BOUNDARY_TIMED: &str =
        "  Write Restart File    =        T       F\n  Time to write IC      =      48.       0\n";

    #[test]
    fn parses_the_compiled_requests() {
        assert_eq!(
            WriteRequest::parse(BOUNDARY_END).unwrap(),
            Some(WriteRequest {
                fixed_hours: None,
                at_end: true
            })
        );
        assert_eq!(
            WriteRequest::parse(BOUNDARY_TIMED).unwrap(),
            Some(WriteRequest {
                fixed_hours: Some(48.0),
                at_end: false
            })
        );
        assert_eq!(
            WriteRequest::parse("  Write Restart File    =        F       F\n").unwrap(),
            None
        );
        assert_eq!(WriteRequest::parse("no restart record\n").unwrap(), None);
    }

    #[test]
    fn a_request_names_the_files_it_asks_for() {
        let timed = WriteRequest::parse(
            "  Write Restart File    =        T       F\n  Time to write IC      =      21.       0\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            timed.outputs(),
            RestartWritten {
                at_time: true,
                at_end: false
            }
        );
        let end = WriteRequest::parse("  Write Restart File    =        F       T\n")
            .unwrap()
            .unwrap();
        assert_eq!(
            end.outputs(),
            RestartWritten {
                at_time: false,
                at_end: true
            }
        );
    }

    #[test]
    fn refuses_what_it_cannot_read_exactly() {
        let recurring = "  Write Restart File    =        T       F\n  Time to write IC      =      48.       6\n";
        assert_eq!(
            WriteRequest::parse(recurring).unwrap_err().key,
            "restart.write_recurrence"
        );
        let missing = "  Write Restart File    =        T       F\n";
        assert_eq!(
            WriteRequest::parse(missing).unwrap_err().key,
            "restart.write_request"
        );
        let garbled = "  Write Restart File    =        X       F\n";
        assert_eq!(
            WriteRequest::parse(garbled).unwrap_err().key,
            "restart.write_request"
        );
    }

    #[test]
    fn names_a_midnight_write_with_2400_on_the_day_that_ends() {
        for (stamp, name) in [
            ("16AUG1998 00:00:00", "P.p01.15AUG1998 2400.rst"),
            ("01MAR2000 00:00:00", "P.p01.29FEB2000 2400.rst"),
            ("01MAR1900 00:00:00", "P.p01.28FEB1900 2400.rst"),
            ("01JAN2025 00:00:00", "P.p01.31DEC2024 2400.rst"),
            ("01Jan2025 00:00:00", "P.p01.31Dec2024 2400.rst"),
        ] {
            assert_eq!(file_name_midnight_2400("P", "01", stamp).unwrap(), name);
        }
        let other = "16AUG1998 18:00:00";
        assert_eq!(
            file_name_midnight_2400("P", "01", other),
            file_name("P", "01", other)
        );
        for stamp in [
            "16AUG1998 00:00:30",
            "16AUG1998 18:00:30",
            "32AUG1998 00:00:00",
        ] {
            assert!(
                file_name_midnight_2400("P", "01", stamp).is_err(),
                "{stamp}"
            );
        }
    }

    #[test]
    fn names_the_file_like_native() {
        assert_eq!(
            file_name("ToroNegroLowerReach", "01", "16AUG1998 18:00:00").unwrap(),
            "ToroNegroLowerReach.p01.16AUG1998 1800.rst"
        );
        assert!(file_name("P", "01", "16AUG1998 00:00:00").is_err());
        assert!(file_name("P", "01", "16AUG1998 18:00:30").is_err());
    }

    fn sample() -> Fd1dRestart<'static> {
        Fd1dRestart {
            release: "HEC-RAS 7.0.2 October 2026",
            counts: Fd1dCounts {
                sections: 2,
                station_points: 822,
                manning_segments: 404,
            },
            theta: 1.0,
            timing: Timing {
                elapsed_hours: 42.000_000_000_006_46,
                following_hours: 42.004_166_666_673_13,
                clock_hours: 17.999_999_999_998_26,
                date: [1998, 8, 14],
            },
            volumes: [0.0, 4550.0, 2513.0, 0.0, 198_428.0],
            sections: vec![
                Fd1dSection {
                    river: "Rio Toro Negro",
                    reach: "Lower reach",
                    station: "12",
                    stage: 690.462_798_984_300_4,
                    flow: 1311.0,
                    stage_aux: 690.4628,
                    flow_aux: 1311.0,
                },
                Fd1dSection {
                    river: "Rio Toro Negro",
                    reach: "Lower reach",
                    station: "9.75*",
                    stage: 672.025_135_785_959_2,
                    flow: 1_311.029_3,
                    stage_aux: 672.025_15,
                    flow_aux: 1_310.978_4,
                },
            ],
        }
    }

    #[test]
    fn lays_out_the_native_regions() {
        let bytes = encode_fd1d(&sample()).unwrap();
        assert_eq!(bytes.len(), RECORDS_AT + 2 * RECORD_BYTES + TRAILER_BYTES);
        assert_eq!(&bytes[..26], b"HEC-RAS 7.0.2 October 2026");
        assert_eq!(&bytes[64..73], MARKER);
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!(word(TABLE_AT), 2);
        assert_eq!(word(TABLE_AT + 4), 12);
        assert_eq!(word(TABLE_AT + 16), 1022);
        assert_eq!(word(TABLE_AT + 20), 464);
        assert_eq!(word(TABLE_AT + 4 * 49), 1.0f32.to_bits());
        assert_eq!(
            f32::from_le_bytes(bytes[TIMING_AT..TIMING_AT + 4].try_into().unwrap()),
            42.0
        );
        assert_eq!(
            &bytes[TIMING_AT + 12..TIMING_AT + 16],
            &1998i32.to_le_bytes()
        );
        assert_eq!(word(COUNT_AT), 2);
        let second = &bytes[RECORDS_AT + RECORD_BYTES..][..RECORD_BYTES];
        assert_eq!(&second[20..28], b"9.75*   ");
        assert_eq!(&second[61..70], b" 9.75*   ");
        assert_eq!(&second[44..61], b" Lower reach     ");
        let trailer = &bytes[RECORDS_AT + 2 * RECORD_BYTES..];
        assert_eq!(trailer.len(), 101);
        assert_eq!(*trailer.last().unwrap(), 0x44);
        assert_eq!(&trailer[36..40], &[0; 4]);
    }

    #[test]
    fn the_reader_accepts_the_written_file() {
        let state = sample();
        let bytes = encode_fd1d(&state).unwrap();
        let sections = [
            ["Rio Toro Negro", "Lower reach", "12", ""],
            ["Rio Toro Negro", "Lower reach", "9.75*", ""],
        ]
        .map(|row| row.map(str::to_owned));
        let path = std::env::temp_dir().join(format!(
            "fast-unsteady-restart-write-{}.rst",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let read = crate::restart::read(&path, state.release, &sections);
        std::fs::remove_file(&path).unwrap();
        let read = read.unwrap();
        assert_eq!(read.stage[0], state.sections[0].stage);
        assert_eq!(read.flow[1], state.sections[1].flow);
        assert!(read.crossing_stages.is_empty());
    }

    #[test]
    fn refuses_unrepresentable_input() {
        let mut state = sample();
        state.release = "HEC-RAS 6.6 September 2024";
        assert_eq!(
            encode_fd1d(&state).unwrap_err().key,
            "restart.write_version"
        );
        let mut state = sample();
        state.sections[0].river = "A river name that is far too long";
        assert_eq!(
            encode_fd1d(&state).unwrap_err().key,
            "restart.write_identity"
        );
        let mut state = sample();
        state.sections[1].stage = f64::NAN;
        assert_eq!(encode_fd1d(&state).unwrap_err().key, "restart.write_state");
        let mut state = sample();
        state.counts.sections = 3;
        assert_eq!(encode_fd1d(&state).unwrap_err().key, "restart.write_layout");
    }
}
