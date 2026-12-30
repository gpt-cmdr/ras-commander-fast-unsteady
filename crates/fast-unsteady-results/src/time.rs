//! HEC-RAS calendar strings and output time axes.
//!
//! Formats observed in our own native 7.0.2 result files: plan times `03Sep1998 00:00:00`,
//! interval tokens `5MIN` / `1HOUR`, result stamps `03SEP1998 01:00:00` and
//! `03SEP1998 01:00:00:000`, and the `02Sep1998 2400` midnight convention in time windows.

const MONTHS: [&str; 12] = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
];

/// Days since 1970-01-01 of a proleptic Gregorian date (H. Hinnant's `days_from_civil`).
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (i64::from(m) + 9) % 12;
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Inverse of [`days_from_civil`].
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Seconds since 1970-01-01 00:00:00 (no time zone, no leap seconds).
pub type Instant = i64;

/// Parses `DDMonYYYY HH:MM:SS`, `DDMonYYYY HHMM` or `DDMonYYYY,HHMM` (month case-insensitive;
/// `2400` allowed).
pub fn parse_datetime(s: &str) -> Result<Instant, String> {
    let s = s.trim();
    let (date, time) = s
        .split_once([' ', ','])
        .ok_or_else(|| format!("no time part in {s:?}"))?;
    if date.len() != 9 {
        return Err(format!("bad date {date:?}"));
    }
    let d: u32 = date[..2].parse().map_err(|_| format!("bad day in {s:?}"))?;
    let mon = date[2..5].to_ascii_uppercase();
    let m = MONTHS
        .iter()
        .position(|x| *x == mon)
        .ok_or_else(|| format!("bad month in {s:?}"))? as u32
        + 1;
    let y: i64 = date[5..]
        .parse()
        .map_err(|_| format!("bad year in {s:?}"))?;
    let time = time.trim();
    let (hh, mm, ss) = if time.contains(':') {
        let p: Vec<&str> = time.split(':').collect();
        if p.len() != 3 {
            return Err(format!("bad time {time:?}"));
        }
        (p[0], p[1], p[2])
    } else if time.len() == 4 {
        (&time[..2], &time[2..], "0")
    } else {
        return Err(format!("bad time {time:?}"));
    };
    let parse = |v: &str| v.parse::<i64>().map_err(|_| format!("bad time {time:?}"));
    let (hh, mm, ss) = (parse(hh)?, parse(mm)?, parse(ss)?);
    if hh > 24 || mm > 59 || ss > 59 || (hh == 24 && (mm, ss) != (0, 0)) || d == 0 || d > 31 {
        return Err(format!("time out of range in {s:?}"));
    }
    Ok(days_from_civil(y, m, d) * 86400 + hh * 3600 + mm * 60 + ss)
}

/// Parses an interval token such as `5MIN`, `1HOUR`, `30SEC`, `1DAY` into seconds.
pub fn parse_interval(s: &str) -> Result<i64, String> {
    let s = s.trim().to_ascii_uppercase();
    let split = s
        .find(|c: char| !c.is_ascii_digit())
        .ok_or_else(|| format!("no unit in interval {s:?}"))?;
    if s[split..].starts_with('.') {
        return Err(format!(
            "interval {s:?} is not a whole number of seconds; only the computation interval of a \
             fixed-step 2D-only plan may be a fraction of a second"
        ));
    }
    let n: i64 = s[..split]
        .parse()
        .map_err(|_| format!("no count in interval {s:?}"))?;
    let unit = match &s[split..] {
        "SEC" | "SECOND" => 1,
        "MIN" | "MINUTE" => 60,
        "HOUR" => 3600,
        "DAY" => 86400,
        "WEEK" => 7 * 86400,
        u => return Err(format!("unsupported interval unit {u:?} in {s:?}")),
    };
    if n <= 0 {
        return Err(format!("non-positive interval {s:?}"));
    }
    Ok(n * unit)
}

/// A computation interval on an exact integer clock, in ticks. A whole number of seconds counts
/// one tick a second; a fraction (`0.2SEC`, `0.5SEC`) counts milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepInterval {
    ticks: i64,
    per_second: i64,
}

impl From<i64> for StepInterval {
    fn from(seconds: i64) -> Self {
        Self {
            ticks: seconds,
            per_second: 1,
        }
    }
}

impl std::fmt::Display for StepInterval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.seconds())
    }
}

impl StepInterval {
    /// Read a computation interval: [`parse_interval`]'s forms, and seconds with up to three
    /// decimals.
    pub fn parse(text: &str) -> Result<Self, String> {
        let s = text.trim().to_ascii_uppercase();
        let count = s.strip_suffix("SEC").or_else(|| s.strip_suffix("SECOND"));
        let Some((whole, fraction)) = count.and_then(|count| count.trim_end().split_once('.'))
        else {
            return parse_interval(&s).map(Self::from);
        };
        let digits = |part: &str| part.bytes().all(|b| b.is_ascii_digit());
        if !digits(whole) || !digits(fraction) || !(1..=3).contains(&fraction.len()) {
            return Err(format!("unsupported fractional interval {s:?}"));
        }
        let whole: i64 = if whole.is_empty() {
            0
        } else {
            whole
                .parse()
                .map_err(|_| format!("no count in interval {s:?}"))?
        };
        let milliseconds: i64 = format!("{fraction:0<3}").parse().expect("three digits");
        let ticks = whole
            .checked_mul(1000)
            .and_then(|ms| ms.checked_add(milliseconds))
            .ok_or_else(|| format!("interval {s:?} is too long"))?;
        match ticks {
            0 => Err(format!("non-positive interval {s:?}")),
            _ if ticks % 1000 == 0 => Ok(Self::from(ticks / 1000)),
            _ => Ok(Self {
                ticks,
                per_second: 1000,
            }),
        }
    }

    /// The step in ticks.
    pub fn ticks(self) -> i64 {
        self.ticks
    }

    /// A whole number of seconds in ticks.
    pub fn ticks_in(self, seconds: i64) -> i64 {
        seconds * self.per_second
    }

    /// The seconds of a number of ticks.
    pub fn at(self, ticks: i64) -> f64 {
        ticks as f64 / self.per_second as f64
    }

    /// The step in seconds.
    pub fn seconds(self) -> f64 {
        self.at(self.ticks)
    }

    /// The step where it is a whole number of seconds.
    pub fn whole_seconds(self) -> Option<i64> {
        (self.per_second == 1).then_some(self.ticks)
    }

    /// Whether `seconds` is a whole number of steps.
    pub fn divides(self, seconds: i64) -> bool {
        self.ticks > 0 && self.ticks_in(seconds) % self.ticks == 0
    }

    /// The whole steps in `seconds`.
    pub fn steps_in(self, seconds: i64) -> i64 {
        self.ticks_in(seconds) / self.ticks
    }

    /// The instant at or before `ticks` after `start`.
    pub fn instant(self, start: Instant, ticks: i64) -> Instant {
        start + ticks.div_euclid(self.per_second)
    }

    /// The `Time Date Stamp (ms)` of `ticks` after `start`.
    pub fn stamp_ms(self, start: Instant, ticks: i64) -> String {
        stamp_ms_at(start, ticks * (1000 / self.per_second))
    }
}

/// `03SEP1998 01:00:00` (results `Time Date Stamp`).
pub fn stamp(t: Instant) -> String {
    let (y, m, d) = civil_from_days(t.div_euclid(86400));
    let s = t.rem_euclid(86400);
    format!(
        "{d:02}{}{y:04} {:02}:{:02}:{:02}",
        MONTHS[m as usize - 1],
        s / 3600,
        s % 3600 / 60,
        s % 60
    )
}

/// `03SEP1998 01:00:00:000` (results `Time Date Stamp (ms)`).
pub fn stamp_ms(t: Instant) -> String {
    format!("{}:000", stamp(t))
}

/// `03SEP1998 01:00:01:154`: `elapsed_ms` after `start`, with milliseconds.
pub fn stamp_ms_at(start: Instant, elapsed_ms: i64) -> String {
    let ms = elapsed_ms.rem_euclid(1000);
    format!("{}:{ms:03}", stamp(start + elapsed_ms.div_euclid(1000)))
}

/// `02Sep1998 2400`: HEC's window notation, where midnight is hour 24 of the previous day.
pub fn hec_window_time(t: Instant) -> String {
    let (day, s) = if t.rem_euclid(86400) == 0 {
        (t.div_euclid(86400) - 1, 86400)
    } else {
        (t.div_euclid(86400), t.rem_euclid(86400))
    };
    let (y, m, d) = civil_from_days(day);
    let mon = MONTHS[m as usize - 1];
    let mon = format!("{}{}", &mon[..1], mon[1..].to_ascii_lowercase());
    format!("{d:02}{mon}{y:04} {:02}{:02}", s / 3600, s % 3600 / 60)
}

/// Output instants from `start` to `end` inclusive at `step` seconds.
pub fn axis(start: Instant, end: Instant, step: i64) -> Result<Vec<Instant>, String> {
    if end < start {
        return Err("simulation end precedes start".into());
    }
    if (end - start) % step != 0 {
        // Native behaviour for a window that is not a whole number of intervals is not yet
        // established; refuse rather than guess.
        return Err(format!(
            "window of {} s is not a multiple of the {step} s interval",
            end - start
        ));
    }
    Ok((0..=(end - start) / step)
        .map(|k| start + k * step)
        .collect())
}

/// [`axis`] for a window that need not be a whole number of intervals: HEC-RAS 6.6 writes no
/// row for the part of an interval at the end.
pub fn axis_within(start: Instant, end: Instant, step: i64) -> Result<Vec<Instant>, String> {
    axis(start, end - (end - start).max(0) % step, step)
}

/// Native fixed-step clock. Accumulate hours before converting each sample to days.
pub(crate) fn fixed_step_days(rows: usize, step_seconds: f64, initial: f64) -> Vec<f64> {
    let step_hours = step_seconds / 3600.0;
    let mut hours = initial;
    (0..rows)
        .map(|row| {
            if row != 0 {
                hours += step_hours;
            }
            hours / 24.0
        })
        .collect()
}

/// Seconds from `origin` of a meteorology `Timestamp` dataset (`DDMonYYYY HH:MM:SS.mmm`),
/// strictly increasing.
pub fn timestamps_at(
    h5: &fast_unsteady_bundle::hdf::H5,
    path: &str,
    origin: Instant,
) -> Result<Vec<f64>, String> {
    let d = h5.dataset(path)?.ok_or_else(|| format!("missing {path}"))?;
    let dt = d.raw_datatype().map_err(|e| e.to_string())?;
    if dt.len() < 8 || dt[0] & 0x0f != 3 {
        return Err(format!("{path}: expected fixed strings"));
    }
    let width = u32::from_le_bytes(dt[4..8].try_into().unwrap()) as usize;
    let [count] = d.shape() else {
        return Err(format!("{path}: expected a one-dimensional dataset"));
    };
    let raw = d.read_raw_bytes().map_err(|e| e.to_string())?;
    if width == 0 || (*count as usize).checked_mul(width) != Some(raw.len()) {
        return Err(format!("{path}: invalid timestamp data size"));
    }
    let times = raw
        .chunks_exact(width)
        .map(|bytes| {
            let s = fast_unsteady_bundle::hdf::trim_fixed(bytes);
            let (whole, fraction) = match s.split_once('.') {
                Some((whole, fraction)) if fraction.len() == 3 => {
                    let ms: u16 = fraction
                        .parse()
                        .map_err(|_| format!("{path}: invalid timestamp {s:?}"))?;
                    (whole, f64::from(ms) / 1000.0)
                }
                None => (s.as_str(), 0.0),
                _ => return Err(format!("{path}: invalid timestamp {s:?}")),
            };
            Ok((parse_datetime(whole)? - origin) as f64 + fraction)
        })
        .collect::<Result<Vec<_>, String>>()?;
    if times.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(format!("{path}: times must be strictly increasing"));
    }
    Ok(times)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_dates() {
        for (y, m, d) in [
            (1970, 1, 1),
            (1998, 9, 3),
            (2000, 2, 29),
            (3000, 12, 31),
            (1900, 3, 1),
        ] {
            assert_eq!(civil_from_days(days_from_civil(y, m, d)), (y, m, d));
        }
    }

    #[test]
    fn parses_and_formats_native_strings() {
        let t = parse_datetime("03Sep1998 00:00:00").unwrap();
        assert_eq!(stamp(t), "03SEP1998 00:00:00");
        assert_eq!(stamp_ms(t + 3600), "03SEP1998 01:00:00:000");
        assert_eq!(hec_window_time(t), "02Sep1998 2400");
        assert_eq!(parse_datetime("02Sep1998 2400").unwrap(), t);
        assert_eq!(parse_datetime("03SEP1998,0000").unwrap(), t);
        assert_eq!(parse_interval("5MIN").unwrap(), 300);
        assert_eq!(parse_interval("1HOUR").unwrap(), 3600);
        assert!(parse_interval("1MON").is_err());
        assert!(parse_interval("0.2SEC").unwrap_err().contains("fraction"));
    }

    #[test]
    fn step_intervals_keep_an_exact_clock() {
        let whole = StepInterval::parse("30SEC").unwrap();
        assert_eq!(whole, 30.into());
        assert_eq!((whole.seconds(), whole.whole_seconds()), (30.0, Some(30)));
        assert_eq!(StepInterval::parse("2MIN"), Ok(120.into()));
        assert_eq!(StepInterval::parse("2.0SEC"), Ok(2.into()));
        let s = parse_datetime("03Sep1998 00:00:00").unwrap();
        assert_eq!(whole.stamp_ms(s, 60), stamp_ms(s + 60));
        for (text, seconds, steps) in [
            ("0.5SEC", 0.5, 120),
            (" 0.2sec ", 0.2, 300),
            (".1 SEC", 0.1, 600),
            ("1.5SECOND", 1.5, 40),
        ] {
            let step = StepInterval::parse(text).unwrap();
            assert_eq!((step.seconds(), step.whole_seconds()), (seconds, None));
            assert!(step.divides(60));
            assert_eq!(step.steps_in(60), steps);
            // No rounding builds up: the last step ends on the minute.
            assert_eq!(step.at(step.ticks() * steps), 60.0);
        }
        let step = StepInterval::parse("0.2SEC").unwrap();
        assert_eq!(step.stamp_ms(s, step.ticks()), "03SEP1998 00:00:00:200");
        assert_eq!(step.instant(s, 7 * step.ticks()), s + 1);
        assert!(!StepInterval::parse("0.7SEC").unwrap().divides(60));
        for bad in [
            "0.0SEC",
            "0.2MIN",
            "0.0001SEC",
            "0.SEC",
            "-0.2SEC",
            "0.2",
            "1.2.3SEC",
        ] {
            assert!(StepInterval::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn builds_axes() {
        let s = parse_datetime("03Sep1998 00:00:00").unwrap();
        let e = parse_datetime("06Sep1998 00:00:00").unwrap();
        assert_eq!(axis(s, e, 3600).unwrap().len(), 73);
        assert_eq!(axis(s, e, 300).unwrap().len(), 865);
        assert!(axis(s, e, 7 * 3600).is_err());
        let within = axis_within(s, e, 7 * 3600).unwrap();
        assert_eq!((within.len(), within[10]), (11, s + 70 * 3600));
        assert_eq!(axis_within(s, e, 3600), axis(s, e, 3600));
        assert!(axis_within(e, s, 3600).is_err());
    }
}
