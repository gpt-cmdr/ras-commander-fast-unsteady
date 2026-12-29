//! Scheduled gate openings from the HEC-RAS execution boundary sidecar.

use crate::Refusal;
use fast_unsteady_bundle::ruleset::{self, RuleSet};
use std::collections::BTreeMap;

const HEADER: &str = "Number of Gate Groups and Internal Boundaries with Gates";
const LOCATION: &str = "Time Series of Gate Opening Data for:";
const ELEVATION_LOCATION: &str = "Elevation Controlled Gate Data for:";

/// An opening schedule in elapsed simulation hours and feet.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct GateSchedule {
    time_hours: Vec<f32>,
    openings_ft: Vec<f32>,
}

impl GateSchedule {
    pub(crate) fn constant(opening: f32) -> Self {
        Self {
            time_hours: vec![0.0],
            openings_ft: vec![opening],
        }
    }

    /// Evaluate a gate opening at the solver's float32 hour clock. Within an interval use
    /// the right-anchored interpolation order. The endpoints are held outside the series.
    pub fn opening_at(&self, hour: f32) -> f32 {
        let right = self.time_hours.partition_point(|&t| t < hour);
        if right == 0 {
            return self.openings_ft[0];
        }
        if right == self.time_hours.len() {
            return self.openings_ft[right - 1];
        }
        let tl = self.time_hours[right - 1];
        let tr = self.time_hours[right];
        let ol = self.openings_ft[right - 1];
        let or = self.openings_ft[right];
        (or - ol) * (tr - hour) / (tl - tr) + or
    }
}

/// Whether HEC-RAS 6.6, or a release before it, wrote this boundary sidecar. Its gate records are
/// shorter than those of HEC-RAS 7.0.2.
pub(crate) fn written_by_6_6(sidecar: &str) -> bool {
    sidecar
        .lines()
        .next()
        .map(str::trim_start)
        .filter(|line| line.starts_with("HEC-RAS "))
        .is_some_and(|line| ruleset::written_by(line) == RuleSet::Hecras66)
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct ElevationControl {
    open_stage: f32,
    close_stage: f32,
    open_rate: f32,
    close_rate: f32,
    minimum: f32,
    maximum: f32,
    pub(crate) initial: f32,
}

impl ElevationControl {
    /// Elevation control uses the accepted headwater and rates in feet per minute.
    pub(crate) fn advance(self, opening: f32, stage: f32, dt_hours: f32) -> f32 {
        if stage >= self.open_stage {
            (opening + (self.open_rate * dt_hours) * 60.0).min(self.maximum)
        } else if stage <= self.close_stage {
            (opening - (self.close_rate * dt_hours) * 60.0).max(self.minimum)
        } else {
            opening
        }
    }
}

/// Read headwater-triggered inline groups. Reference stages, navigation and rules
/// require separate evaluation paths.
pub(crate) fn read_elevation_controls(
    sidecar: &str,
    inline_node: usize,
) -> Result<Option<BTreeMap<String, ElevationControl>>, Refusal> {
    if !sidecar.contains(ELEVATION_LOCATION) {
        return Ok(None);
    }
    let unsupported = || {
        Refusal::unsupported(
            "bc.gate_control",
            "expected one inline location with headwater-only elevation control and no rules",
            "P2",
        )
    };
    let mut lines = sidecar.lines();
    lines
        .by_ref()
        .find(|line| line.trim() == HEADER)
        .ok_or_else(unsupported)?;
    let counts = lines.next().ok_or_else(unsupported)?;
    let mut counts = counts.split_whitespace();
    let groups = next_count(&mut counts)
        .filter(|&n| n > 0)
        .ok_or_else(unsupported)?;
    if !counts.eq(["0", "1", "0"])
        || !lines
            .next()
            .is_some_and(|line| line.starts_with(ELEVATION_LOCATION))
    {
        return Err(unsupported());
    }
    let mut fields = lines.next().ok_or_else(unsupported)?.split_whitespace();
    if next_count(&mut fields) != Some(inline_node)
        || next_count(&mut fields) != Some(groups)
        || !fields.eq(["F", "T", "F"])
    {
        return Err(unsupported());
    }
    let mut controls = BTreeMap::new();
    for _ in 0..groups {
        let name = lines
            .next()
            .and_then(|line| line.strip_prefix("Gate:"))
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or_else(unsupported)?;
        let values = lines
            .next()
            .ok_or_else(unsupported)?
            .split_whitespace()
            .map(str::parse::<f32>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| unsupported())?;
        let [
            open_stage,
            close_stage,
            open_rate,
            close_rate,
            maximum,
            minimum,
            initial,
        ] = values.as_slice()
        else {
            return Err(unsupported());
        };
        if values.iter().any(|v| !v.is_finite())
            || open_stage <= close_stage
            || *open_rate <= 0.0
            || *close_rate <= 0.0
            || *minimum < 0.0
            || minimum > initial
            || initial > maximum
        {
            return Err(unsupported());
        }
        let flags = lines.next().ok_or_else(unsupported)?;
        let flags: Vec<_> = flags.split_whitespace().collect();
        let plain = if written_by_6_6(sidecar) {
            // The reference flags and offsets only: no 7.0.2 reference-location flags or names.
            flags.len() > 2
                && flags[..2] == ["F", "F"]
                && flags[2..].iter().all(|&field| field == "0")
        } else {
            flags.len() >= 8
                && flags[..2] == ["F", "F"]
                && flags[2..flags.len() - 4].iter().all(|&field| field == "0")
                && flags[flags.len() - 4..] == ["F", "F", "F", "F"]
                && lines.next().is_some_and(|line| line.trim().is_empty())
        };
        if !plain {
            return Err(unsupported());
        }
        let control = ElevationControl {
            open_stage: *open_stage,
            close_stage: *close_stage,
            open_rate: *open_rate,
            close_rate: *close_rate,
            minimum: *minimum,
            maximum: *maximum,
            initial: *initial,
        };
        if controls.insert(name.to_owned(), control).is_some() {
            return Err(unsupported());
        }
    }
    if !lines
        .next()
        .is_some_and(|line| line.trim() == "Breach Data")
        || lines
            .by_ref()
            .find(|line| line.starts_with("Rules ("))
            .is_none()
        || !lines
            .next()
            .is_some_and(|line| line.split_whitespace().eq(["0", "0", "0"]))
    {
        return Err(unsupported());
    }
    Ok(Some(controls))
}

/// Maps the one-based schematic node and group name to its prescribed opening series.
pub type GateSchedules = BTreeMap<usize, BTreeMap<String, GateSchedule>>;

pub(crate) fn read_prescribed_group(
    text: &str,
    node: usize,
    name: &str,
) -> Result<GateSchedule, Refusal> {
    let invalid = || Refusal::invalid("missing prescribed gate schedule at the pool connection");
    let mut lines = text.lines();
    while lines.by_ref().any(|line| line.starts_with(LOCATION)) {
        let mut location = lines.next().ok_or_else(invalid)?.split_whitespace();
        if next_count(&mut location) != Some(node) {
            continue;
        }
        if !location.eq(["1", "T", "F", "F"])
            || lines
                .next()
                .and_then(|line| line.strip_prefix("Gate:"))
                .map(str::trim)
                != Some(name)
        {
            return Err(invalid());
        }
        let rows: usize = lines
            .next()
            .and_then(|line| line.trim().parse().ok())
            .filter(|&rows| rows > 0 && rows <= text.len() / 16)
            .ok_or_else(invalid)?;
        return read_schedule(&mut lines, rows).ok_or_else(invalid);
    }
    Err(invalid())
}

/// Read the time-series mode in a pre-solve `.b##`. Other gate control modes are refused.
pub fn read_gate_schedules(sidecar: &str) -> Result<GateSchedules, Refusal> {
    let invalid = |part: &str| Refusal::invalid(format!(".b## gate schedule: {part}"));
    let mut lines = sidecar.lines();
    if lines.by_ref().find(|line| line.trim() == HEADER).is_none() {
        return Err(invalid("missing header"));
    }
    let mut counts = lines
        .next()
        .ok_or_else(|| invalid("missing counts"))?
        .split_whitespace();
    let groups = next_count(&mut counts).ok_or_else(|| invalid("invalid group count"))?;
    let samples = next_count(&mut counts).ok_or_else(|| invalid("invalid ordinate count"))?;
    let locations = next_count(&mut counts).ok_or_else(|| invalid("invalid location count"))?;
    let other = next_count(&mut counts).ok_or_else(|| invalid("invalid control count"))?;
    // HEC-RAS 6.6 writes 0 as the ordinate total and gives each length on its own gate's line.
    let uncounted = samples == 0 && written_by_6_6(sidecar);
    if other != 0 {
        return Err(Refusal::unsupported(
            "bc.gate_control",
            "non-time-series gate control",
            "P2",
        ));
    }
    let mut schedules = GateSchedules::new();
    let mut read_groups = 0;
    let mut read_samples = 0;
    for _ in 0..locations {
        if !lines.next().is_some_and(|line| line.starts_with(LOCATION)) {
            return Err(invalid("expected structure location"));
        }
        let mut fields = lines
            .next()
            .ok_or_else(|| invalid("missing structure controls"))?
            .split_whitespace();
        let node = next_count(&mut fields)
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("invalid structure node"))?;
        let count = next_count(&mut fields)
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("invalid groups at structure"))?;
        if fields.collect::<Vec<_>>() != ["T", "F", "F"] {
            return Err(Refusal::unsupported(
                "bc.gate_control",
                "non-time-series gate control",
                "P2",
            ));
        }
        let mut at_node = BTreeMap::new();
        for _ in 0..count {
            let name = lines
                .next()
                .and_then(|line| line.strip_prefix("Gate:"))
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| invalid("missing group name"))?;
            let n = lines
                .next()
                .and_then(|line| line.trim().parse::<usize>().ok())
                .filter(|&n| n > 0 && (uncounted || n <= samples.saturating_sub(read_samples)))
                .ok_or_else(|| invalid("invalid group ordinate count"))?;
            let schedule = read_schedule(&mut lines, n)
                .ok_or_else(|| invalid("malformed time/opening data"))?;
            if at_node.insert(name.to_owned(), schedule).is_some() {
                return Err(invalid("duplicate gate group name"));
            }
            read_groups += 1;
            read_samples += n;
        }
        if schedules.insert(node, at_node).is_some() {
            return Err(invalid("duplicate structure node"));
        }
    }
    // The header ordinate total is an allocation bound, not an exact sum: HEC-RAS 7.0.2 also
    // counts the `.u##` series of gate groups the geometry does not define (BaldEDmbrk p01 writes
    // `1 252 1 0` above one 126-ordinate group because its `.u02` carries a second, absent gate).
    if read_groups != groups || (read_samples > samples && !uncounted) {
        return Err(invalid("counts disagree with the series"));
    }
    Ok(schedules)
}

fn next_count<'a>(fields: &mut impl Iterator<Item = &'a str>) -> Option<usize> {
    fields.next()?.parse().ok()
}

fn read_schedule<'a>(lines: &mut impl Iterator<Item = &'a str>, n: usize) -> Option<GateSchedule> {
    let mut time_hours = Vec::new();
    let mut openings_ft = Vec::new();
    while time_hours.len() < n {
        let line = lines.next()?.as_bytes();
        if line.is_empty() || line.len() % 16 != 0 {
            return None;
        }
        for pair in line.as_chunks::<16>().0 {
            let time: f32 = std::str::from_utf8(&pair[..8]).ok()?.trim().parse().ok()?;
            let opening: f32 = std::str::from_utf8(&pair[8..]).ok()?.trim().parse().ok()?;
            if !time.is_finite()
                || !opening.is_finite()
                || opening < 0.0
                || time_hours.last().is_some_and(|&prev| time <= prev)
            {
                return None;
            }
            time_hours.push(time);
            openings_ft.push(opening);
        }
    }
    (time_hours.len() == n).then_some(GateSchedule {
        time_hours,
        openings_ft,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_one_opening_series_from_the_execution_sidecar() {
        // The block form and initial schedule ordinates observed in Overflow p01.
        let text = "Number of Gate Groups and Internal Boundaries with Gates\n\
       1       4       1       0\n\
Time Series of Gate Opening Data for:Reach 1         A               250\n\
       9       1       T       F       F\n\
Gate:Gate #1\n\
       4\n";
        let text = format!(
            "{text}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}\n",
            4, 0.0, 5, 0.0, 6, 0.2, 7, 0.4
        );
        let data = read_gate_schedules(&text).unwrap();
        let series = &data[&9]["Gate #1"];
        assert_eq!(series.opening_at(3.0), 0.0);
        assert_eq!(series.opening_at(5.5), 0.1);
        assert_eq!(series.opening_at(6.0), 0.2);
        assert_eq!(series.opening_at(8.0), 0.4);
    }

    #[test]
    fn header_ordinate_total_is_an_upper_bound() {
        // BaldEDmbrk p01: the header counts the ordinates of a `.u##` gate group the
        // geometry lacks (2 x 2 here), while only the defined group is written.
        let head = "Number of Gate Groups and Internal Boundaries with Gates\n";
        let block = "Time Series of Gate Opening Data for:Bald Eagle      Loc Hav         81500   \n\
      78       1       T       F       F\n\
Gate:Gate #1     \n\
       2\n";
        let rows = format!("{:>8}{:>8}{:>8}{:>8}\n", 0, 6.0, 1, 6.23);
        let ok = format!("{head}       1       4       1       0\n{block}{rows}");
        let data = read_gate_schedules(&ok).unwrap();
        assert_eq!(data[&78]["Gate #1"].opening_at(1.0), 6.23);
        let short = format!("{head}       1       1       1       0\n{block}{rows}");
        assert!(read_gate_schedules(&short).is_err());
        let groups = format!("{head}       2       4       1       0\n{block}{rows}");
        assert!(read_gate_schedules(&groups).is_err());
        // HEC-RAS 6.6 writes 0 as the total; only its own header makes that total acceptable.
        let zero = format!("{head}       1       0       1       0\n{block}{rows}");
        assert!(read_gate_schedules(&zero).is_err());
        let data = read_gate_schedules(&format!("HEC-RAS 6.6 September 2024\n{zero}")).unwrap();
        assert_eq!(data[&78]["Gate #1"].opening_at(1.0), 6.23);
    }
}
