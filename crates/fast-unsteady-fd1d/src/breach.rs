//! User-entered structure breaches: the executable record, the growth of the opening and the
//! pipe flow. The 1D inline and lateral structures and the storage-to-2D connection share it.
//!
//! The growth rules were replayed against HEC-RAS 7.0.2 `Breaching Variables` rows of
//! BaldEagleDamBrk: width, bottom, side slope and top are bit for bit on every row of 1D p02,
//! p03, p08 and p11 and 2D p15 (inline, piping), and width and bottom on every row of 2D p17
//! (lateral, overtopping), except one pipe top of p03 that is one float32 step off.

use crate::structure_path::interpolate;
use std::ops::Range;

/// The capability and opt-in key of active breach data.
pub const KEY: &str = "plan.breach";

/// The plan's progression table holds at most this many points.
const MAX_POINTS: usize = 21;

/// Breach progression: the fraction of the final width reached at each fraction of the
/// formation time.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Table {
    points: [[f32; 2]; MAX_POINTS],
    len: usize,
}

impl Table {
    fn new(points: &[[f32; 2]]) -> Result<Self, String> {
        let ordered = points
            .windows(2)
            .all(|pair| pair[0][0] < pair[1][0] && pair[0][1] <= pair[1][1]);
        if !(2..=MAX_POINTS).contains(&points.len())
            || points[0] != [0.0; 2]
            || points[points.len() - 1] != [1.0; 2]
            || !ordered
        {
            return Err("unsupported breach progression table".into());
        }
        let mut table = Self {
            points: [[0.0; 2]; MAX_POINTS],
            len: points.len(),
        };
        table.points[..points.len()].copy_from_slice(points);
        Ok(table)
    }

    /// Whether the table is the two-point straight line.
    pub fn is_linear(&self) -> bool {
        self.len == 2
    }

    /// Interpolation from the upper knot in float32. The last interval extends past the end of
    /// the formation time: the step that reaches it overshoots, and the width is capped instead.
    fn at(&self, fraction: f32) -> f32 {
        let points = &self.points[..self.len];
        let i = points
            .partition_point(|point| point[0] <= fraction)
            .clamp(1, self.len - 1);
        let [[xl, yl], [xr, yr]] = [points[i - 1], points[i]];
        interpolate(xl, xr, fraction, yl, yr)
    }
}

/// One executable breach record of the boundary sidecar.
#[derive(Debug, Clone, Copy)]
pub struct Record {
    /// Schematic node of the structure, counted from 1.
    pub node: usize,
    /// Station of the breach centerline along the structure.
    pub station: f32,
    pub pipe_coefficient: f32,
    pub weir_coefficient: f32,
    /// Starting elevation of a piping failure; `None` is an overtopping failure.
    pub pipe_center: Option<f32>,
    /// The second logical of the geometry row: true when the structure empties into a 2D area,
    /// false for inline structures and for lateral structures into a storage area.
    pub second_flag: bool,
    /// The thirteenth field of the first row: 2 for lateral structures into a 2D area, blank
    /// otherwise.
    pub lateral: bool,
    pub final_width: f32,
    pub final_invert: f32,
    pub left_slope: f32,
    pub right_slope: f32,
    pub trigger: f32,
    pub formation_seconds: f64,
    pub table: Table,
}

impl Record {
    /// The growth of this breach. `crest` is the crest elevation at the breach station, where an
    /// overtopping failure starts. An opening taller than wide grows at the rate of its height;
    /// the width stops at its final value (two derived HEC-RAS 7.0.2 plans, 12 ft wide and 65 ft
    /// tall, piping and overtopping).
    pub fn growth(&self, crest: f32) -> Growth {
        Growth {
            extent: self.final_width.max(crest - self.final_invert),
            final_width: self.final_width,
            final_invert: self.final_invert,
            left_slope: self.left_slope,
            right_slope: self.right_slope,
            trigger: self.trigger,
            formation_seconds: self.formation_seconds,
            piping: self.pipe_center.is_some(),
            start: self.pipe_center.unwrap_or(crest),
            table: self.table,
        }
    }
}

/// Parse the executable records of `Breach Data`. No section or a count of zero gives none.
/// Controls outside the verified forms are errors. The HDF group alone lists authored names,
/// widths and slopes, including unresolved names.
pub fn read_records(sidecar: &str) -> Result<Vec<Record>, String> {
    let mut lines = sidecar.lines();
    if !lines.any(|line| line.trim() == "Breach Data") {
        return Ok(Vec::new());
    }
    let count = lines
        .next()
        .and_then(|line| line.trim().parse::<usize>().ok())
        .ok_or("invalid count in Breach Data")?;
    let mut records = Vec::new();
    for _ in 0..count {
        let mut row = || lines.next().ok_or("truncated Breach Data record");
        let identity = fields::<14>(row()?)?;
        let geometry = fields::<8>(row()?)?;
        let timing = fields::<11>(row()?)?;
        let [points] = fields::<1>(row()?)?;
        let points: usize = points.parse().map_err(|_| "invalid breach table count")?;
        if !(2..=MAX_POINTS).contains(&points) {
            return Err("unsupported breach progression table".into());
        }
        let mut values = Vec::with_capacity(2 * points);
        while values.len() < 2 * points {
            let row = row()?;
            if !row.is_ascii() || row.is_empty() || row.len() % 8 != 0 {
                return Err("invalid fixed-width Breach Data record".into());
            }
            for at in (0..row.len()).step_by(8) {
                values.push(number(row[at..at + 8].trim())?);
            }
        }
        let (points, rest) = values.as_chunks::<2>();
        if !rest.is_empty() || 2 * points.len() != values.len() {
            return Err("invalid breach progression table".into());
        }
        // These fields select user-entered geometry, a water-surface trigger and the default
        // growth ratio.
        if identity[3..8] != ["T", "F", "", "", ""]
            || identity[9..12] != ["0", "T", "T"]
            || !matches!(identity[12], "" | "2")
            || identity[13] != "0"
            || !geometry[2].is_empty()
            || !matches!(geometry[5], "T" | "F")
            || !matches!(geometry[6], "T" | "F")
            || geometry[7] != "1"
            || timing[4..] != ["T", "F", "F", "", "", "F", "F"]
            || number(timing[1])? != 0.0
        {
            return Err("unsupported breach controls or progression".into());
        }
        let left_slope = number(geometry[3])?;
        let right_slope = number(geometry[4])?;
        let record = Record {
            node: identity[0]
                .parse()
                .map_err(|_| "invalid breach node pointer")?,
            station: number(identity[1])?,
            pipe_coefficient: number(identity[2])?,
            weir_coefficient: number(identity[8])?,
            pipe_center: match geometry[5] {
                "T" => Some(number(timing[3])?),
                _ if timing[3].is_empty() => None,
                _ => return Err("overtopping breach with a pipe elevation".into()),
            },
            second_flag: geometry[6] == "T",
            lateral: identity[12] == "2",
            final_width: number(geometry[0])?,
            final_invert: number(geometry[1])?,
            left_slope,
            right_slope,
            trigger: number(timing[0])?,
            formation_seconds: 3600.0 * f64::from(number(timing[2])?),
            table: Table::new(points)?,
        };
        if record.node == 0
            || record.station < 0.0
            || record.final_width <= 0.0
            || left_slope < 0.0
            || right_slope < 0.0
            || record.weir_coefficient <= 0.0
            || record.formation_seconds <= 0.0
            // A pipe centred on the final invert (BaldEagleDamBrk p01, Upper Levee) grows up from
            // it from the first step.
            || record.pipe_center.is_some_and(|center| {
                !(record.pipe_coefficient > 0.0 && record.pipe_coefficient <= 1.0)
                    || center < record.final_invert
                    || record.trigger <= center
            })
        {
            return Err("unsupported breach geometry or timing".into());
        }
        records.push(record);
    }
    if count > 0 && lines.next().map(str::trim) != Some("Hydrograph Data") {
        return Err("unsupported breach controls or progression".into());
    }
    Ok(records)
}

fn fields<const N: usize>(row: &str) -> Result<[&str; N], String> {
    if !row.is_ascii() || row.len() != N * 8 {
        return Err("invalid fixed-width Breach Data record".into());
    }
    Ok(std::array::from_fn(|i| row[i * 8..(i + 1) * 8].trim()))
}

fn number(field: &str) -> Result<f32, String> {
    field
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("invalid Breach Data number {field:?}"))
}

/// The breach opening during one computation step. A pipe has a `top`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Opening {
    pub width: f32,
    pub bottom: f32,
    pub left_slope: f32,
    pub right_slope: f32,
    pub top: Option<f32>,
}

/// How a breach grows from its trigger to its final shape.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Growth {
    /// The larger of the final width and the final height, which sets the growth rate.
    extent: f32,
    pub final_width: f32,
    pub final_invert: f32,
    pub left_slope: f32,
    pub right_slope: f32,
    pub trigger: f32,
    pub formation_seconds: f64,
    piping: bool,
    /// The pipe's starting elevation, or the crest at the station of an overtopping breach.
    start: f32,
    table: Table,
}

/// The accepted growth state of one breach.
#[derive(Debug, Clone, Copy, Default)]
pub struct Progress {
    /// Elapsed seconds at which the breach started.
    pub started_at: Option<f64>,
    /// The start of the last step a 1D structure tested the trigger in.
    tested_step: Option<f64>,
    step_start: Option<f64>,
    opening: Option<Opening>,
    /// The growth so far, before the width stops at its final value.
    reached: f32,
    lower_offset: f32,
    open_growth: Option<OpenGrowth>,
}

impl Progress {
    pub fn opening(&self) -> Option<Opening> {
        self.opening
    }
}

#[derive(Debug, Clone, Copy)]
struct OpenGrowth {
    invert_rate: f32,
    left_slope_rate: f32,
    right_slope_rate: f32,
}

impl Growth {
    /// The growth rate with the crest at `crest`, for a caller that reads the record first.
    pub fn with_crest(self, crest: f32) -> Self {
        Self {
            extent: self.final_width.max(crest - self.final_invert),
            ..self
        }
    }

    #[cfg(test)]
    pub(crate) fn table(&self) -> Table {
        self.table
    }

    pub(crate) fn is_piping(&self) -> bool {
        self.piping
    }

    /// Advance a copy of accepted state. A rejected time step cannot trigger a breach.
    pub fn trial(
        &self,
        previous: Progress,
        elapsed: f64,
        step_start: f64,
        headwater: f32,
    ) -> (Progress, Option<Opening>) {
        self.trial_under(previous, elapsed, step_start, headwater, f32::INFINITY)
    }

    /// [`Self::trial`] under a crest at `crest`: a pipe also opens in the step in which its last
    /// top plus the whole growth of the step reaches the crest, however deep the crest lies under
    /// water. Read off HEC-RAS 7.0.2 on five slow pipes of derived Chippewa_2D p02, whose top
    /// itself was still up to 0.15 ft below the crest when they opened. A top that would pass the
    /// crest stays at it, and the bottom takes the rest of the growth (same plan, pipes that open
    /// in their first step).
    pub fn trial_under(
        &self,
        previous: Progress,
        elapsed: f64,
        step_start: f64,
        headwater: f32,
        crest: f32,
    ) -> (Progress, Option<Opening>) {
        let mut state = previous;
        if state.started_at.is_none() && elapsed > 0.0 && headwater >= self.trigger {
            // The water level just used for assembly belongs to the start of
            // the current fixed computation step.
            state.started_at = Some(step_start);
        }
        let Some(start) = state.started_at else {
            return (state, None);
        };
        // Reassembly at the same computation time uses the same breach geometry.
        if state.step_start == Some(step_start) {
            return (state, state.opening);
        }
        let hours = self.formation_seconds as f32 / 3600.0;
        let initial_hour = (start / 3600.0) as f32;
        let current_hour = (step_start / 3600.0) as f32;
        let step_hours = (elapsed - step_start) as f32 / 3600.0;
        let end_hour = initial_hour + hours;
        let opening = if current_hour >= end_hour {
            Opening {
                width: self.final_width,
                bottom: self.final_invert,
                left_slope: self.left_slope,
                right_slope: self.right_slope,
                top: None,
            }
        } else {
            let start_fraction = (current_hour - initial_hour) / hours;
            let end_fraction = start_fraction + step_hours / hours;
            let reached = self.table.at(start_fraction);
            let erosion_hours = (self.table.at(end_fraction) - reached) * hours;
            let growth_inc = (self.extent / hours) * erosion_hours;
            state.reached += growth_inc;
            let width = state.reached.min(self.final_width);
            if !self.piping {
                // The bottom falls from the crest as fast as the opening widens, with the final
                // side slopes from the start.
                state.lower_offset += growth_inc;
                Opening {
                    width,
                    bottom: (self.start - state.lower_offset).max(self.final_invert),
                    left_slope: self.left_slope,
                    right_slope: self.right_slope,
                    top: None,
                }
            } else if let Some(growth) = state.open_growth {
                state.lower_offset += growth.invert_rate * erosion_hours;
                let [previous_left, previous_right] = state.opening.map_or([0.0; 2], |opening| {
                    [opening.left_slope, opening.right_slope]
                });
                Opening {
                    width,
                    bottom: (self.start - state.lower_offset).max(self.final_invert),
                    left_slope: (previous_left + growth.left_slope_rate * erosion_hours)
                        .min(self.left_slope),
                    right_slope: (previous_right + growth.right_slope_rate * erosion_hours)
                        .min(self.right_slope),
                    top: None,
                }
            } else {
                let last_top = state.opening.and_then(|opening| opening.top);
                let reach = last_top.unwrap_or(self.start) + growth_inc;
                state.lower_offset += 0.5 * growth_inc;
                let bottom = self.start - state.lower_offset;
                // The pipe grows evenly about its center until the bottom reaches its final
                // elevation; from then on all the growth goes to the top.
                let (bottom, top) = if bottom < self.final_invert {
                    (self.final_invert, self.final_invert + state.reached)
                } else {
                    (bottom, self.start + state.lower_offset)
                };
                let (bottom, top) = if top > crest {
                    let bottom = (crest - state.reached).max(self.final_invert);
                    state.lower_offset = self.start - bottom;
                    (bottom, crest)
                } else {
                    (bottom, top)
                };
                let top = if top >= headwater || reach >= crest {
                    let remaining = hours * (1.0 - reached);
                    state.open_growth = Some(OpenGrowth {
                        invert_rate: (bottom - self.final_invert) / remaining,
                        left_slope_rate: self.left_slope / remaining,
                        right_slope_rate: self.right_slope / remaining,
                    });
                    None
                } else {
                    Some(top)
                };
                Opening {
                    width,
                    bottom,
                    left_slope: 0.0,
                    right_slope: 0.0,
                    top,
                }
            }
        };
        state.opening = Some(opening);
        state.step_start = Some(step_start);
        (state, state.opening)
    }

    /// Advance the state of a fixed-step 1D structure for the step that ends at `hour` and lasts
    /// `dt` seconds. HEC-RAS does not start a breach in the first step, even when the starting
    /// stage is at the trigger (BaldEagleDamBrk p02). Only the first assembly of a step tests the
    /// trigger, so the stage is the accepted one at the start of the step and never a later
    /// iterate (p03 and p07 start 20 s early otherwise).
    pub(crate) fn advance(
        &self,
        progress: &mut Progress,
        hour: f32,
        dt: f32,
        headwater: f32,
    ) -> Option<Opening> {
        let end = (f64::from(hour) * 3600.0).round();
        let begin = end - f64::from(dt);
        if begin <= 0.0 {
            return None;
        }
        if progress.started_at.is_none() && progress.tested_step.replace(begin) == Some(begin) {
            return None;
        }
        let (state, opening) = self.trial(*progress, end, begin, headwater);
        *progress = state;
        opening
    }
}

/// Discharge, flow area and slopes of a pipe opening of elevation `top`. Below 1.25 pipe heights
/// the orifice law blends into a weir whose coefficient is first scaled by
/// `correction(depth, tail_depth)`. The first slope is the stage derivative on the headwater, the
/// second the orifice part of it. `pow` is the caller's float32 power function: the 1D and 2D
/// solvers round it differently.
#[allow(clippy::too_many_arguments)]
pub fn pipe_discharge(
    opening: Opening,
    top: f32,
    hw: f32,
    tw: f32,
    [pipe_coefficient, weir_coefficient]: [f32; 2],
    two_g: f32,
    pow: impl Fn(f32, f32) -> f32,
    correction: impl FnOnce(f32, f32) -> f32,
) -> (f32, f32, [f32; 2]) {
    let depth = (hw - opening.bottom).max(0.0);
    if depth == 0.0 || hw <= tw {
        return (0.0, 0.0, [0.0; 2]);
    }
    let height = top - opening.bottom;
    let area = opening.width * height;
    let orifice_head = (hw - (0.5 * (opening.bottom + top)).max(tw)).max(0.0);
    let orifice = pipe_coefficient * area * pow(two_g * orifice_head, 0.5);
    let blend = ((depth / height - 1.0) / 0.25).clamp(0.0, 1.0);
    let orifice_slope = 0.5 * orifice / orifice_head.max(0.001);
    if blend == 1.0 {
        return (orifice, area, [orifice_slope; 2]);
    }
    let orifice_part = orifice_slope * blend;
    let tail_depth = (tw - opening.bottom).max(0.0);
    let power = pow(depth, 1.5);
    // The coefficient is corrected first, then scaled by width and head: with this order
    // all 38 piping rows of BaldEagle p19 match the HEC-RAS 7.0.2 Breach Flow bit for bit.
    let pipe_weir = ((weir_coefficient * correction(depth, tail_depth)) * opening.width) * power;
    (
        pipe_weir + blend * (orifice - pipe_weir),
        area,
        [
            orifice_part + 1.5 * pipe_weir / depth * (1.0 - blend),
            orifice_part,
        ],
    )
}

/// A crest with an open breach cut into it, as ordered `[station, elevation]` spans.
#[derive(Debug, Clone)]
pub(crate) struct CutCrest {
    pub(crate) spans: Vec<[[f32; 2]; 2]>,
    /// The spans that belong to the breach.
    pub(crate) breach: Range<usize>,
}

/// Cut an open breach about `station` into the crest `spans`. Each side slope rises from the
/// breach bottom until it meets the crest. `None` when it meets no span, or when a gap in the
/// crest (a gate bay) lies inside the cut.
pub(crate) fn cut_crest(
    spans: &[[[f32; 2]; 2]],
    station: f32,
    opening: Opening,
) -> Option<CutCrest> {
    let half = 0.5 * opening.width;
    // Where the side that leaves the bottom toward `sign` meets the crest.
    let meet = |sign: f32| {
        let slope = if sign < 0.0 {
            opening.left_slope
        } else {
            opening.right_slope
        };
        let toe = station + sign * half;
        let rim = |&[[x0, z0], [x1, z1]]: &[[f32; 2]; 2]| {
            if x1 <= x0 {
                return None;
            }
            let grade = (z1 - z0) / (x1 - x0);
            let x = if grade == 0.0 {
                station + sign * (half + slope * (z0 - opening.bottom))
            } else {
                let level = z0 + grade * (toe - x0);
                toe + sign * (slope * (level - opening.bottom)) / (1.0 - sign * slope * grade)
            };
            let outside = (x - toe) * sign >= 0.0;
            (outside && x0 <= x && x <= x1).then_some([x, z0 + grade * (x - x0)])
        };
        if sign < 0.0 {
            spans.iter().rev().find_map(rim)
        } else {
            spans.iter().find_map(rim)
        }
    };
    let (left, right) = (meet(-1.0)?, meet(1.0)?);
    let mut covered = left[0];
    for &[[x0, _], [x1, _]] in spans {
        if x1 > covered && covered < right[0] {
            if x0 > covered {
                return None;
            }
            covered = x1;
        }
    }
    let wide = |span: &[[f32; 2]; 2]| span[1][0] > span[0][0];
    let toes = [station - half, station + half].map(|x| [x, opening.bottom]);
    let mut cut: Vec<_> = spans
        .iter()
        .filter(|span| span[0][0] < left[0])
        .map(|&[a, b]| if b[0] > left[0] { [a, left] } else { [a, b] })
        .filter(wide)
        .collect();
    let first = cut.len();
    cut.extend(
        [[left, toes[0]], toes, [toes[1], right]]
            .into_iter()
            .filter(wide),
    );
    let breach = first..cut.len();
    cut.extend(
        spans
            .iter()
            .filter(|span| span[1][0] > right[0])
            .map(|&[a, b]| if a[0] < right[0] { [right, b] } else { [a, b] })
            .filter(wide),
    );
    Some(CutCrest { spans: cut, breach })
}

/// The crest elevation at `station`, or `None` outside the spans.
pub(crate) fn crest_at(spans: &[[[f32; 2]; 2]], station: f32) -> Option<f32> {
    spans
        .iter()
        .find(|[a, b]| a[0] < b[0] && a[0] <= station && station <= b[0])
        .map(|&[[x0, z0], [x1, z1]]| interpolate(x0, x1, station, z0, z1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(rows: &[&[&str]]) -> String {
        rows.iter()
            .map(|row| {
                let row: String = row.iter().map(|field| format!("{field:>8}")).collect();
                row + "\n"
            })
            .collect()
    }

    fn inline() -> String {
        let table = [
            "0", "0", ".05", ".006", ".1", ".024", ".15", ".054", ".2", ".095", ".25", ".146",
            ".3", ".206", ".35", ".273", ".4", ".345", ".45", ".422", ".5", ".5", ".55", ".578",
            ".6", ".655", ".65", ".727", ".7", ".794", ".75", ".854", ".8", ".905", ".85", ".946",
            ".9", ".976", ".95", ".994", "1", "1",
        ];
        record(&[
            &[
                "12", "5250", ".5", "T", "F", "", "", "", "2.6", "0", "T", "T", "", "0",
            ],
            &["361", "585", "", ".5", ".5", "T", "F", "1"],
            &["676.8", "0.", ".8", "620", "T", "F", "F", "", "", "F", "F"],
            &["21"],
            &table[..10],
            &table[10..20],
            &table[20..30],
            &table[30..40],
            &table[40..],
        ])
    }

    fn lateral() -> String {
        record(&[
            &[
                "39", "2700", ".5", "T", "F", "", "", "", "2.6", "0", "T", "T", "2", "0",
            ],
            &["300", "560", "", ".1", ".1", "F", "T", "1"],
            &["573.1", "0.", "2", "", "T", "F", "F", "", "", "F", "F"],
            &["2"],
            &["0", "0", "1", "1"],
        ])
    }

    fn sidecar(records: &[String]) -> String {
        format!(
            "Breach Data\n{:>8}\n{}Hydrograph Data\n",
            records.len(),
            records.concat()
        )
    }

    #[test]
    fn several_records_are_read_in_order() {
        let records = read_records(&sidecar(&[lateral(), inline()])).unwrap();
        let [weir, dam] = records.as_slice() else {
            panic!("expected two records");
        };
        assert_eq!((weir.node, dam.node), (39, 12));
        assert!(weir.lateral && weir.second_flag && weir.pipe_center.is_none());
        assert!(!dam.lateral && !dam.second_flag);
        assert_eq!(dam.pipe_center, Some(620.0));
        assert!(weir.table.is_linear() && !dam.table.is_linear());
        assert_eq!(dam.table.at(0.5), 0.5);
        assert!((dam.table.at(0.725) - 0.824).abs() < 1e-6);
    }

    #[test]
    fn controls_outside_the_verified_forms_are_refused() {
        assert!(read_records("title\n").unwrap().is_empty());
        let none = read_records("Breach Data\n       0\nHydrograph Data\n");
        assert!(none.unwrap().is_empty());
        let good = sidecar(&[inline()]);
        assert!(read_records(&good).is_ok());
        for bad in [
            good.replace("Hydrograph Data", "       1       1"),
            // A time trigger, negative side slopes, a falling table and a low trigger.
            good.replace("     620       T       F", "     620       F       T"),
            good.replace("      .5      .5       T", "     -.1      .5       T"),
            good.replace("      .5      .5       T", "      .5     -.1       T"),
            good.replace("     .75    .854", "     .75    .754"),
            good.replace("   676.8", "     600"),
            sidecar(&[lateral().replace("       2              ", "       2     560      ")]),
        ] {
            assert_ne!(bad, good);
            assert!(read_records(&bad).is_err(), "{bad}");
        }
        // Unequal non-negative side slopes are read in [left, right] order.
        let unequal =
            read_records(&good.replace("      .5      .5       T", "     .25     .75       T"))
                .unwrap();
        assert_eq!(
            (unequal[0].left_slope, unequal[0].right_slope),
            (0.25, 0.75)
        );
        let zero_left =
            read_records(&good.replace("      .5      .5       T", "       0      .6       T"))
                .unwrap();
        assert_eq!(
            (zero_left[0].left_slope, zero_left[0].right_slope),
            (0.0, 0.6)
        );
    }

    /// BaldEagleDamBrk 2D p17, HEC-RAS 7.0.2, one-minute rows from 180,840 s.
    #[test]
    fn overtopping_growth_matches_the_native_rows() {
        let record = read_records(&sidecar(&[lateral()])).unwrap()[0];
        let growth = record.growth(573.7345);
        let mut progress = Progress::default();
        assert!(
            growth
                .advance(&mut progress, 180_780.0 / 3600.0, 60.0, 573.09)
                .is_none()
        );
        let native = [
            ["2.499997615814209", "571.2344970703125"],
            ["4.999995231628418", "568.7344970703125"],
            ["7.499992847442627", "566.2344970703125"],
            ["9.999990463256836", "563.7344970703125"],
            ["12.499988555908203", "561.2344970703125"],
            ["14.99998664855957", "560"],
        ];
        for (step, row) in native.into_iter().enumerate() {
            let [width, bottom] = row.map(|value| value.parse::<f32>().unwrap());
            let end = 180_840.0 + 60.0 * step as f32;
            let opening = growth
                .advance(&mut progress, end / 3600.0, 60.0, 573.101)
                .unwrap();
            assert_eq!([opening.width, opening.bottom], [width, bottom]);
            assert_eq!(
                (opening.left_slope, opening.right_slope, opening.top),
                (0.1, 0.1, None)
            );
        }
        assert_eq!(progress.started_at, Some(180_780.0));
    }

    /// A breach 12 ft wide and 65 ft tall in BaldEagleDamBrk p05, HEC-RAS 7.0.2, 20 s rows: it
    /// grows 65 ft in an hour, and the pipe opens in the step that brings its top past the pool.
    #[test]
    fn a_tall_breach_grows_at_the_rate_of_its_height() {
        let pipe = record(&[
            &[
                "12", "5250", ".5", "T", "F", "", "", "", "2.6", "0", "T", "T", "", "0",
            ],
            &["12", "618", "", ".5", ".5", "T", "F", "1"],
            &["630.2", "0.", "1", "624", "T", "F", "F", "", "", "F", "F"],
            &["2"],
            &["0", "0", "1", "1"],
        ]);
        let growth = read_records(&sidecar(&[pipe])).unwrap()[0].growth(683.0);
        let mut progress = Progress::default();
        let rows: Vec<Opening> = (0..35)
            .map(|step| {
                let end = 95_720.0 + 20.0 * step as f32;
                growth
                    .advance(&mut progress, end / 3600.0, 20.0, 630.2)
                    .unwrap()
            })
            .collect();
        let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-3, "{a} {b}");
        for (step, width, bottom, top) in [
            (0, 0.361_112_06, 623.819_46, 624.180_54),
            (10, 3.972_233, 622.013_85, 625.986_15),
            (22, 8.305_578, 619.847_2, 628.152_8),
        ] {
            near(rows[step].width, width);
            near(rows[step].bottom, bottom);
            near(rows[step].top.unwrap(), top);
        }
        assert!(rows[32].top.is_some());
        assert_eq!(
            (rows[33].top, rows[33].left_slope, rows[33].right_slope),
            (None, 0.0, 0.0)
        );
        assert_eq!((rows[34].width, rows[34].bottom), (12.0, 618.0));
        near(rows[34].left_slope, 0.003_401_366);
        near(rows[34].right_slope, 0.003_401_366);
    }

    #[test]
    fn a_breach_waits_for_the_second_step() {
        let growth = read_records(&sidecar(&[inline()])).unwrap()[0].growth(683.0);
        let mut progress = Progress::default();
        let mut step = |end: f32| growth.advance(&mut progress, end / 3600.0, 20.0, 680.0);
        assert!(step(0.0).is_none());
        assert!(step(20.0).is_none());
        assert!(step(40.0).is_some());
        assert_eq!(progress.started_at, Some(20.0));
    }

    #[test]
    fn a_later_iterate_does_not_start_the_breach() {
        let growth = read_records(&sidecar(&[inline()])).unwrap()[0].growth(683.0);
        let mut progress = Progress::default();
        let mut assemble =
            |end: f32, stage: f32| growth.advance(&mut progress, end / 3600.0, 20.0, stage);
        // The step ends above the trigger of 676.8 ft but starts below it.
        assert!(assemble(40.0, 676.7).is_none());
        assert!(assemble(40.0, 676.9).is_none());
        let first = assemble(60.0, 676.9);
        assert!(first.is_some());
        // Later iterates of the starting step keep its opening.
        assert_eq!(assemble(60.0, 676.7), first);
        assert_eq!(progress.started_at, Some(40.0));
    }

    #[test]
    fn a_pipe_grows_upward_once_its_bottom_is_final() {
        let growth = read_records(&sidecar(&[inline()])).unwrap()[0].growth(683.0);
        let mut progress = Progress::default();
        let (mut even, mut upward) = (0, 0);
        for step in 1..200 {
            let end = 1000.0 + 20.0 * step as f32;
            let opening = growth
                .advance(&mut progress, end / 3600.0, 20.0, 677.0)
                .unwrap();
            let Some(top) = opening.top else { break };
            if opening.bottom > 585.0 {
                assert!((top - 620.0 - (620.0 - opening.bottom)).abs() < 1e-3);
                even += 1;
            } else {
                assert_eq!(top, 585.0 + opening.width);
                upward += 1;
            }
        }
        assert!(even > 0 && upward > 0);
        let open = progress.opening().unwrap();
        assert_eq!(
            (open.top, open.left_slope, open.right_slope, open.bottom),
            (None, 0.0, 0.0, 585.0)
        );
    }

    /// The Upper Levee of stock BaldEagleDamBrk p01: a pipe centred on the 565 ft final invert,
    /// 200 ft wide in two hours. It grows straight up from the invert; one below it is refused.
    #[test]
    fn a_pipe_centred_on_the_final_invert_grows_up_from_it() {
        let levee = |center: &str| {
            record(&[
                &[
                    "6", "3200", ".5", "T", "F", "", "", "", "2.6", "0", "T", "T", "", "0",
                ],
                &["200", "565", "", ".5", ".5", "T", "T", "1"],
                &["572", "0.", "2", center, "T", "F", "F", "", "", "F", "F"],
                &["2"],
                &["0", "0", "1", "1"],
            ])
        };
        assert!(read_records(&sidecar(&[levee("564")])).is_err());
        let growth = read_records(&sidecar(&[levee("565")])).unwrap()[0].growth(580.0);
        let mut progress = Progress::default();
        for step in 1..=4 {
            let end = 144_000.0 + 5.0 * step as f32;
            let opening = growth
                .advance(&mut progress, end / 3600.0, 5.0, 572.5)
                .unwrap();
            assert_eq!(opening.bottom, 565.0);
            assert_eq!(opening.top, Some(565.0 + opening.width));
        }
    }

    #[test]
    fn the_cut_meets_level_and_sloping_crests() {
        let level = [
            [[0.0, 683.0], [100.0, 683.0]],
            [[100.0, 683.0], [6980.0, 683.0]],
        ];
        let opening = Opening {
            width: 20.0,
            bottom: 600.0,
            left_slope: 0.5,
            right_slope: 0.5,
            top: None,
        };
        let cut = cut_crest(&level, 5250.0, opening).unwrap();
        assert_eq!(cut.breach, 2..5);
        assert_eq!(cut.spans[1], [[100.0, 683.0], [5198.5, 683.0]]);
        assert_eq!(cut.spans[2], [[5198.5, 683.0], [5240.0, 600.0]]);
        assert_eq!(cut.spans[4], [[5260.0, 600.0], [5301.5, 683.0]]);
        assert_eq!(cut.spans[5], [[5301.5, 683.0], [6980.0, 683.0]]);

        let asymmetric = Opening {
            left_slope: 0.25,
            right_slope: 0.75,
            ..opening
        };
        let cut = cut_crest(&level, 5250.0, asymmetric).unwrap();
        assert_eq!(cut.breach, 2..5);
        assert_eq!(cut.spans[2], [[5219.25, 683.0], [5240.0, 600.0]]);
        assert_eq!(cut.spans[4], [[5260.0, 600.0], [5322.25, 683.0]]);

        let vertical_left = Opening {
            left_slope: 0.0,
            right_slope: 0.6,
            ..opening
        };
        let cut = cut_crest(&level, 5250.0, vertical_left).unwrap();
        assert_eq!(
            &cut.spans[cut.breach],
            &[
                [[5240.0, 600.0], [5260.0, 600.0]],
                [[5260.0, 600.0], [5309.8, 683.0]],
            ]
        );

        let vertical = Opening {
            left_slope: 0.0,
            right_slope: 0.0,
            ..opening
        };
        let cut = cut_crest(&level, 5250.0, vertical).unwrap();
        assert_eq!(
            &cut.spans[cut.breach],
            &[[[5240.0, 600.0], [5260.0, 600.0]]]
        );

        // A crest that falls one foot in ten: each side ends on both lines.
        let sloping = [[[0.0, 700.0], [1000.0, 600.0]]];
        let cut = cut_crest(&sloping, 500.0, asymmetric).unwrap();
        let ([xl, zl], [xr, zr]) = (cut.spans[1][0], cut.spans[3][1]);
        assert!((zl - (700.0 - 0.1 * xl)).abs() < 1e-3);
        assert!((zl - (600.0 + ((500.0 - xl) - 10.0) / 0.25)).abs() < 1e-3);
        assert!((zr - (700.0 - 0.1 * xr)).abs() < 1e-3);
        assert!((zr - (600.0 + ((xr - 500.0) - 10.0) / 0.75)).abs() < 1e-3);
    }

    #[test]
    fn unequal_side_slopes_grow_independently_for_piping_and_overtopping() {
        let over = lateral().replace("      .1      .1       F", "     .25     .75       F");
        let growth = read_records(&sidecar(&[over])).unwrap()[0].growth(573.7345);
        let mut progress = Progress::default();
        let opening = growth
            .advance(&mut progress, 180_840.0 / 3600.0, 60.0, 573.101)
            .unwrap();
        assert_eq!((opening.left_slope, opening.right_slope), (0.25, 0.75));

        let pipe = inline().replace("      .5      .5       T", "     .25     .75       T");
        let growth = read_records(&sidecar(&[pipe])).unwrap()[0].growth(683.0);
        let mut progress = Progress::default();
        let mut collapsed = false;
        let mut grew = false;
        for step in 1..400 {
            let end = 1000.0 + 20.0 * step as f32;
            let opening = growth
                .advance(&mut progress, end / 3600.0, 20.0, 677.0)
                .unwrap();
            if opening.top.is_some() {
                assert_eq!((opening.left_slope, opening.right_slope), (0.0, 0.0));
            } else if !collapsed {
                collapsed = true;
                assert_eq!((opening.left_slope, opening.right_slope), (0.0, 0.0));
            } else if opening.left_slope < 0.25 {
                grew = true;
                assert!((opening.right_slope - 3.0 * opening.left_slope).abs() < 1e-6);
            }
        }
        assert!(collapsed && grew);
        let done = progress.opening().unwrap();
        assert_eq!((done.left_slope, done.right_slope), (0.25, 0.75));
    }

    #[test]
    fn a_cut_past_the_crest_or_over_a_gate_bay_is_refused() {
        let opening = Opening {
            width: 20.0,
            bottom: 600.0,
            left_slope: 0.5,
            right_slope: 0.5,
            top: None,
        };
        let gap = [
            [[0.0, 683.0], [40.0, 683.0]],
            [[60.0, 683.0], [200.0, 683.0]],
        ];
        assert!(cut_crest(&gap, 50.0, opening).is_none());
        assert!(cut_crest(&gap, 190.0, opening).is_none());
        assert!(cut_crest(&gap, 120.0, opening).is_some());
        assert_eq!(crest_at(&gap, 50.0), None);
        assert_eq!(crest_at(&gap, 70.0), Some(683.0));
    }
}
