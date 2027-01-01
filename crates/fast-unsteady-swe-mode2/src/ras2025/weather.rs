//! Rain on the cells, as HEC-RAS 2025 0.1.0.5048-dev takes it from
//! `Boundary Conditions/Meteorology/Precipitation`.
//!
//! Rain is a rate in inches an hour, the same for every cell (`Constant`) or one raster cell for
//! each (`Gridded`): the one the cell's stored point falls in. A raster holds from its time to the
//! next one, the last to the end, and before the first there is no rain. A cell takes the mean rate
//! over a global step, over its whole plan area.
//!
//! **Which cells take it.** HEC-RAS 2025 chooses the faces that can carry water in a global step
//! before it looks up the rain of that step: those of a cell that has an open face, that a boundary
//! or a source touches, or that it rained on in the step before. A cell takes the rain of the step
//! when one of its faces is chosen. Rain that starts on dry ground far from water is therefore
//! missed for one global step, here as there. An attempt at a step that overdraws a cell can choose
//! more faces: see [`Shower::failed`]. [`Shower`] keeps these rules, and the ledger says how much
//! rain they left out. The separate first-step opt-in also wakes a cell on its current rain.

use std::collections::BTreeMap;

use fast_unsteady_bundle::hdf::{H5, Value};

use super::par::each;
use super::problem::{Mesh, OUTSIDE};
use crate::quarantine::Mode2Error;

const METEOROLOGY: &str = "Boundary Conditions/Meteorology";
/// The dataset a gridded input is read from, and the side of its square tiles.
const RASTER: &str = "Imported Raster";
const TILE: usize = 256;
/// The one raster value that HEC-RAS 2025 takes for "no data", which is no rain. The dataset's own
/// `NoData` attribute has no effect there.
const NO_DATA: f32 = -9999.0;
/// Inches an hour in feet a second.
const PER_INCH_HOUR: f64 = 12.0 * 3600.0;

fn bad(e: impl Into<String>) -> Mode2Error {
    Mode2Error::Input(e.into())
}

/// Rain rates in time: one value for every cell, or one for each raster cell in use.
#[derive(Debug, Clone, PartialEq)]
pub struct Rain {
    /// The column of each cell in [`Self::rate`].
    pub column: Vec<u32>,
    pub columns: usize,
    /// When each row starts, in ticks from the start of the plan.
    pub ticks: Vec<i64>,
    /// Rates in inches an hour, a row at a time.
    pub rate: Vec<f32>,
    /// Multiplies every rate. A raster has 1: HEC-RAS 2025 does not scale one.
    pub ratio: f64,
}

impl Rain {
    pub fn constant(cells: usize, rate: f32, ratio: f64) -> Self {
        Self {
            column: vec![0; cells],
            columns: 1,
            ticks: vec![i64::MIN],
            rate: vec![rate],
            ratio,
        }
    }

    /// Fails unless every cell has a column, the times rise and every rate is a finite number that
    /// is not negative.
    pub fn check(&self, cells: usize) -> Result<(), Mode2Error> {
        let fits = self.column.len() == cells
            && self.column.iter().all(|&c| (c as usize) < self.columns)
            && !self.ticks.is_empty()
            && self.ticks.len().checked_mul(self.columns) == Some(self.rate.len());
        if !fits {
            return Err(bad("the rain does not fit the mesh"));
        }
        if self.ticks.windows(2).any(|w| w[1] <= w[0]) {
            return Err(bad("the times of the rain do not rise"));
        }
        let sound = |x: f64| x >= 0.0 && x.is_finite();
        if let Some(r) = self.rate.iter().find(|r| !sound(f64::from(**r))) {
            return Err(bad(format!(
                "the rain holds the rate {r} in/hr: a rate is a finite number that is not negative"
            )));
        }
        if !sound(self.ratio) {
            return Err(bad(format!("the rain has the ratio {}", self.ratio)));
        }
        Ok(())
    }

    /// The mean rate of every column over `[from, from + length)` ticks, in ft/s.
    pub fn mean(&self, from: i64, length: i64, out: &mut Vec<f64>) {
        out.clear();
        out.resize(self.columns, 0.0);
        let to = from + length;
        // The row that holds at `from`, or the first one.
        let first = self.ticks.partition_point(|&t| t <= from).saturating_sub(1);
        for k in first..self.ticks.len() {
            let start = self.ticks[k].max(from);
            let end = self.ticks.get(k + 1).map_or(to, |&t| t.min(to));
            if self.ticks[k] >= to {
                break;
            }
            // A step inside one row takes the rate as it stands.
            let share = (end - start) as f64 / length as f64;
            let row = &self.rate[k * self.columns..][..self.columns];
            for (sum, &rate) in out.iter_mut().zip(row) {
                *sum += f64::from(rate) * share;
            }
        }
        for rate in out {
            *rate = *rate * self.ratio / PER_INCH_HOUR;
        }
    }
}

/// The attributes of a weather input.
struct Input<'a> {
    name: &'a str,
    attrs: BTreeMap<String, Value>,
}

impl Input<'_> {
    fn number(&self, attr: &str) -> Result<f64, Mode2Error> {
        self.attrs
            .get(attr)
            .and_then(Value::as_f64)
            .ok_or_else(|| bad(format!("Meteorology/{}: no number {attr}", self.name)))
    }
    fn text(&self, attr: &str) -> Result<&str, Mode2Error> {
        self.attrs
            .get(attr)
            .and_then(Value::as_text)
            .map(str::trim)
            .ok_or_else(|| bad(format!("Meteorology/{}: no text {attr}", self.name)))
    }
    fn enabled(&self) -> bool {
        self.attrs
            .get("Enabled")
            .and_then(Value::as_i64)
            .unwrap_or(1)
            != 0
    }
    /// Whether it is on and anything but a constant zero.
    fn acts(&self) -> Result<bool, Mode2Error> {
        if !self.enabled() {
            return Ok(false);
        }
        if self.text("Spatial Data Type")? != "Constant" {
            return Ok(true);
        }
        let parts: &[&str] = if self.name == "Wind" {
            &["Vx", "Vy"]
        } else {
            &["Constant"]
        };
        for part in parts {
            if self.number(part)? != 0.0 {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// Reads the weather of a run file: the rain, if any falls. Every other input that would act is
/// refused by name, wind and evapotranspiration among them, though HEC-RAS 2025 0.1.0.5048-dev
/// takes both without a word and does nothing with them.
pub fn load(h: &H5, mesh: &Mesh, start: i64) -> Result<Option<Rain>, Mode2Error> {
    let (groups, _) = h.members(METEOROLOGY).map_err(bad)?;
    let mut rain = None;
    for name in &groups {
        // These act only through wind and evaporation.
        if ["Air Density", "Air Pressure", "Air Temperature", "Humidity"].contains(&name.as_str()) {
            continue;
        }
        let path = format!("{METEOROLOGY}/{name}");
        let input = Input {
            name,
            attrs: h.attrs(&path).map_err(bad)?,
        };
        if name == "Precipitation" {
            rain = precipitation(h, &path, &input, mesh, start)?;
        } else if input.acts()? {
            return Err(bad(format!("Meteorology/{name} is on; it is not modelled")));
        }
    }
    Ok(rain)
}

fn precipitation(
    h: &H5,
    path: &str,
    input: &Input,
    mesh: &Mesh,
    start: i64,
) -> Result<Option<Rain>, Mode2Error> {
    if !input.enabled() {
        return Ok(None);
    }
    let kind = input.text("Spatial Data Type")?;
    let ratio = input
        .attrs
        .get("Ratio")
        .map_or(Ok(1.0), |_| input.number("Ratio"))?;
    let rain = match kind {
        "Constant" => Rain::constant(mesh.nc, input.number("Constant")? as f32, ratio),
        "Gridded" => {
            if let Ok(place) = input.text("Grid Data Location")
                && place != "Local"
            {
                return Err(bad(format!(
                    "Meteorology/Precipitation: its grid is {place:?}; only one stored in the \
                     file is read"
                )));
            }
            let mut rain = grid(h, &format!("{path}/{RASTER}"), mesh, start)?;
            // HEC-RAS 2025 scales no raster, but a ratio of zero turns it off.
            if ratio == 0.0 {
                rain.ratio = 0.0;
            }
            rain
        }
        other => {
            return Err(bad(format!(
                "Meteorology/Precipitation: the data type {other:?} is not modelled; \"Constant\" \
                 and \"Gridded\" are"
            )));
        }
    };
    rain.check(mesh.nc)
        .map_err(|e| bad(format!("Meteorology/Precipitation: {}", text_of(&e))))?;
    let falls = rain.ratio > 0.0 && rain.rate.iter().any(|r| *r > 0.0);
    Ok(falls.then_some(rain))
}

fn text_of(e: &Mode2Error) -> String {
    match e {
        Mode2Error::Input(what) => what.clone(),
        other => other.to_string(),
    }
}

/// Reads the raster cells the mesh's cells fall in. The dataset has a row for each time and, along
/// it, one 256 x 256 tile after another, by rows from the upper left corner, each also by rows.
fn grid(h: &H5, path: &str, mesh: &Mesh, start: i64) -> Result<Rain, Mode2Error> {
    let wrong = |what: String| bad(format!("{path}: {what}"));
    let input = Input {
        name: "Precipitation/Imported Raster",
        attrs: h.attrs(path).map_err(bad)?,
    };
    let stored = input.text("Storage Configuration")?;
    if stored != "Tiled" {
        return Err(wrong(format!(
            "its storage is {stored:?}; only \"Tiled\" is read"
        )));
    }
    let ticks = match input.attrs.get("Times") {
        Some(Value::Ints(t)) => t.clone(),
        Some(Value::Int(t)) => vec![*t],
        _ => return Err(wrong("its Times are not whole numbers of ticks".into())),
    };
    // The times are of the calendar, like the plan's start.
    let ticks: Vec<i64> = ticks
        .iter()
        .map(|t| t.checked_sub(start))
        .collect::<Option<_>>()
        .ok_or_else(|| wrong("a time is out of range".into()))?;
    let count = |name: &str| -> Result<usize, Mode2Error> {
        let n = input.number(name)?;
        if n >= 1.0 && n.fract() == 0.0 && n < f64::from(i32::MAX) {
            Ok(n as usize)
        } else {
            Err(wrong(format!("{name} is {n}")))
        }
    };
    let (rows, cols) = (count("Raster Rows")?, count("Raster Cols")?);
    let (left, top) = (input.number("Raster Left")?, input.number("Raster Top")?);
    let side = input.number("Raster Cellsize")?;
    if !(side > 0.0 && side.is_finite() && left.is_finite() && top.is_finite()) {
        return Err(wrong(format!("cells of {side} from ({left}, {top})")));
    }
    let across = cols.div_ceil(TILE);
    let width = rows.div_ceil(TILE) * across * TILE * TILE;
    let (shape, values) = h.f32_values(path).map_err(bad)?;
    if shape != [ticks.len() as u64, width as u64] {
        return Err(wrong(format!(
            "shape {shape:?}, expected {} times of {width} values",
            ticks.len()
        )));
    }
    let mut columns: BTreeMap<usize, u32> = BTreeMap::new();
    let mut place = Vec::with_capacity(mesh.nc);
    for (c, p) in mesh.centre.iter().enumerate() {
        let (col, row) = (
            ((p[0] - left) / side).floor(),
            ((top - p[1]) / side).floor(),
        );
        if !(col >= 0.0 && row >= 0.0 && col < cols as f64 && row < rows as f64) {
            return Err(wrong(format!(
                "cell {c} at ({}, {}) is outside it; HEC-RAS 2025 stops on such a raster",
                p[0], p[1]
            )));
        }
        let (col, row) = (col as usize, row as usize);
        let tile = row / TILE * across + col / TILE;
        let at = tile * TILE * TILE + row % TILE * TILE + col % TILE;
        columns.insert(at, 0);
        place.push(at);
    }
    for (k, slot) in columns.values_mut().enumerate() {
        *slot = k as u32;
    }
    let mut rate = Vec::with_capacity(ticks.len() * columns.len());
    for k in 0..ticks.len() {
        rate.extend(columns.keys().map(|at| {
            let v = values.get(k * width + at);
            if v == NO_DATA { 0.0 } else { v }
        }));
    }
    drop(values);
    h.release(path);
    Ok(Rain {
        column: place.iter().map(|at| columns[at]).collect(),
        columns: columns.len(),
        ticks,
        rate,
        ratio: 1.0,
    })
}

/// Values one sum of the ledger takes together: see [`sum_in_blocks`].
const BLOCK: usize = 256;

fn add(sum: [f64; 2], x: &[f64; 2]) -> [f64; 2] {
    [sum[0] + x[0], sum[1] + x[1]]
}

/// Sums pairs in blocks of [`BLOCK`], then the sums in blocks, down to one. The bits do not depend
/// on who takes which block, so threads and a device get the same ones.
fn sum_in_blocks(mut sums: Vec<[f64; 2]>) -> [f64; 2] {
    while sums.len() > 1 {
        sums = sums
            .chunks(BLOCK)
            .map(|b| b.iter().fold([0.0; 2], add))
            .collect();
    }
    sums.first().copied().unwrap_or_default()
}

/// The rain of the global step at hand, and which faces and cells take part in it.
#[derive(Debug, Clone, Default)]
pub(super) struct Shower {
    /// Beyond the reference scheme, wake cells on rain in this attempt as well.
    pub first_step_dry_rain: bool,
    /// Mean rate of each column over the step, ft/s.
    mean: Vec<f64>,
    /// Flow of rain onto each cell over the step at hand, ft3/s, whether or not the cell takes it.
    pub falls: Vec<f64>,
    /// What each cell takes of it.
    pub flow: Vec<f64>,
    /// Cells that a boundary line touches, which always take part.
    touched: Vec<bool>,
    /// The same and those it rained on in the step before.
    fixed: Vec<bool>,
    /// Faces that can carry water, each as last found before it moved.
    stirs: Vec<bool>,
    /// Flags stay up, once an attempt at the step has failed.
    keep: bool,
    /// Every cell of the mesh.
    every: Vec<u32>,
}

/// The rates used in an attempt, indexed by raster column or by physical cell.
pub(super) enum Rates<'a> {
    Columns(&'a [u32]),
    PerCell(&'a [f64]),
}

struct Mapped<'a> {
    column: &'a [u32],
    mean: &'a [f64],
}

impl Shower {
    pub fn new(m: &Mesh, touched: &[u32]) -> Self {
        let mut flags = vec![false; m.nc];
        for &c in touched {
            flags[c as usize] = true;
        }
        Self {
            first_step_dry_rain: false,
            mean: Vec::new(),
            falls: vec![0.0; m.nc],
            flow: vec![0.0; m.nc],
            fixed: flags.clone(),
            touched: flags,
            stirs: vec![false; m.nf],
            keep: false,
            every: (0..m.nc as u32).collect(),
        }
    }

    /// Before the first attempt at a global step: notes where it rained in the step before, and
    /// finds the faces that can carry water. `active` holds every cell that can take part.
    pub fn begin(&mut self, m: &Mesh, grain: usize, active: &[u32], faces: &[u32], area: &[f64]) {
        let (falls, touched) = (&self.falls, &self.touched);
        each(grain, active, &mut self.fixed[..], |c, i, fixed| {
            fixed[i] = touched[c] || falls[c] > 0.0;
        });
        self.stirs.fill(false);
        self.keep = false;
        self.wake(m, grain, faces, area);
    }

    /// Finds which faces of a list can carry water in the local step at hand: those of a cell that
    /// has an open face, that a boundary touches, or that it rained on in the global step before.
    pub fn wake(&mut self, m: &Mesh, grain: usize, faces: &[u32], area: &[f64]) {
        let mut flags = std::mem::take(&mut self.stirs);
        let shower = &*self;
        each(grain, faces, &mut flags[..], |f, i, stirs| {
            let (a, b) = (m.a[f] as usize, m.b[f]);
            stirs[i] = shower.keep && stirs[i]
                || shower.awake(m, a, area)
                || (b != OUTSIDE && shower.awake(m, b as usize, area));
        });
        self.stirs = flags;
    }

    /// Whether a cell takes part in the step on its own account, and not for a cell next to it.
    pub fn awake(&self, m: &Mesh, c: usize, area: &[f64]) -> bool {
        self.fixed[c]
            || (self.first_step_dry_rain && self.falls[c] > 0.0)
            || m.faces_of(c).any(|k| area[m.cf[k] as usize] > 0.0)
    }

    /// After an attempt at the step has failed. The flags stay up until the next global step, and
    /// every face of a cell that gave away more than it held gets one once `level`, the level that
    /// cell asks for, is down to the coarsest one, `top`. When the attempt is taken again (`again`)
    /// and the cell asks for a finer level than that, so does every face of the cells next to it.
    /// For a cell that was not overdrawn `level` is over any other.
    pub fn failed(&mut self, m: &Mesh, level: impl Fn(usize) -> u8, top: u8, again: bool) {
        self.keep = true;
        let stirs = &mut self.stirs;
        let mut raise = |c: usize| {
            for k in m.faces_of(c) {
                stirs[m.cf[k] as usize] = true;
            }
        };
        for c in (0..m.nc).filter(|&c| level(c) <= top) {
            raise(c);
            for k in m.faces_of(c).filter(|_| again && level(c) < top) {
                let f = m.cf[k] as usize;
                for n in [m.a[f], m.b[f]] {
                    if n != OUTSIDE {
                        raise(n as usize);
                    }
                }
            }
        }
    }

    /// Whether a face can carry water in the local step at hand.
    #[inline(always)]
    pub fn carries(&self, f: usize) -> bool {
        self.stirs[f]
    }

    /// Sets the rain of an attempt at a global step over `[from, from + length)` ticks. A cell takes
    /// it when one of its faces can carry water, as last found: an attempt after a failed one finds
    /// what that one left. With the opt-in, take positive rain immediately. The level and face
    /// passes see the same current falls in `awake`. Keep `fixed` tied to the last accepted step
    /// because a shorter retry can end before this rain starts.
    pub fn set(&mut self, (m, rain): (&Mesh, &Rain), grain: usize, from: i64, length: i64) {
        rain.mean(from, length, &mut self.mean);
        self.distribute(m, grain, Rates::Columns(&rain.column));
    }

    /// Give the same face-selection rule either raster rates or in-solver excess.
    pub fn distribute(&mut self, m: &Mesh, grain: usize, rates: Rates<'_>) {
        let rain = match rates {
            Rates::Columns(column) => Mapped {
                column,
                mean: &self.mean,
            },
            Rates::PerCell(mean) => Mapped {
                column: &self.every,
                mean,
            },
        };
        let (mean, stirs) = (rain.mean, &self.stirs);
        let out = (&mut self.falls[..], &mut self.flow[..]);
        each(grain, &self.every, out, |c, i, (falls, flow)| {
            falls[i] = mean[rain.column[c] as usize] * m.cell.plan[c];
            let takes = (self.first_step_dry_rain && falls[i] > 0.0)
                || m.faces_of(c).any(|k| stirs[m.cf[k] as usize]);
            flow[i] = if takes { falls[i] } else { 0.0 };
        });
    }

    /// The flow onto the cells that take it and onto those that do not.
    pub fn sums(&self, grain: usize) -> [f64; 2] {
        let (falls, flow) = (&self.falls, &self.flow);
        let blocks = &self.every[..falls.len().div_ceil(BLOCK)];
        let mut sums = vec![[0.0; 2]; blocks.len()];
        each(grain.div_ceil(BLOCK), blocks, &mut sums[..], |b, i, sum| {
            let cells = b * BLOCK..falls.len().min((b + 1) * BLOCK);
            sum[i] = cells.fold([0.0; 2], |s, c| add(s, &[flow[c], falls[c] - flow[c]]));
        });
        sum_in_blocks(sums)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(ticks: &[i64], rate: &[f32]) -> Rain {
        Rain {
            column: vec![0],
            columns: 1,
            ticks: ticks.to_vec(),
            rate: rate.to_vec(),
            ratio: 1.0,
        }
    }

    #[test]
    fn a_step_takes_the_mean_of_the_rows_it_crosses() {
        let r = rows(&[0, 25, 45], &[42.0, 142.0, 242.0]);
        let mut out = Vec::new();
        let mut mean = |from, length| {
            r.mean(from, length, &mut out);
            out[0] * PER_INCH_HOUR
        };
        for (from, length, want) in [
            (-20, 10, 0.0),
            (-10, 20, 21.0),
            (0, 10, 42.0),
            (20, 10, 92.0),
            (20, 30, (5.0 * 42.0 + 20.0 * 142.0 + 5.0 * 242.0) / 30.0),
            (45, 10, 242.0),
            (1_000_000, 10, 242.0),
        ] {
            let got = mean(from, length);
            assert!((got - want).abs() < 1e-9, "{from} {length}: {got} {want}");
        }
        let c = Rain::constant(3, 36.0, 0.5);
        c.mean(i64::MAX / 2, 7, &mut out);
        assert_eq!(out, [36.0 * 0.5 / PER_INCH_HOUR]);
    }

    #[test]
    fn rain_that_is_not_sound_is_refused() {
        let say = |r: Rain| r.check(1).unwrap_err().to_string();
        rows(&[0, 1], &[0.0, 1.0]).check(1).unwrap();
        assert!(say(rows(&[0, 0], &[0.0, 1.0])).contains("do not rise"));
        assert!(say(rows(&[0], &[0.0, 1.0])).contains("does not fit"));
        for r in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(say(rows(&[0], &[r])).contains("the rate"), "{r}");
        }
        let mut r = rows(&[0], &[1.0]);
        r.ratio = -1.0;
        assert!(say(r).contains("ratio -1"));
    }
}
