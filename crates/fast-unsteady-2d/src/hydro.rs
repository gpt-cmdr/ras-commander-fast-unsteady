//! Flow hydrographs handed from one 2D solve to another in memory (`fast-unsteady solve-dag`).
//!
//! HEC-RAS links two watershed models through a DSS file: the upstream run writes the flow of an
//! outlet line at its hydrograph output interval, and the preprocessor of the downstream plan
//! reads it back as the float32 flow table of an inflow line. Here the upstream solve appends the
//! same rows to a [`HydroChannel`] as it records them, and the boundary reader of the downstream
//! solve takes them through an [`InflowSeries`] in place of the table in its plan HDF. Nothing is
//! written to disk in between.
//!
//! **Same numbers.** With [`Transfer::ExactF32Dss`] the downstream solve evaluates the table that
//! the plan HDF would hold had the upstream flow been written there: float32 flows, times stored
//! as float32 days from the first row, and the interpolation of [`crate::boundary::Hydrograph`].
//! The rows an upstream solve hands over are checked against the hydrograph block of its result
//! tree, bit for bit, before the channel closes ([`finish`]).
//!
//! **Streaming.** A channel is written once, row by row, and holds the whole window (a few
//! kilobytes), so an upstream solve never waits for a reader. A downstream solve that needs a row
//! which has not been recorded yet blocks until it is. What it computes does not depend on when
//! the rows arrive.
//!
//! A thread that has not entered a [`Handoff`] is unaffected: it publishes nothing and reads
//! every boundary from its plan.

use crate::model::AreaOutput;
use crate::reference_output::Locations;
use fast_unsteady_bundle::{Bundle, hdf::Value};
use fast_unsteady_h5::build::attr_str;
use fast_unsteady_h5::{Dataset, File};
use fast_unsteady_results::time::{self, Instant};
use fast_unsteady_results::twod::LineColumn;
use fast_unsteady_results::twod::{DSS_HYDROGRAPH, DssIntervals};
use fast_unsteady_results::{ResultsTree, UNSTEADY};
use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

const DAY_SECONDS: f64 = 86400.0;
const BOUNDARIES: &str = "Event Conditions/Unsteady/Boundary Conditions";
const FLOWS: &str = "Flow Hydrographs";
const REFERENCE_LINES: &str = "Geometry/Reference Lines/Attributes";

/// The refusal key of upstream hydrographs that do not lie on one time grid.
pub const INTERVAL_KEY: &str = "dag.interval_mismatch";
/// The refusal key of an upstream run that does not cover the downstream window.
pub const WINDOW_KEY: &str = "dag.window_not_covered";

/// The kind of line an outflow is taken from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LineKind {
    /// A boundary-condition line; its flow has the sign HEC-RAS writes for it.
    Boundary,
    /// A reference line; its flow is positive in the direction HEC-RAS gives the line.
    Reference,
}

/// A line of a 2D flow area.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Location {
    pub kind: LineKind,
    pub area: String,
    pub line: String,
}

/// Equally spaced instants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Clock {
    pub start: Instant,
    /// Seconds between rows.
    pub interval: i64,
    pub rows: usize,
}

impl Clock {
    /// The hydrograph output rows of a solve of `bundle`: every `Hydrograph Interval` of its
    /// simulation window.
    pub fn of_output(bundle: &Bundle) -> Result<Self, String> {
        let interval = DssIntervals::read(bundle, 1)?.hydrograph_seconds;
        let (start, end) = window(bundle)?;
        Ok(Self {
            start,
            interval,
            rows: ((end - start) / interval) as usize + 1,
        })
    }

    fn instant(&self, row: usize) -> Instant {
        self.start + row as i64 * self.interval
    }

    /// The instant of the last row.
    pub fn end(&self) -> Instant {
        self.instant(self.rows - 1)
    }
}

/// The window a solve of `bundle` steps through: the plan's, cut short by the benchmark stop
/// time where that is set.
pub fn window(bundle: &Bundle) -> Result<(Instant, Instant), String> {
    let plan = &bundle.summary.plan;
    let start = time::parse_datetime(&plan.simulation_start)?;
    let end = time::parse_datetime(&plan.simulation_end)?;
    if end <= start {
        return Err(format!(
            "simulation window {} to {} is empty",
            plan.simulation_start, plan.simulation_end
        ));
    }
    let cut = match crate::bench_window::stop_after_hours_from_env()? {
        Some(hours) => {
            let output = time::parse_interval(&plan.output_interval)?;
            crate::bench_window::capped_end(start, end, output, hours)?
        }
        None => None,
    };
    Ok((start, cut.unwrap_or(end)))
}

/// A line that carries a boundary condition in the plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryEntry {
    pub area: String,
    pub line: String,
    /// Whether the plan gives the line a flow hydrograph.
    pub flow_hydrograph: bool,
}

/// The perimeter boundary-condition lines of the plan's event.
pub fn boundary_entries(bundle: &Bundle) -> Result<Vec<BoundaryEntry>, String> {
    let mut entries = Vec::new();
    if !bundle.h5.exists(BOUNDARIES)? {
        return Ok(entries);
    }
    for group in bundle.h5.members(BOUNDARIES)?.0 {
        for dataset in bundle.h5.members(&format!("{BOUNDARIES}/{group}"))?.1 {
            let path = format!("{BOUNDARIES}/{group}/{dataset}");
            if bundle.leaves_out(&path) {
                continue;
            }
            let attrs = bundle.h5.attrs(&path)?;
            // An internal line (`bc.2d_internal_line`) has no perimeter faces: its flow is a cell
            // source read from the plan's table, so no solve hands flow to it or takes flow from it.
            if !attrs.contains_key("Face Indexes") {
                continue;
            }
            let text = |name: &str| attrs.get(name).and_then(Value::as_text).map(str::to_owned);
            if let (Some(area), Some(line)) = (text("2D Flow Area"), text("BC Line")) {
                entries.push(BoundaryEntry {
                    area,
                    line,
                    flow_hydrograph: group == FLOWS,
                });
            }
        }
    }
    Ok(entries)
}

/// The reference lines of the plan's geometry: line and area names.
pub fn reference_lines(bundle: &Bundle) -> Result<Vec<(String, String)>, String> {
    if !bundle.h5.exists(REFERENCE_LINES)? {
        return Ok(Vec::new());
    }
    Ok(bundle
        .h5
        .compound_strings(REFERENCE_LINES, &["Name", "SA-2D"])?
        .into_iter()
        .map(|mut row| {
            let area = row.pop().unwrap_or_default();
            (row.pop().unwrap_or_default(), area)
        })
        .collect())
}

/// How a channel ended: `Err` holds the reason its rows must not be used.
type Closed = Result<(), String>;

#[derive(Default)]
struct Rows {
    flows: Vec<f32>,
    closed: Option<Closed>,
    first_row_at: Option<std::time::Instant>,
    closed_at: Option<std::time::Instant>,
}

/// The flow hydrograph of one line of one solve, written by that solve and read by any number of
/// others.
pub struct HydroChannel {
    source: Location,
    clock: Clock,
    rows: Mutex<Rows>,
    changed: Condvar,
}

impl HydroChannel {
    pub fn new(source: Location, clock: Clock) -> Arc<Self> {
        Arc::new(Self {
            source,
            clock,
            rows: Mutex::new(Rows {
                flows: Vec::with_capacity(clock.rows),
                ..Rows::default()
            }),
            changed: Condvar::new(),
        })
    }

    pub fn source(&self) -> &Location {
        &self.source
    }

    pub fn clock(&self) -> Clock {
        self.clock
    }

    /// Every update leaves the rows consistent, so a lock whose holder panicked is still good.
    fn lock(&self) -> MutexGuard<'_, Rows> {
        self.rows.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, rows: MutexGuard<'a, Rows>) -> MutexGuard<'a, Rows> {
        self.changed
            .wait(rows)
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The number of rows recorded so far.
    pub fn recorded(&self) -> usize {
        self.lock().flows.len()
    }

    /// The rows recorded so far.
    pub fn flows(&self) -> Vec<f32> {
        self.lock().flows.clone()
    }

    /// Append rows. Never waits for a reader.
    pub fn push(&self, flows: impl IntoIterator<Item = f32>) -> Result<(), String> {
        let mut rows = self.lock();
        let before = rows.flows.len();
        let mut refused = None;
        for flow in flows {
            let row = rows.flows.len();
            let why = if rows.closed.is_some() {
                "is closed"
            } else if row == self.clock.rows {
                "already has every row of its window"
            } else if !flow.is_finite() {
                "got a flow that is not finite"
            } else {
                rows.flows.push(flow);
                continue;
            };
            refused = Some(format!("{} {why} (row {row})", self.describe()));
            break;
        }
        if rows.flows.len() > before {
            rows.first_row_at
                .get_or_insert_with(std::time::Instant::now);
            self.changed.notify_all();
        }
        refused.map_or(Ok(()), Err)
    }

    /// End the hydrograph; the first ending stays.
    fn close(&self, how: Closed) {
        let mut rows = self.lock();
        if rows.closed.is_none() {
            rows.closed = Some(how);
            rows.closed_at = Some(std::time::Instant::now());
            self.changed.notify_all();
        }
    }

    /// Mark the hydrograph unusable, waking every reader. Does nothing to a closed channel.
    pub fn fail(&self, reason: &str) {
        self.close(Err(reason.to_owned()));
    }

    /// Wait for a row. Fails when the upstream solve ended without it.
    pub fn wait_row(&self, row: usize) -> Result<f32, String> {
        let mut rows = self.lock();
        loop {
            if let Some(Err(reason)) = &rows.closed {
                return Err(reason.clone());
            }
            if let Some(&flow) = rows.flows.get(row) {
                return Ok(flow);
            }
            if rows.closed.is_some() {
                return Err(format!("{} has no row {row}", self.describe()));
            }
            rows = self.wait(rows);
        }
    }

    /// Wait until the upstream solve has recorded every row and [`finish`] has checked them.
    pub fn wait_closed(&self) -> Closed {
        let mut rows = self.lock();
        loop {
            if let Some(how) = &rows.closed {
                return how.clone();
            }
            rows = self.wait(rows);
        }
    }

    /// How the channel ended; `None` while it is open.
    pub fn closed(&self) -> Option<Closed> {
        self.lock().closed.clone()
    }

    /// When the first row was recorded, and when the channel closed.
    pub fn instants(&self) -> [Option<std::time::Instant>; 2] {
        let rows = self.lock();
        [rows.first_row_at, rows.closed_at]
    }

    fn describe(&self) -> String {
        format!(
            "the hydrograph of line {:?} of {:?}",
            self.source.line, self.source.area
        )
    }

    /// Record the rows of `series` this channel does not have yet.
    fn catch_up<const N: usize>(&self, series: &[[f32; N]], column: usize) -> Result<(), String> {
        let have = self.recorded();
        if series.len() > have {
            self.push(series[have..].iter().map(|row| row[column]))?;
        }
        Ok(())
    }

    /// Record what is missing from the result tree, check every row against it, and close.
    fn finish(&self, tree: &ResultsTree) -> Result<(), String> {
        let written = written_flows(tree, &self.source)?;
        let have = self.recorded();
        if written.len() != self.clock.rows || have > written.len() {
            return Err(format!(
                "{} has {} rows in the results and {have} handed over; its window has {}",
                self.describe(),
                written.len(),
                self.clock.rows
            ));
        }
        self.push(written[have..].iter().copied())?;
        let differs = self
            .flows()
            .iter()
            .zip(&written)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        if let Some(row) = differs {
            return Err(format!(
                "{}: row {row} of the results differs from the flow handed over",
                self.describe()
            ));
        }
        self.close(Ok(()));
        Ok(())
    }
}

/// The float32 values of column `column` of a result dataset with `columns` columns.
fn column(dataset: &Dataset, columns: usize, column: usize) -> Result<Vec<f32>, String> {
    let shape = dataset.shape.as_deref().unwrap_or_default();
    let bytes = shape.iter().product::<u64>() as usize * size_of::<f32>();
    if shape.len() != 2 || shape[1] != columns as u64 || dataset.data.len() != bytes {
        return Err(format!("{}: unexpected layout {shape:?}", dataset.name));
    }
    Ok(dataset
        .data
        .as_chunks::<4>()
        .0
        .chunks_exact(columns)
        .map(|row| f32::from_le_bytes(row[column]))
        .collect())
}

/// The flows of a line in the hydrograph output block of a result tree.
fn written_flows(tree: &ResultsTree, source: &Location) -> Result<Vec<f32>, String> {
    let area = format!(
        "{UNSTEADY}/Output/Output Blocks/{DSS_HYDROGRAPH}/Unsteady Time Series/2D Flow Areas/{}",
        source.area
    );
    let find = |path: &str| {
        tree.datasets
            .iter()
            .find(|dataset| dataset.name == path)
            .ok_or_else(|| format!("the results have no {path}"))
    };
    match source.kind {
        LineKind::Boundary => {
            let path = format!("{area}/Boundary Conditions/{}", source.line);
            column(find(&path)?, 2, 1)
        }
        LineKind::Reference => {
            let names = find(&format!("{area}/Reference Lines/Name"))?;
            let mut names = names.data.chunks_exact(names.dtype.size() as usize);
            let columns = names.len();
            let line = names
                .position(|name| fast_unsteady_bundle::hdf::trim_fixed(name) == source.line)
                .ok_or_else(|| format!("the results have no reference line {:?}", source.line))?;
            let flow = format!("{area}/Reference Lines/Flow");
            column(find(&flow)?, columns, line)
        }
    }
}

/// How the flows reach the downstream solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transfer {
    /// As the float32 table HEC-RAS preprocesses from a DSS record, evaluated in float32: bit for
    /// bit the solve of a plan HDF that holds that table.
    ExactF32Dss,
    /// Sums, times and interpolation in float64. The upstream flows are float32 result rows in
    /// either mode. No plan HDF gives this solve.
    F64Native,
}

/// One upstream hydrograph of an inflow line.
pub struct Member {
    pub channel: Arc<HydroChannel>,
    pub scale: f64,
    /// Seconds added to the upstream times. The first or last flow is held over the part of the
    /// downstream window the shift uncovers.
    pub shift_seconds: i64,
}

/// The reason a set of upstream hydrographs cannot feed a line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkError {
    pub key: &'static str,
    pub detail: String,
}

/// The payload a solve unwinds with when an upstream solve ended without a flow it needs. Nothing
/// has been written then.
pub struct HandoffAborted(pub String);

/// The flow table of one inflow line, made of upstream hydrographs: their scaled sum on the time
/// grid they share, over the downstream window.
pub struct InflowSeries {
    area: String,
    line: String,
    clock: Clock,
    members: Vec<Member>,
    transfer: Transfer,
    flows: Vec<OnceLock<f64>>,
    /// The table in the plan HDF this one replaces, once the solve has read its boundaries.
    replaces: OnceLock<String>,
    waits: AtomicU64,
    waited_nanos: AtomicU64,
}

impl std::fmt::Debug for InflowSeries {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InflowSeries")
            .field("area", &self.area)
            .field("line", &self.line)
            .field("clock", &self.clock)
            .finish_non_exhaustive()
    }
}

impl InflowSeries {
    /// The inflow of `line` of `area` over the window `from..=to` of the downstream solve.
    pub fn new(
        area: &str,
        line: &str,
        (from, to): (Instant, Instant),
        members: Vec<Member>,
        transfer: Transfer,
    ) -> Result<Arc<Self>, LinkError> {
        let refuse = |key, detail| Err(LinkError { key, detail });
        let Some(first) = members.first() else {
            return refuse(INTERVAL_KEY, format!("{line:?} of {area:?} has no source"));
        };
        let interval = first.channel.clock.interval;
        let phase = first.channel.clock.start + first.shift_seconds;
        for member in &members {
            let clock = member.channel.clock;
            let offset = clock.start + member.shift_seconds - phase;
            if clock.interval != interval || offset % interval != 0 {
                return refuse(
                    INTERVAL_KEY,
                    format!(
                        "{} ({} s rows, offset {offset} s) is not on the {interval} s grid of {}",
                        member.channel.describe(),
                        clock.interval,
                        first.channel.describe()
                    ),
                );
            }
            if clock.start > from || clock.end() < to {
                return refuse(
                    WINDOW_KEY,
                    format!(
                        "{} runs from {} to {}, and the downstream solve from {} to {}",
                        member.channel.describe(),
                        time::stamp(clock.start),
                        time::stamp(clock.end()),
                        time::stamp(from),
                        time::stamp(to)
                    ),
                );
            }
        }
        // The rows that span the window, as the HEC-RAS preprocessor cuts a DSS record to it.
        let start = phase + (from - phase).div_euclid(interval) * interval;
        let last = (to - start + interval - 1).div_euclid(interval);
        let clock = Clock {
            start,
            interval,
            rows: last as usize + 1,
        };
        Ok(Arc::new(Self {
            area: area.to_owned(),
            line: line.to_owned(),
            clock,
            flows: (0..clock.rows).map(|_| OnceLock::new()).collect(),
            members,
            transfer,
            replaces: OnceLock::new(),
            waits: AtomicU64::new(0),
            waited_nanos: AtomicU64::new(0),
        }))
    }

    pub fn clock(&self) -> Clock {
        self.clock
    }

    pub fn members(&self) -> &[Member] {
        &self.members
    }

    /// How often the solve waited for an upstream row, and for how many seconds in total.
    pub fn waited(&self) -> (u64, f64) {
        (
            self.waits.load(Ordering::Relaxed),
            self.waited_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
        )
    }

    pub(crate) fn transfer(&self) -> Transfer {
        self.transfer
    }

    /// The time of a row as the plan HDF stores it: float32 days from the first row.
    fn stored_days(&self, row: usize) -> f32 {
        (row as f64 * self.clock.interval as f64 / DAY_SECONDS) as f32
    }

    /// The hours the boundary reader makes of the stored times.
    pub(crate) fn hours(&self) -> Result<Vec<f32>, String> {
        let hours: Vec<f32> = (0..self.clock.rows)
            .map(|row| (f64::from(self.stored_days(row)) * 24.0) as f32)
            .collect();
        if hours.is_sorted_by(|a, b| a < b) {
            Ok(hours)
        } else {
            Err(format!(
                "the linked inflow of {:?}: {} s rows are too close for float32 hours",
                self.line, self.clock.interval
            ))
        }
    }

    /// The flow of a row, waiting for the upstream solves to record it.
    fn read(&self, row: usize) -> Result<f64, String> {
        if let Some(&flow) = self.flows[row].get() {
            return Ok(flow);
        }
        let mut total: Option<f64> = None;
        for member in &self.members {
            let channel = &member.channel;
            let offset = self.clock.instant(row) - member.shift_seconds - channel.clock.start;
            let source =
                (offset / channel.clock.interval).clamp(0, channel.clock.rows as i64 - 1) as usize;
            let began = (channel.recorded() <= source).then(std::time::Instant::now);
            let flow = channel.wait_row(source);
            if let Some(began) = began {
                self.waits.fetch_add(1, Ordering::Relaxed);
                self.waited_nanos
                    .fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            // Starting from the first term keeps a negative zero.
            let flow = member.scale * f64::from(flow?);
            total = Some(total.map_or(flow, |sum| sum + flow));
        }
        let mut flow = total.expect("a linked inflow has a source");
        if self.transfer == Transfer::ExactF32Dss {
            flow = f64::from(flow as f32);
        }
        if !flow.is_finite() {
            return Err(format!(
                "the linked inflow of {:?} is not finite at row {row}",
                self.line
            ));
        }
        Ok(*self.flows[row].get_or_init(|| flow))
    }

    /// The flow of a row. Unwinds with [`HandoffAborted`] when an upstream solve ended without it:
    /// the solve cannot go on, and the time loops evaluate boundaries where they cannot fail.
    pub(crate) fn flow(&self, row: usize) -> f64 {
        self.read(row)
            .unwrap_or_else(|reason| std::panic::resume_unwind(Box::new(HandoffAborted(reason))))
    }

    /// The flow `seconds` after the first row, interpolated in float64.
    pub(crate) fn at(&self, seconds: f64) -> f64 {
        let interval = self.clock.interval as f64;
        let hi = (seconds / interval).ceil().max(0.0) as usize;
        if hi == 0 || hi >= self.clock.rows {
            return self.flow(hi.min(self.clock.rows - 1));
        }
        let to = self.flow(hi);
        let left = (hi as f64 * interval - seconds) / interval;
        if left == 0.0 {
            to
        } else {
            to + (self.flow(hi - 1) - to) * left
        }
    }

    /// Put the table this solve used in place of the one its plan HDF held.
    fn write_into(&self, image: &mut File) -> Result<(), String> {
        let path = self
            .replaces
            .get()
            .ok_or_else(|| format!("the linked inflow of {:?} was never read", self.line))?;
        let dataset = image
            .datasets
            .iter_mut()
            .find(|dataset| dataset.name.trim_start_matches('/') == path)
            .ok_or_else(|| format!("{path} is not in the plan's image"))?;
        let mut data = Vec::with_capacity(self.clock.rows * 8);
        for row in 0..self.clock.rows {
            data.extend(self.stored_days(row).to_le_bytes());
            data.extend((self.read(row)? as f32).to_le_bytes());
        }
        let shape = vec![self.clock.rows as u64, 2];
        dataset.dtype = fast_unsteady_h5::build::F32;
        dataset.data = data;
        dataset.raw_chunks = None;
        if dataset.max_shape.is_some() {
            dataset.max_shape = Some(shape.clone());
        }
        if dataset.storage.chunks.is_some() {
            dataset.storage.chunks = Some(shape.clone());
        }
        dataset.shape = Some(shape);
        for (name, value) in [
            ("Interval", "Days".to_owned()),
            ("Start Date", time::hec_window_time(self.clock.start)),
            ("End Date", time::hec_window_time(self.clock.end())),
        ] {
            let attr = attr_str(name, &value);
            match dataset.attrs.iter_mut().find(|a| a.name == name) {
                Some(old) => *old = attr,
                None => dataset.attrs.push(attr),
            }
        }
        Ok(())
    }
}

/// The linked hydrographs of one solve: the inflows it takes and the outflows it hands on.
#[derive(Default)]
pub struct Handoff {
    pub inflows: Vec<Arc<InflowSeries>>,
    pub outflows: Vec<Arc<HydroChannel>>,
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<Handoff>>> = const { RefCell::new(None) };
}

/// Holds the calling thread in a handoff; dropping it restores the one before.
pub struct Entered {
    previous: Option<Arc<Handoff>>,
    /// The guard belongs to the thread that entered.
    _thread: PhantomData<*const ()>,
}

impl Drop for Entered {
    fn drop(&mut self) {
        let previous = self.previous.take();
        CURRENT.with(|current| *current.borrow_mut() = previous);
    }
}

impl Handoff {
    /// Links the solves of the calling thread until the guard is dropped.
    #[must_use = "the thread leaves the handoff when the guard is dropped"]
    pub fn enter(self: &Arc<Self>) -> Entered {
        Entered {
            previous: CURRENT.with(|current| current.borrow_mut().replace(self.clone())),
            _thread: PhantomData,
        }
    }

    /// Mark every outflow that has not closed unusable.
    pub fn fail(&self, reason: &str) {
        for channel in &self.outflows {
            channel.fail(reason);
        }
    }
}

fn current() -> Option<Arc<Handoff>> {
    CURRENT.with(|current| current.borrow().clone())
}

/// Refuse a probe on a thread that is in a handoff: its flows are not those of the plan. A solve
/// that waits for them is told why.
pub(crate) fn refuse_probe() -> Result<(), String> {
    let Some(handoff) = current() else {
        return Ok(());
    };
    let reason = format!(
        "{}: a probe neither gives flow to a linked solve nor takes any from one",
        crate::route::PROBE_ROUTE_KEY
    );
    handoff.fail(&reason);
    Err(reason)
}

/// Refuse an SI plan on a thread that is in a handoff: linked flows pass between solves in the
/// US Customary units they are computed in and are checked against the result tree bit for bit,
/// and the results of an SI plan are converted ([`fast_unsteady_results::si`]).
#[cfg(any(feature = "faer", feature = "mkl-link"))]
pub(crate) fn refuse_si() -> Result<(), String> {
    let Some(handoff) = current() else {
        return Ok(());
    };
    let reason = format!(
        "{}: linked solves do not hand on the flows of an SI Units plan",
        fast_unsteady_bundle::capability::SI_UNITS_KEY
    );
    handoff.fail(&reason);
    Err(reason)
}

/// Whether the calling thread's solve hands flows on or takes them from another solve.
pub(crate) fn linked() -> bool {
    current().is_some()
}

/// The linked inflow of a line, which the plan HDF gives as `path`.
pub(crate) fn inflow(area: &str, line: &str, path: &str) -> Option<Arc<InflowSeries>> {
    let handoff = current()?;
    let series = handoff
        .inflows
        .iter()
        .find(|series| series.area == area && series.line == line)?;
    series.replaces.get_or_init(|| path.to_owned());
    Some(series.clone())
}

/// Whether this solve hands on the flow of a reference line and so has to sample them.
pub(crate) fn needs_reference_lines() -> bool {
    current().is_some_and(|handoff| {
        handoff
            .outflows
            .iter()
            .any(|channel| channel.source.kind == LineKind::Reference)
    })
}

/// Hand on the hydrograph rows an area has recorded since the last call. The time loops call this
/// where a row is final.
pub(crate) fn publish(
    area: &str,
    output: &AreaOutput,
    locations: Option<&Locations>,
) -> Result<(), String> {
    let Some(handoff) = current() else {
        return Ok(());
    };
    for channel in &handoff.outflows {
        let source = &channel.source;
        if source.area != area {
            continue;
        }
        match source.kind {
            LineKind::Boundary => {
                if let Some(line) = output.boundaries.iter().find(|b| b.name == source.line) {
                    channel.catch_up(&line.hydrograph.total, 1)?;
                }
            }
            LineKind::Reference => {
                if let Some((locations, samples)) = locations.zip(output.reference.as_ref())
                    && let Some(k) = locations.lines.iter().position(|l| l.name == source.line)
                {
                    channel.catch_up(samples.line_hydrograph(k), LineColumn::Flow as usize)?;
                }
            }
        }
    }
    Ok(())
}

/// Close the outflows of the calling thread's solve once its results are computed: hand on the
/// rows not handed on yet, and check every row against the results. Nothing has been written to
/// disk at this point, so a downstream solve that waits for the whole hydrograph starts here.
pub fn finish(tree: &ResultsTree) -> Result<(), String> {
    let Some(handoff) = current() else {
        return Ok(());
    };
    let checked = match handoff.inflows.iter().find(|s| s.replaces.get().is_none()) {
        Some(series) => Err(format!(
            "the solve never read the linked inflow {:?} of {:?}",
            series.line, series.area
        )),
        None => handoff
            .outflows
            .iter()
            .try_for_each(|channel| channel.finish(tree)),
    };
    if let Err(reason) = &checked {
        handoff.fail(reason);
    }
    checked
}

/// The linked inflows of the calling thread's solve, held so another thread can write its results.
pub struct LinkedInflows(Option<Arc<Handoff>>);

/// The linked inflows of the calling thread's solve; empty outside a linked solve.
pub fn linked_inflows() -> LinkedInflows {
    LinkedInflows(current())
}

impl LinkedInflows {
    /// Write the linked inflows the solve used into the image of its plan, so the result file
    /// documents the flows that were routed and solves to the same results on its own.
    pub fn record(&self, image: &mut File) -> Result<(), String> {
        self.0
            .iter()
            .flat_map(|handoff| &handoff.inflows)
            .try_for_each(|series| series.write_into(image))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::Hydrograph;
    use fast_unsteady_h5::build::f32_dataset;

    type Link<'a> = (&'a Arc<HydroChannel>, f64, i64);

    fn boundary(line: &str) -> Location {
        Location {
            kind: LineKind::Boundary,
            area: "Mesh".into(),
            line: line.into(),
        }
    }

    fn open_channel(interval: i64, rows: usize) -> Arc<HydroChannel> {
        let start = 0;
        HydroChannel::new(
            boundary("Out"),
            Clock {
                start,
                interval,
                rows,
            },
        )
    }

    fn channel(interval: i64, flows: &[f32]) -> Arc<HydroChannel> {
        let channel = open_channel(interval, flows.len());
        channel.push(flows.iter().copied()).unwrap();
        channel
    }

    fn link(
        links: &[Link<'_>],
        window: (Instant, Instant),
        transfer: Transfer,
    ) -> Result<Arc<InflowSeries>, LinkError> {
        let members = links
            .iter()
            .map(|&(channel, scale, shift_seconds)| Member {
                channel: channel.clone(),
                scale,
                shift_seconds,
            })
            .collect();
        InflowSeries::new("Mesh", "In", window, members, transfer)
    }

    /// The tree a solve with one outlet line leaves.
    fn tree(line: &str, flows: &[f32]) -> ResultsTree {
        let path = format!(
            "{UNSTEADY}/Output/Output Blocks/{DSS_HYDROGRAPH}/Unsteady Time Series/2D Flow Areas/Mesh/Boundary Conditions/{line}"
        );
        let values: Vec<f32> = flows.iter().flat_map(|&q| [99.0, q]).collect();
        let shape = [flows.len() as u64, 2];
        ResultsTree {
            datasets: vec![f32_dataset(&path, &shape, &values, Vec::new())],
            ..ResultsTree::default()
        }
    }

    fn flows(rows: usize) -> Vec<f32> {
        (0..rows).map(|k| (k * k) as f32 * 1.7 / 3.0).collect()
    }

    /// A linked inflow is evaluated bit for bit as the table a plan HDF would hold.
    #[test]
    fn an_exact_inflow_is_the_table_of_the_plan_file() {
        for interval in [240, 900, 1800, 3600] {
            let q = flows(217);
            let source = channel(interval, &q);
            let end = 216 * interval;
            let series = link(&[(&source, 1.0, 0)], (0, end), Transfer::ExactF32Dss).unwrap();
            assert_eq!(series.clock().rows, 217);
            // What HEC-RAS stores and the plan reader makes of it.
            let days = (0..217).map(|k| (f64::from(k) * interval as f64 / 86400.0) as f32);
            let hours = days.map(|d| (f64::from(d) * 24.0) as f32).collect();
            let table = Hydrograph::from_points(hours, q);
            let linked = Hydrograph::linked(series, 0).unwrap();
            for step in 0..4000 {
                let t = f64::from(step) * (end as f64 + 7200.0) / 4000.0 - 1800.0;
                assert_eq!(linked.at(t).to_bits(), table.at(t).to_bits(), "{t}");
            }
        }
    }

    /// The table spans the downstream window only, as in a preprocessed plan.
    #[test]
    fn a_later_and_shorter_window_takes_its_part_of_the_record() {
        let q = flows(49);
        let source = channel(1800, &q);
        let window = (6 * 3600, 12 * 3600 + 60);
        let series = link(&[(&source, 1.0, 0)], window, Transfer::ExactF32Dss).unwrap();
        let clock = Clock {
            start: 6 * 3600,
            interval: 1800,
            rows: 14,
        };
        assert_eq!(series.clock(), clock);
        assert_eq!(series.flow(0), f64::from(q[12]));
        assert_eq!(series.flow(13), f64::from(q[25]));
    }

    #[test]
    fn a_fan_in_adds_scaled_and_shifted_flows() {
        let (a, b) = (flows(10), vec![0.1_f32; 10]);
        let (up, side) = (channel(60, &a), channel(60, &b));
        let both = [(&up, 1.0, 120), (&side, 0.5, 0)];
        let series = link(&both, (0, 540), Transfer::ExactF32Dss).unwrap();
        for k in 0..10_usize {
            let shifted = f64::from(a[k.saturating_sub(2)]);
            let expected = (shifted + 0.5 * f64::from(b[k])) as f32;
            assert_eq!(series.flow(k), f64::from(expected), "{k}");
        }
        let native = link(&both, (0, 540), Transfer::F64Native).unwrap();
        assert_eq!(native.flow(9), f64::from(a[7]) + 0.5 * f64::from(b[9]));
        let (lo, hi) = (native.flow(8), native.flow(9));
        assert_eq!(native.at(510.0), hi + (lo - hi) * 0.5);
        assert_eq!(native.at(540.0), hi);
        assert_eq!(native.at(-5.0), native.flow(0));
        assert_eq!(native.at(1e6), hi);
    }

    #[test]
    fn a_negative_zero_flow_survives() {
        let source = channel(60, &[-0.0, 1.0]);
        let series = link(&[(&source, 1.0, 0)], (0, 60), Transfer::ExactF32Dss).unwrap();
        assert!(series.flow(0).is_sign_negative());
    }

    #[test]
    fn hydrographs_off_the_grid_or_the_window_are_refused() {
        let (a, b) = (channel(60, &[0.0; 5]), channel(120, &[0.0; 3]));
        let key = |links: &[Link<'_>], window| {
            link(links, window, Transfer::ExactF32Dss)
                .err()
                .map(|e| e.key)
        };
        let all = (0, 240);
        assert_eq!(key(&[(&a, 1.0, 0), (&b, 1.0, 0)], all), Some(INTERVAL_KEY));
        assert_eq!(key(&[(&a, 1.0, 0), (&a, 1.0, 30)], all), Some(INTERVAL_KEY));
        assert_eq!(key(&[(&a, 1.0, 0)], (0, 241)), Some(WINDOW_KEY));
        assert_eq!(key(&[(&a, 1.0, 0)], (-1, 240)), Some(WINDOW_KEY));
        assert_eq!(key(&[(&a, 1.0, 30)], all), None);
    }

    /// A reader waits for rows; the writer waits for nobody.
    #[test]
    fn a_downstream_reader_follows_the_upstream_writer() {
        let q = flows(50);
        let source = open_channel(60, 50);
        let series = link(&[(&source, 1.0, 0)], (0, 49 * 60), Transfer::ExactF32Dss).unwrap();
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| (0..50).map(|k| series.flow(k)).collect::<Vec<_>>());
            for &flow in &q {
                std::thread::yield_now();
                source.push([flow]).unwrap();
            }
            let read = reader.join().unwrap();
            assert_eq!(read, q.iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
        });
        assert!(source.push([1.0]).is_err(), "the window is full");
        assert!(source.closed().is_none());
    }

    /// The channel closes on the rows of the results and on no others.
    #[test]
    fn closing_checks_every_row_against_the_results() {
        let run = |handed: &[f32], written: &[f32]| {
            let source = open_channel(60, 3);
            source.push(handed.iter().copied()).unwrap();
            let handoff = Arc::new(Handoff {
                outflows: vec![source.clone()],
                ..Handoff::default()
            });
            let _entered = handoff.enter();
            let finished = finish(&tree("Out", written));
            assert_eq!(finished, source.closed().unwrap());
            (finished.is_ok(), source.flows())
        };
        assert_eq!(run(&[1.0], &[1.0, 2.0, 3.0]), (true, vec![1.0, 2.0, 3.0]));
        assert!(!run(&[1.0, 2.5], &[1.0, 2.0, 3.0]).0);
        assert!(!run(&[0.0], &[-0.0, 2.0, 3.0]).0);
        assert!(!run(&[1.0], &[1.0, 2.0]).0);
        assert!(finish(&ResultsTree::default()).is_ok(), "no handoff");
    }

    /// A solve whose upstream solve fails unwinds instead of waiting for ever.
    #[test]
    fn an_upstream_failure_ends_the_downstream_solve() {
        let source = open_channel(60, 3);
        source.push([1.0]).unwrap();
        let series = link(&[(&source, 1.0, 0)], (0, 120), Transfer::ExactF32Dss).unwrap();
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| (0..3).map(|k| series.flow(k)).sum::<f64>());
            source.fail("the upstream solve stopped");
            let stopped = reader.join().unwrap_err();
            let reason = stopped.downcast::<HandoffAborted>().unwrap().0;
            assert_eq!(reason, "the upstream solve stopped");
        });
        assert!(source.wait_closed().is_err());
        assert!(source.push([2.0]).is_err());
    }

    /// The image of the plan gets the flows that were routed, in the layout HEC-RAS gives them.
    #[test]
    fn the_result_file_documents_the_linked_inflow() {
        let source = channel(1800, &flows(5));
        let series = link(&[(&source, 1.0, 0)], (0, 7200), Transfer::ExactF32Dss).unwrap();
        let handoff = Arc::new(Handoff {
            inflows: vec![series],
            ..Handoff::default()
        });
        let _entered = handoff.enter();
        let path = format!("{BOUNDARIES}/{FLOWS}/2D: Mesh BCLine: In");
        let attrs = vec![
            attr_str("Interval", "Hours"),
            attr_str("Data Type", "INST-VAL"),
        ];
        let mut image = File::default();
        image
            .datasets
            .push(f32_dataset(&path, &[2, 2], &[0.0; 4], attrs));
        assert!(finish(&ResultsTree::default()).is_err(), "never read");
        assert!(linked_inflows().record(&mut image).is_err());
        assert!(inflow("Mesh", "Other", &path).is_none());
        assert!(inflow("Mesh", "In", &path).is_some());
        assert!(finish(&ResultsTree::default()).is_ok());
        // The write may run on another thread, which is in no hand-off of its own.
        let held = linked_inflows();
        let image = std::thread::spawn(move || {
            assert!(linked_inflows().0.is_none());
            held.record(&mut image).unwrap();
            image
        })
        .join()
        .unwrap();
        let table = &image.datasets[0];
        assert_eq!(table.shape, Some(vec![5, 2]));
        assert_eq!(column(table, 2, 1).unwrap(), flows(5));
        assert_eq!(column(table, 2, 0).unwrap()[4], (4.0_f64 / 48.0) as f32);
        assert_eq!(table.attrs.len(), 4);
    }
}
