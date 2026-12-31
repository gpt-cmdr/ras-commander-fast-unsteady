//! Uniform benchmark-window truncation and stderr progress reporting across all solver routes.
//!
//! Both switches are off by default and change nothing when unset.
//!
//! `--stop-after-hours` (and the backwards-compatible fallback [`STOP_AFTER_HOURS_ENV`]) ends a
//! simulation cleanly at the first time step reaching or exceeding `t0 + hours * 3600`, so a
//! short window of any route (1D FD, 1D FV, 2D DW, 2D SWE-ELM, coupled 1D/2D) can be timed and
//! compared side by side. A plan whose simulation window is shorter than the requested hours is
//! refused fail-closed ([`STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY`]). A truncated run is never
//! qualified: it lists [`TRUNCATED_WINDOW_KEY`] among its unqualified features.
//!
//! [`PROGRESS_ENV`] prints a one-line heartbeat to stderr about once a minute;
//! [`request_json_progress`] (`solve --progress`) prints JSON lines ([`PROGRESS_SCHEMA`]) to
//! stderr about once a second instead, keeping stdout clean for the final JSON receipt.

use crate::time::{self, Instant as SimInstant, StepInterval};
use fast_unsteady_bundle::PlanInfo;
use fast_unsteady_h5::WriteProgress;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Environment fallback for `--stop-after-hours`: a positive finite number of simulated hours.
pub const STOP_AFTER_HOURS_ENV: &str = "FAST_UNSTEADY_STOP_AFTER_HOURS";
/// CLI flag that caps the simulated window to a positive finite number of hours.
pub const STOP_AFTER_HOURS_FLAG: &str = "--stop-after-hours";
/// `1` prints a progress heartbeat line to stderr about once a minute.
pub const PROGRESS_ENV: &str = "FAST_UNSTEADY_PROGRESS";
/// The unqualified-feature key of a run cut short by `--stop-after-hours` /
/// [`STOP_AFTER_HOURS_ENV`].
pub const TRUNCATED_WINDOW_KEY: &str = "run.truncated_window";
/// The refusal key when `--stop-after-hours` / [`STOP_AFTER_HOURS_ENV`] exceeds the plan's
/// simulation duration.
pub const STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY: &str = "run.stop_after_hours_exceeds_window";

/// The schema of each `solve --progress` line on stderr.
pub const PROGRESS_SCHEMA: &str = "fast-unsteady-progress/v1";

/// The ordered lifecycle phases emitted on every `fast-unsteady-progress/v1` line.
pub const PROGRESS_PHASES: [&str; 4] = ["read", "setup", "solve", "write"];

/// Lifecycle phase of a `solve --progress` run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressPhase {
    /// Opening the plan bundle, reading HDF inputs, checking capabilities, or reading templates.
    Read,
    /// Building the model, initializing solvers/CUDA/VRAM, initial conditions, and warm-up.
    Setup,
    /// Stepping the plan simulation clock.
    Solve,
    /// Building the result tree and encoding/writing the output HDF5 file.
    Write,
}

impl ProgressPhase {
    /// Wire name serialized into the `"phase"` field of every `fast-unsteady-progress/v1` line.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Setup => "setup",
            Self::Solve => "solve",
            Self::Write => "write",
        }
    }
}

const HEARTBEAT: Duration = Duration::from_secs(60);
const JSON_INTERVAL: Duration = Duration::from_secs(1);

static JSON_PROGRESS: AtomicBool = AtomicBool::new(false);
static ACTIVE_SESSIONS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_SESSION: Mutex<Option<Arc<SessionInner>>> = Mutex::new(None);

type ProgressSink = Box<dyn FnMut(&str) + Send>;

#[derive(Default, Clone, Copy)]
struct StepFields {
    steps: u64,
    sim_hours: f64,
    step_seconds: f64,
}

struct EmitterState {
    phase: ProgressPhase,
    warmup_depth: usize,
    total_hours: f64,
    done: bool,
    stopped: bool,
    last_emit: Instant,
    sink: ProgressSink,
}

struct SessionInner {
    started: Instant,
    interval: Duration,
    steps: Mutex<StepFields>,
    write_progress: Arc<WriteProgress>,
    emitter: Mutex<EmitterState>,
    wake: Condvar,
}

fn sanitize_f64(value: f64) -> f64 {
    if value.is_finite() { value } else { 0.0 }
}

/// Format one newline-free `fast-unsteady-progress/v1` JSON record.
///
/// Every numeric field is finite, so the output is guaranteed valid JSON without invoking a
/// serializer on the hot path.
#[allow(clippy::too_many_arguments)]
fn format_progress_json(
    phase: ProgressPhase,
    warmup: bool,
    sim_hours: f64,
    total_hours: f64,
    steps: u64,
    step_seconds: f64,
    wall_s: f64,
    write_fraction: Option<f64>,
    done: bool,
) -> String {
    let sim_hours = sanitize_f64(sim_hours);
    let total_hours = sanitize_f64(total_hours).max(0.0);
    let step_seconds = sanitize_f64(step_seconds);
    let wall_s = sanitize_f64(wall_s).max(0.0);
    let mut out = String::with_capacity(192);
    let _ = write!(
        out,
        "{{\"schema\":\"{PROGRESS_SCHEMA}\",\"phase\":\"{}\"",
        phase.as_str()
    );
    if warmup {
        out.push_str(",\"warmup\":true");
    }
    let _ = write!(
        out,
        ",\"sim_hours\":{sim_hours},\"total_hours\":{total_hours},\
         \"steps\":{steps},\"step_seconds\":{step_seconds},\"wall_seconds\":{wall_s:.3}"
    );
    if let Some(frac) = write_fraction.filter(|f| f.is_finite()) {
        let clamped = frac.clamp(0.0, 1.0);
        let _ = write!(out, ",\"write_fraction\":{clamped:.4}");
    }
    let _ = write!(out, ",\"done\":{done}}}");
    out
}

fn stderr_sink() -> ProgressSink {
    Box::new(|line: &str| {
        let mut buf = String::with_capacity(line.len() + 1);
        buf.push_str(line);
        buf.push('\n');
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(buf.as_bytes());
        let _ = err.flush();
    })
}

impl SessionInner {
    fn emit_locked(&self, state: &mut EmitterState) {
        let wall_s = self.started.elapsed().as_secs_f64();
        let (sim_hours, steps, step_seconds) = match state.phase {
            ProgressPhase::Read | ProgressPhase::Setup => (0.0, 0, 0.0),
            ProgressPhase::Solve | ProgressPhase::Write => {
                let fields = self.steps.lock().unwrap_or_else(|e| e.into_inner());
                (fields.sim_hours, fields.steps, fields.step_seconds)
            }
        };
        let warmup = state.phase == ProgressPhase::Setup && state.warmup_depth > 0;
        let write_fraction = (state.phase == ProgressPhase::Write)
            .then(|| self.write_progress.fraction())
            .flatten();
        let line = format_progress_json(
            state.phase,
            warmup,
            sim_hours,
            state.total_hours,
            steps,
            step_seconds,
            wall_s,
            write_fraction,
            state.done,
        );
        (state.sink)(&line);
        state.last_emit = Instant::now();
    }

    fn set_total_hours(&self, total_hours: f64) {
        if !total_hours.is_finite() || total_hours < 0.0 {
            return;
        }
        let mut state = self.emitter.lock().unwrap_or_else(|e| e.into_inner());
        state.total_hours = total_hours;
    }

    fn enter_phase(&self, phase: ProgressPhase, total_hours: Option<f64>) {
        let mut state = self.emitter.lock().unwrap_or_else(|e| e.into_inner());
        if state.stopped {
            return;
        }
        if let Some(hours) = total_hours.filter(|h| h.is_finite() && *h >= 0.0) {
            state.total_hours = hours;
        }
        if state.phase == phase {
            return;
        }
        state.phase = phase;
        if phase != ProgressPhase::Setup {
            state.warmup_depth = 0;
        }
        if phase == ProgressPhase::Solve {
            *self.steps.lock().unwrap_or_else(|e| e.into_inner()) = StepFields::default();
        }
        self.emit_locked(&mut state);
        self.wake.notify_all();
    }

    fn enter_solve(&self, total_hours: f64) {
        let mut state = self.emitter.lock().unwrap_or_else(|e| e.into_inner());
        if state.stopped {
            return;
        }
        if total_hours.is_finite() && total_hours >= 0.0 {
            state.total_hours = total_hours;
        }
        state.phase = ProgressPhase::Solve;
        state.warmup_depth = 0;
        *self.steps.lock().unwrap_or_else(|e| e.into_inner()) = StepFields::default();
        self.emit_locked(&mut state);
        self.wake.notify_all();
    }

    fn update_step(&self, steps: u64, sim_hours: f64, step_seconds: f64) {
        let mut fields = self.steps.lock().unwrap_or_else(|e| e.into_inner());
        fields.steps = steps;
        fields.sim_hours = sim_hours;
        fields.step_seconds = step_seconds;
    }

    fn emit_solve_end(&self, steps: u64, sim_hours: f64, step_seconds: f64) {
        self.update_step(steps, sim_hours, step_seconds);
        let mut state = self.emitter.lock().unwrap_or_else(|e| e.into_inner());
        if state.stopped {
            return;
        }
        self.emit_locked(&mut state);
        self.wake.notify_all();
    }
}

fn heartbeat_loop(shared: Arc<SessionInner>) {
    let mut state = shared.emitter.lock().unwrap_or_else(|e| e.into_inner());
    while !state.stopped {
        let elapsed = state.last_emit.elapsed();
        if elapsed >= shared.interval {
            shared.emit_locked(&mut state);
            continue;
        }
        let wait = shared.interval.saturating_sub(elapsed);
        let (guard, _) = shared
            .wake
            .wait_timeout(state, wait)
            .unwrap_or_else(|e| e.into_inner());
        state = guard;
    }
}

fn active_session() -> Option<Arc<SessionInner>> {
    if ACTIVE_SESSIONS.load(Ordering::Acquire) == 0 {
        return None;
    }
    ACTIVE_SESSION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// RAII owner of a `solve --progress` reporting session and its 1 Hz background heartbeat thread.
///
/// Emits an immediate `"read"` line on creation, guarantees at least one `fast-unsteady-progress/v1`
/// line per second across every phase (`read`, `setup`, `solve`, `write`), serializes all stderr
/// writes through one lock, and joins the heartbeat thread cleanly on [`finish`](Self::finish) or
/// [`Drop`] (so refusals, failures, and panics never leak threads or tear JSON).
pub struct ProgressSession {
    shared: Arc<SessionInner>,
    worker: Option<JoinHandle<()>>,
    global: bool,
}

impl ProgressSession {
    /// Start a process-wide `solve --progress` session in `"read"` with the standard 1 Hz
    /// heartbeat on stderr.
    pub fn start() -> Self {
        request_json_progress();
        Self::start_with(ProgressPhase::Read, 0.0, JSON_INTERVAL, stderr_sink(), true)
    }

    fn start_with(
        initial_phase: ProgressPhase,
        total_hours: f64,
        interval: Duration,
        sink: ProgressSink,
        global: bool,
    ) -> Self {
        let now = Instant::now();
        let shared = Arc::new(SessionInner {
            started: now,
            interval,
            steps: Mutex::new(StepFields::default()),
            write_progress: Arc::new(WriteProgress::new()),
            emitter: Mutex::new(EmitterState {
                phase: initial_phase,
                warmup_depth: 0,
                total_hours: sanitize_f64(total_hours).max(0.0),
                done: false,
                stopped: false,
                last_emit: now,
                sink,
            }),
            wake: Condvar::new(),
        });
        {
            let mut state = shared.emitter.lock().unwrap_or_else(|e| e.into_inner());
            shared.emit_locked(&mut state);
        }
        if global {
            let mut slot = ACTIVE_SESSION.lock().unwrap_or_else(|e| e.into_inner());
            *slot = Some(Arc::clone(&shared));
            ACTIVE_SESSIONS.fetch_add(1, Ordering::Release);
        }
        let worker_shared = Arc::clone(&shared);
        let worker = std::thread::Builder::new()
            .name("fu-progress-hb".into())
            .spawn(move || heartbeat_loop(worker_shared))
            .ok();
        Self {
            shared,
            worker,
            global,
        }
    }

    /// Update the expected total simulation window (in hours) once known from the plan bundle.
    pub fn set_total_hours(&self, total_hours: f64) {
        self.shared.set_total_hours(total_hours);
    }

    /// Transition immediately into `"setup"` (model build, solver init, CUDA/VRAM, IC/warm-up).
    pub fn enter_setup(&self, total_hours: Option<f64>) {
        self.shared.enter_phase(ProgressPhase::Setup, total_hours);
    }

    /// Transition immediately into `"write"` (idempotent if `Phase::Results` already entered it).
    pub fn enter_write(&self) {
        self.shared.enter_phase(ProgressPhase::Write, None);
    }

    /// Lock-free atomic progress counter handed to `fast-unsteady-h5` during `"write"`.
    pub fn write_progress(&self) -> Arc<WriteProgress> {
        Arc::clone(&self.shared.write_progress)
    }

    /// Emit the closing `"done": true` line and shut down and join the heartbeat thread.
    pub fn finish(mut self) {
        {
            let mut state = self
                .shared
                .emitter
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !state.stopped {
                state.done = true;
                state.stopped = true;
                self.shared.emit_locked(&mut state);
                self.shared.wake.notify_all();
            }
        }
        self.join_and_unregister();
    }

    fn shutdown_without_done(&mut self) {
        {
            let mut state = self
                .shared
                .emitter
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !state.stopped {
                state.stopped = true;
                self.shared.wake.notify_all();
            }
        }
        self.join_and_unregister();
    }

    fn join_and_unregister(&mut self) {
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if self.global {
            self.global = false;
            let mut slot = ACTIVE_SESSION.lock().unwrap_or_else(|e| e.into_inner());
            if slot
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &self.shared))
            {
                *slot = None;
            }
            ACTIVE_SESSIONS.fetch_sub(1, Ordering::Release);
        }
    }
}

impl Drop for ProgressSession {
    fn drop(&mut self) {
        self.shutdown_without_done();
    }
}

/// RAII marker that tags warm-up / initial-condition loops with `"warmup": true` under
/// `"phase": "setup"` while `--progress` is active. Zero-cost and inert when `--progress` is off.
#[must_use = "the warm-up marker ends when this guard is dropped"]
pub struct WarmupGuard {
    shared: Option<Arc<SessionInner>>,
}

/// Mark the current scope as warm-up under `"phase": "setup"` when a `--progress` session is
/// active. Keeps stepping counters at `0` so GUI progress bars never jump backward when `"solve"`
/// starts.
pub fn enter_warmup() -> WarmupGuard {
    let Some(shared) = active_session() else {
        return WarmupGuard { shared: None };
    };
    let mut state = shared.emitter.lock().unwrap_or_else(|e| e.into_inner());
    if !state.stopped && state.phase == ProgressPhase::Setup {
        state.warmup_depth += 1;
        if state.warmup_depth == 1 {
            shared.emit_locked(&mut state);
            shared.wake.notify_all();
        }
        drop(state);
        WarmupGuard {
            shared: Some(shared),
        }
    } else {
        WarmupGuard { shared: None }
    }
}

impl Drop for WarmupGuard {
    fn drop(&mut self) {
        let Some(shared) = self.shared.take() else {
            return;
        };
        let mut state = shared.emitter.lock().unwrap_or_else(|e| e.into_inner());
        state.warmup_depth = state.warmup_depth.saturating_sub(1);
    }
}

/// Transition an active `--progress` session into `"write"` (called when result-tree construction
/// starts). Inert and zero-cost when `--progress` is off.
pub fn enter_write_phase() {
    if let Some(shared) = active_session() {
        shared.enter_phase(ProgressPhase::Write, None);
    }
}

/// `solve --progress`: the time loops of this process print JSON lines ([`PROGRESS_SCHEMA`]),
/// about one a second, to stderr in place of the heartbeat.
pub fn request_json_progress() {
    JSON_PROGRESS.store(true, Ordering::Relaxed);
}

/// Whether `solve --progress` JSON progress lines were requested in this process.
pub fn json_progress_requested() -> bool {
    JSON_PROGRESS.load(Ordering::Relaxed)
}

/// Whether [`PROGRESS_ENV`] is `1`; unset, empty, or `0` is off, and any other value is an error.
pub fn progress_env_enabled() -> Result<bool, String> {
    parse_env_switch(PROGRESS_ENV, std::env::var_os(PROGRESS_ENV).as_deref())
}

fn parse_env_switch(name: &str, value: Option<&OsStr>) -> Result<bool, String> {
    match value.map(OsStr::to_str) {
        None | Some(Some("" | "0")) => Ok(false),
        Some(Some("1")) => Ok(true),
        Some(_) => Err(format!(
            "{name} must be 0 or 1, not {:?}",
            value.unwrap_or_default()
        )),
    }
}

/// Parse and validate a `--stop-after-hours` or [`STOP_AFTER_HOURS_ENV`] string: finite and
/// strictly positive.
pub fn parse_stop_after_hours_str(source: &str, text: &str) -> Result<f64, String> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|hours| hours.is_finite() && *hours > 0.0)
        .ok_or_else(|| format!("{source} must be a positive finite number of hours, not {text:?}"))
}

/// The requested stop from [`STOP_AFTER_HOURS_ENV`], in hours; `None` when unset or empty.
pub fn stop_after_hours_from_env() -> Result<Option<f64>, String> {
    parse_stop_after_hours_os(std::env::var_os(STOP_AFTER_HOURS_ENV).as_deref())
}

fn parse_stop_after_hours_os(value: Option<&OsStr>) -> Result<Option<f64>, String> {
    let Some(value) = value.filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let text = value.to_str().ok_or_else(|| {
        format!("{STOP_AFTER_HOURS_ENV} must be a positive finite number of hours, not {value:?}")
    })?;
    parse_stop_after_hours_str(STOP_AFTER_HOURS_ENV, text).map(Some)
}

/// Ceiling of a positive `f64` that snaps values within `1e-9` relative tolerance of a whole
/// integer back to that integer (e.g. `0.07 * 3600.0 = 252.00000000000003` -> `252`).
fn snap_ceil(value: f64) -> i64 {
    let nearest = value.round();
    if (value - nearest).abs() <= 1e-9 * value.abs().max(1.0) && nearest >= 1.0 {
        nearest as i64
    } else {
        value.ceil() as i64
    }
}

/// Fail-closed check that the plan window `[start, end]` is at least `hours` long.
pub fn validate_stop_after_window(
    start: SimInstant,
    end: SimInstant,
    hours: f64,
) -> Result<(), String> {
    if !hours.is_finite() || hours <= 0.0 {
        return Err(format!(
            "{STOP_AFTER_HOURS_FLAG} must be a positive finite number of hours, not {hours}"
        ));
    }
    let duration = end - start;
    if duration <= 0 {
        return Err(format!(
            "{STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY}: plan simulation window is empty ({duration} s)"
        ));
    }
    let requested_s = hours * 3600.0;
    if !requested_s.is_finite() || requested_s > duration as f64 + 1e-9 {
        return Err(format!(
            "{STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY}: stop-after-hours {hours} h exceeds the plan \
             simulation duration ({:.4} h)",
            duration as f64 / 3600.0
        ));
    }
    Ok(())
}

/// The stopped end instant for a fixed-step window `start..=end` with computation interval `step`:
/// the first computation step reaching or exceeding `start + hours * 3600` (clamped to `end`).
///
/// Refuses fail-closed with [`STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY`] when the plan's simulation
/// duration is shorter than `hours`.
pub fn capped_end_step_aligned(
    start: SimInstant,
    end: SimInstant,
    step: StepInterval,
    hours: f64,
) -> Result<SimInstant, String> {
    validate_stop_after_window(start, end, hours)?;
    let duration = end - start;
    let requested_s = hours * 3600.0;
    let capped_s = if let Some(dt_s) = step.whole_seconds() {
        let steps = snap_ceil(requested_s / dt_s as f64).max(1);
        steps.saturating_mul(dt_s).min(duration)
    } else {
        // Fractional step in milliseconds: pick the smallest whole-second duration >= requested_s
        // that is a whole multiple of `step`, clamped to `duration`.
        let min_s = snap_ceil(requested_s).max(1).min(duration);
        let mut s = min_s;
        while s < duration && !step.divides(s) {
            s += 1;
        }
        s.min(duration)
    };
    Ok(start + capped_s)
}

/// The stopped end instant for a Courant-stepped window `start..=end`: the first whole second
/// reaching or exceeding `start + hours * 3600` (clamped to `end`).
///
/// Refuses fail-closed with [`STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY`] when the plan's simulation
/// duration is shorter than `hours`.
pub fn capped_end_courant(
    start: SimInstant,
    end: SimInstant,
    hours: f64,
) -> Result<SimInstant, String> {
    validate_stop_after_window(start, end, hours)?;
    let duration = end - start;
    let capped_s = snap_ceil(hours * 3600.0).max(1).min(duration);
    Ok(start + capped_s)
}

/// Compute the fail-closed step-aligned end instant for a plan from its [`PlanInfo`].
pub fn capped_end_for_plan(plan: &PlanInfo, hours: f64) -> Result<SimInstant, String> {
    let start = time::parse_datetime(&plan.simulation_start)?;
    let end = time::parse_datetime(&plan.simulation_end)?;
    let step = StepInterval::parse(&plan.computation_interval)?;
    capped_end_step_aligned(start, end, step, hours)
}

/// Validate that a plan's simulation window is at least `hours` long (before route dispatch).
pub fn validate_plan_duration(plan: &PlanInfo, hours: f64) -> Result<(), String> {
    let start = time::parse_datetime(&plan.simulation_start)?;
    let end = time::parse_datetime(&plan.simulation_end)?;
    validate_stop_after_window(start, end, hours)
}

enum ProgressTarget {
    /// Active CLI `solve --progress` session (emits `"done": true` when writing finishes).
    Session(Arc<SessionInner>),
    /// Standalone JSON session started directly via `request_json_progress()` without a CLI
    /// `ProgressSession`.
    Standalone(Mutex<Option<ProgressSession>>),
}

/// The heartbeat / JSON progress emitter of one time loop.
///
/// Inert unless [`PROGRESS_ENV`] is `1`, a [`ProgressSession`] is active, or
/// [`request_json_progress`] (`solve --progress`) was called. Always writes to stderr only, never
/// stdout. Also marks [`crate::phases::loop_starts`], [`crate::phases::step`], and
/// [`crate::phases::loop_ends`] on the solving thread's clock.
pub struct Progress {
    on: bool,
    target: Option<ProgressTarget>,
    total_hours: f64,
    started: Instant,
    printed: Instant,
    steps: u64,
    sim_hours: f64,
    step_seconds: f64,
}

impl Progress {
    /// Start the loop clock; call after the warm-up, just before the first modeled step.
    pub fn start(total_seconds: i64) -> Result<Self, String> {
        let on_env = progress_env_enabled()?;
        let active = active_session();
        let json = active.is_some() || json_progress_requested();
        crate::phases::loop_starts();
        let now = Instant::now();
        let total_hours = total_seconds as f64 / 3600.0;
        let target = if let Some(shared) = active {
            shared.enter_solve(total_hours);
            Some(ProgressTarget::Session(shared))
        } else if json {
            Some(ProgressTarget::Standalone(Mutex::new(Some(
                ProgressSession::start_with(
                    ProgressPhase::Solve,
                    total_hours,
                    JSON_INTERVAL,
                    stderr_sink(),
                    false,
                ),
            ))))
        } else {
            None
        };
        let progress = Self {
            on: on_env || json,
            target,
            total_hours,
            started: now,
            printed: now,
            steps: 0,
            sim_hours: 0.0,
            step_seconds: 0.0,
        };
        if !json && progress.on {
            eprintln!(
                "[progress] loop start, window {:.2} h",
                progress.total_hours
            );
        }
        Ok(progress)
    }

    /// Count one accepted step that reached `sim_hours`.
    pub fn step(&mut self, sim_hours: f64, step_seconds: f64) {
        crate::phases::step();
        if !self.on {
            return;
        }
        self.steps += 1;
        self.sim_hours = sim_hours;
        self.step_seconds = step_seconds;
        if let Some(target) = &self.target {
            match target {
                ProgressTarget::Session(shared) => {
                    shared.update_step(self.steps, self.sim_hours, self.step_seconds);
                }
                ProgressTarget::Standalone(slot) => {
                    if let Some(session) = slot.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                        session
                            .shared
                            .update_step(self.steps, self.sim_hours, self.step_seconds);
                    }
                }
            }
        } else if self.printed.elapsed() >= HEARTBEAT {
            self.printed = Instant::now();
            let wall_s = self.started.elapsed().as_secs_f64();
            eprintln!("{}", self.line(wall_s));
        }
    }

    /// Print the closing line with the loop totals and close the loop phase.
    pub fn finish(&self) {
        if let Some(target) = &self.target {
            match target {
                ProgressTarget::Session(shared) => {
                    shared.emit_solve_end(self.steps, self.sim_hours, self.step_seconds);
                }
                ProgressTarget::Standalone(slot) => {
                    if let Some(session) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                        session
                            .shared
                            .update_step(self.steps, self.sim_hours, self.step_seconds);
                        session.finish();
                    }
                }
            }
        } else if self.on && self.steps > 0 {
            eprintln!("{} done", self.line(self.started.elapsed().as_secs_f64()));
        }
        crate::phases::loop_ends();
    }

    fn line(&self, wall_s: f64) -> String {
        format!(
            "[progress] sim_h={:.2}/{:.2} steps={} dt={}s wall_s={wall_s:.1} ms_per_step={:.1}",
            self.sim_hours,
            self.total_hours,
            self.steps,
            self.step_seconds,
            wall_s * 1000.0 / self.steps.max(1) as f64,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_json_line_holds_the_loop_totals() {
        assert_eq!(
            format_progress_json(
                ProgressPhase::Solve,
                false,
                3.0,
                6.0,
                90,
                120.0,
                1.5,
                None,
                false
            ),
            "{\"schema\":\"fast-unsteady-progress/v1\",\"phase\":\"solve\",\"sim_hours\":3,\
             \"total_hours\":6,\"steps\":90,\"step_seconds\":120,\"wall_seconds\":1.500,\"done\":false}"
        );
        assert_eq!(
            format_progress_json(
                ProgressPhase::Setup,
                true,
                0.0,
                6.0,
                0,
                0.0,
                0.25,
                None,
                false
            ),
            "{\"schema\":\"fast-unsteady-progress/v1\",\"phase\":\"setup\",\"warmup\":true,\
             \"sim_hours\":0,\"total_hours\":6,\"steps\":0,\"step_seconds\":0,\"wall_seconds\":0.250,\"done\":false}"
        );
        assert_eq!(
            format_progress_json(
                ProgressPhase::Write,
                false,
                6.0,
                6.0,
                180,
                120.0,
                2.75,
                Some(0.625),
                false
            ),
            "{\"schema\":\"fast-unsteady-progress/v1\",\"phase\":\"write\",\"sim_hours\":6,\
             \"total_hours\":6,\"steps\":180,\"step_seconds\":120,\"wall_seconds\":2.750,\
             \"write_fraction\":0.6250,\"done\":false}"
        );
    }

    #[test]
    fn heartbeat_fires_during_stalled_phases_with_advancing_wall_seconds_and_zero_torn_lines() {
        let lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink_lines = Arc::clone(&lines);
        let sink: ProgressSink = Box::new(move |line: &str| {
            sink_lines.lock().unwrap().push(line.to_owned());
        });
        // Use a short interval so we exercise multiple heartbeats in every phase quickly.
        let session = ProgressSession::start_with(
            ProgressPhase::Read,
            2.0,
            Duration::from_millis(40),
            sink,
            false,
        );
        // Stall in Read long enough for >= 2 heartbeats.
        std::thread::sleep(Duration::from_millis(130));
        // Transition to Setup, then warm-up, stalling during warm-up.
        session.enter_setup(Some(2.0));
        {
            let mut state = session.shared.emitter.lock().unwrap();
            state.warmup_depth += 1;
            session.shared.emit_locked(&mut state);
            session.shared.wake.notify_all();
        }
        std::thread::sleep(Duration::from_millis(130));
        {
            let mut state = session.shared.emitter.lock().unwrap();
            state.warmup_depth = 0;
        }
        // Enter Solve, record one step, then stall as if one step takes a long time.
        session.shared.enter_solve(2.0);
        session.shared.update_step(7, 0.25, 30.0);
        std::thread::sleep(Duration::from_millis(130));
        session.shared.emit_solve_end(10, 2.0, 30.0);
        // Enter Write, update atomic write_progress mid-phase, then stall for a heartbeat.
        session.enter_write();
        let wp = session.write_progress();
        wp.reset(4);
        wp.advance(2);
        std::thread::sleep(Duration::from_millis(130));
        wp.finish();
        session.finish();

        let captured = lines.lock().unwrap();
        fn phase_of(line: &str) -> &str {
            let after = line.split("\"phase\":\"").nth(1).expect("phase key");
            after.split('"').next().expect("phase quote")
        }
        fn wall_of(line: &str) -> f64 {
            let after = line
                .split("\"wall_seconds\":")
                .nth(1)
                .expect("wall_seconds");
            after
                .split([',', '}'])
                .next()
                .expect("wall_seconds number")
                .parse()
                .expect("valid f64")
        }

        // Every line is intact JSON-shaped, starts with `{` and ends with `}`, and has
        // monotonically non-decreasing wall_seconds and phase order.
        let mut prev_wall = -1.0_f64;
        let mut prev_rank = 0usize;
        let mut counts = [0usize; 4];
        let mut saw_warmup = false;
        let mut saw_stalled_solve_repeat = 0usize;
        let mut saw_mid_write_fraction = false;
        for (idx, line) in captured.iter().enumerate() {
            assert!(
                line.starts_with("{\"schema\":\"fast-unsteady-progress/v1\",")
                    && line.ends_with('}'),
                "torn line {idx}: {line}"
            );
            let phase = phase_of(line);
            let rank = PROGRESS_PHASES
                .iter()
                .position(|&p| p == phase)
                .unwrap_or_else(|| panic!("unknown phase {phase} in {line}"));
            assert!(
                rank >= prev_rank,
                "phase regressed from {} to {} at line {idx}: {line}",
                PROGRESS_PHASES[prev_rank],
                phase
            );
            prev_rank = rank;
            counts[rank] += 1;

            let wall = wall_of(line);
            assert!(
                wall >= prev_wall,
                "wall_seconds regressed ({wall} < {prev_wall}) at line {idx}: {line}"
            );
            prev_wall = wall;

            if phase != "setup" {
                assert!(
                    !line.contains("\"warmup\""),
                    "warmup leaked outside setup: {line}"
                );
            }
            if phase != "write" {
                assert!(
                    !line.contains("\"write_fraction\""),
                    "write_fraction leaked outside write: {line}"
                );
            }
            if phase == "read" || phase == "setup" {
                assert!(
                    line.contains("\"steps\":0,"),
                    "non-zero steps in {phase}: {line}"
                );
                assert!(
                    line.contains("\"sim_hours\":0,"),
                    "non-zero sim_hours in {phase}: {line}"
                );
            }
            if line.contains("\"warmup\":true") {
                saw_warmup = true;
            }
            if phase == "solve"
                && line.contains("\"steps\":7,")
                && line.contains("\"sim_hours\":0.25,")
            {
                saw_stalled_solve_repeat += 1;
            }
            if phase == "write" && line.contains("\"write_fraction\":0.5000") {
                saw_mid_write_fraction = true;
            }
            let is_last = idx + 1 == captured.len();
            assert!(
                line.ends_with(if is_last {
                    "\"done\":true}"
                } else {
                    "\"done\":false}"
                }),
                "unexpected done flag on line {idx}/{}: {line}",
                captured.len()
            );
        }
        assert!(counts[0] >= 2, "expected >=2 read lines, got {counts:?}");
        assert!(
            counts[1] >= 3,
            "expected >=3 setup/warmup lines, got {counts:?}"
        );
        assert!(counts[2] >= 3, "expected >=3 solve lines, got {counts:?}");
        assert!(counts[3] >= 3, "expected >=3 write lines, got {counts:?}");
        assert!(saw_warmup, "expected warmup:true line during setup");
        assert!(
            saw_stalled_solve_repeat >= 2,
            "expected >=2 repeated solve heartbeats during stalled step, got {saw_stalled_solve_repeat}"
        );
        assert!(
            saw_mid_write_fraction,
            "expected live write_fraction:0.5000 during write"
        );
        let last = captured.last().unwrap();
        assert!(last.contains("\"phase\":\"write\""), "{last}");
        assert!(last.contains("\"write_fraction\":1.0000"), "{last}");
        assert!(last.contains("\"steps\":10,"), "{last}");
        assert!(last.contains("\"done\":true}"), "{last}");
    }

    #[test]
    fn drop_without_finish_stops_heartbeat_promptly_and_emits_no_done() {
        let lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink_lines = Arc::clone(&lines);
        let sink: ProgressSink = Box::new(move |line: &str| {
            sink_lines.lock().unwrap().push(line.to_owned());
        });
        let session = ProgressSession::start_with(
            ProgressPhase::Read,
            1.0,
            Duration::from_secs(60),
            sink,
            false,
        );
        let drop_start = Instant::now();
        drop(session);
        // Must wake immediately via Condvar, NOT sleep for the 60-second interval.
        assert!(
            drop_start.elapsed() < Duration::from_secs(2),
            "drop waited {:?}",
            drop_start.elapsed()
        );
        let captured = lines.lock().unwrap();
        assert_eq!(captured.len(), 1);
        assert!(captured[0].contains("\"phase\":\"read\""));
        assert!(captured[0].ends_with("\"done\":false}"));
    }

    #[test]
    fn one_hz_default_interval_emits_within_two_seconds() {
        let lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink_lines = Arc::clone(&lines);
        let sink: ProgressSink = Box::new(move |line: &str| {
            sink_lines.lock().unwrap().push(line.to_owned());
        });
        let session =
            ProgressSession::start_with(ProgressPhase::Setup, 1.0, JSON_INTERVAL, sink, false);
        std::thread::sleep(Duration::from_millis(1250));
        session.finish();
        let captured = lines.lock().unwrap();
        // Initial line + >= 1 real 1 Hz heartbeat + final done line.
        assert!(
            captured.len() >= 3,
            "expected >=3 lines over 1.25s at 1 Hz, got {}: {captured:?}",
            captured.len()
        );
    }

    #[test]
    fn stop_after_hours_is_off_unset_and_refuses_nonpositive_or_nonfinite_values() {
        let parse = |text: &str| parse_stop_after_hours_os(Some(OsStr::new(text)));
        assert_eq!(parse_stop_after_hours_os(None), Ok(None));
        assert_eq!(parse(""), Ok(None));
        assert_eq!(parse("2.5"), Ok(Some(2.5)));
        for bad in ["0", "-0", "-1", "nan", "NaN", "inf", "-inf", "six"] {
            let error = parse(bad).unwrap_err();
            assert!(error.contains(STOP_AFTER_HOURS_ENV), "{bad}: {error}");
            let flag_err = parse_stop_after_hours_str(STOP_AFTER_HOURS_FLAG, bad).unwrap_err();
            assert!(
                flag_err.contains(STOP_AFTER_HOURS_FLAG),
                "{bad}: {flag_err}"
            );
        }
    }

    #[test]
    fn capped_end_refuses_duration_shorter_than_requested_hours_and_aligns_steps() {
        let step_30 = StepInterval::from(30);
        // Exact multiple of step and output interval:
        assert_eq!(
            capped_end_step_aligned(100, 100 + 86_400, step_30, 6.0),
            Ok(21_700)
        );
        // Exact match with plan duration is allowed (not shorter than requested hours):
        assert_eq!(
            capped_end_step_aligned(100, 100 + 7200, step_30, 2.0),
            Ok(100 + 7200)
        );
        // Non-multiple of step rounds up to the first step reaching/exceeding t0 + hours * 3600:
        // 0.01 h = 36 s -> first 30 s step reaching/exceeding 36 s is 60 s.
        assert_eq!(capped_end_step_aligned(0, 7200, step_30, 0.01), Ok(60));
        // Very small positive hours -> at least 1 step:
        assert_eq!(capped_end_step_aligned(0, 7200, step_30, 1e-9), Ok(30));
        // Float rounding near exact integer second (0.07 * 3600 = 252.00000000000003) stays 252:
        assert_eq!(
            capped_end_step_aligned(0, 7200, StepInterval::from(1), 0.07),
            Ok(252)
        );
        // Fail-closed when plan duration is shorter than requested hours:
        for too_long in [2.001, 3.0, 24.0, 1e300] {
            let err = capped_end_step_aligned(100, 100 + 7200, step_30, too_long).unwrap_err();
            assert!(
                err.contains(STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY),
                "{too_long}: {err}"
            );
            let err_c = capped_end_courant(100, 100 + 7200, too_long).unwrap_err();
            assert!(
                err_c.contains(STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY),
                "{too_long}: {err_c}"
            );
        }
    }

    #[test]
    fn progress_env_switch_rejects_invalid_values() {
        assert_eq!(parse_env_switch(PROGRESS_ENV, None), Ok(false));
        assert_eq!(
            parse_env_switch(PROGRESS_ENV, Some(OsStr::new(""))),
            Ok(false)
        );
        assert_eq!(
            parse_env_switch(PROGRESS_ENV, Some(OsStr::new("0"))),
            Ok(false)
        );
        assert_eq!(
            parse_env_switch(PROGRESS_ENV, Some(OsStr::new("1"))),
            Ok(true)
        );
        let err = parse_env_switch(PROGRESS_ENV, Some(OsStr::new("yes"))).unwrap_err();
        assert!(err.contains(PROGRESS_ENV), "{err}");
    }
}
