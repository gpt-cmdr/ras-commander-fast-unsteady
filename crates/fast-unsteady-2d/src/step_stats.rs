//! Opt-in per-step telemetry of the 2D time loops, for benchmark audits and for
//! `advise --probe-steps`. Off by default; the solution never depends on it.
//!
//! [`STEP_STATS_ENV`] names a CSV file that receives one row per accepted step ([`HEADER`]).
//! [`STOP_AFTER_STEPS_ENV`] ends the run with the typed stop [`PROBE_COMPLETE`] after that many
//! accepted steps that solved a linear system; a run ended that way writes no result. The steps
//! of a dry start solve nothing and say nothing of the cost of the wet ones, so they do not
//! count, but at most [`DRY_LIMIT`] times the limit are taken in all. Neither variable changes a
//! step: a plan that ends before the limit gives its ordinary result.
//!
//! A [`Probe`] is another thing. It may start its rain and boundary series inside the storm and
//! leave out most warm-up steps, so what it computes is not the plan. Only `route::probe` makes a
//! run one, its loop ends with [`PROBE_COMPLETE`] at the end of the plan too, and nothing but the
//! step record comes of it. No environment variable does any of this: [`refuse_probe_settings`]
//! refuses those an earlier build read.

use fast_unsteady_linalg::amg::{AmgOptions, AmgSpdSolver};
use fast_unsteady_linalg::{CsrMatrix, LinearSolver};
use std::cell::RefCell;
use std::ffi::OsStr;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// The CSV file that receives one row per accepted step.
pub const STEP_STATS_ENV: &str = "FAST_UNSTEADY_STEP_STATS";
/// The refusal key of a step record that several solves would write at once.
pub const STEP_STATS_KEY: &str = "output.step_stats";
/// The number of accepted solving steps after which the run stops without writing a result.
pub const STOP_AFTER_STEPS_ENV: &str = "FAST_UNSTEADY_STOP_AFTER_STEPS";
/// The steps a run limited to a number of solving steps takes at most, as a multiple of it.
pub const DRY_LIMIT: u64 = 100;
/// The opening of the error of a run that its step limit ended, and of every probe's.
pub const PROBE_COMPLETE: &str = "run.probe_complete";
/// The refusal key of a run that finds a probe setting in its environment.
pub const PROBE_SETTING_KEY: &str = "run.probe_setting";
/// How the probe settings of an earlier build began. No run reads them.
pub const PROBE_SETTING_PREFIX: &str = "FAST_UNSTEADY_PROBE_";
/// A probe takes the last warm-up steps of the plan's ramp: at least so many, and on a small mesh
/// as many as advance so many cells.
const PROBE_WARMUP_STEPS: usize = 40;
const PROBE_WARMUP_CELL_STEPS: usize = 20_000_000;
/// The iterations after which a sampled multigrid solve gives up.
const SAMPLE_MAX_ITERATIONS: usize = 500;
/// The systems of a step solved at once: more would crowd the memory of a large mesh.
const SAMPLE_THREADS: usize = 8;
/// The time spent on samples after which no further step is sampled.
const SAMPLE_TIME: Duration = Duration::from_secs(60);
/// The stage error (ft) at which the device solver ends a solve.
const DEVICE_STAGE_ERROR: f64 = 1e-6;
/// The columns of [`STEP_STATS_ENV`]. Counts are sums over the areas and the trials of the step.
/// `wet`: cells whose step-start stage is above their bed. `coupled`: rows of the first full
/// matrix of the step with a nonzero off-diagonal entry (0 when nothing was solved). `krylov`:
/// iterations of the `krylov_solves` multigrid solves that were counted: all of the device solver,
/// those sampled by a probe on the CPU, whose time is in no other column. `krylov_failed`: sampled
/// solves that gave no count, because the multigrid solver did not converge or broke down.
pub const HEADER: &str = "step,sim_h,dt_s,wall_ms,cells,wet,coupled,solves,solve_ms,krylov,\
                          krylov_solves,krylov_failed";

/// What a probe takes of a plan, and where it leaves the record of its steps.
#[derive(Debug, Clone, PartialEq)]
pub struct Probe {
    /// The CSV file of its steps ([`HEADER`]).
    pub record: PathBuf,
    /// The solving steps after which it ends. It takes at most [`DRY_LIMIT`] times as many in all.
    pub steps: u64,
    /// The time after which its loop ends, whether a step has solved a system or not.
    pub limit: Duration,
    /// Seconds into the plan's rain and boundary series at which it starts, over the plan's own
    /// initial water: the storm's peak on a dry mesh.
    pub forcing_start_s: f64,
    /// The first solving step and every n-th one also solve their systems with the CPU's algebraic
    /// multigrid and count its iterations, the cost the device solver pays. The steps keep the
    /// solution of the run's own solver.
    pub sample_every: u64,
}

thread_local! {
    /// The probe this thread runs, if it runs one.
    static PROBE: RefCell<Option<Probe>> = const { RefCell::new(None) };
    /// The recorder of the solve that runs on this thread (concurrent storms each have a loop).
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// Makes the runs of this thread probes while it lives. A build without a solver has none.
#[cfg_attr(not(any(feature = "faer", feature = "mkl-link")), allow(dead_code))]
pub(crate) struct Probing(());

#[cfg_attr(not(any(feature = "faer", feature = "mkl-link")), allow(dead_code))]
impl Probing {
    /// Only `route::probe` may call this: it hands no result on.
    pub(crate) fn begin(probe: Probe) -> Self {
        PROBE.set(Some(probe));
        Self(())
    }
}

impl Drop for Probing {
    fn drop(&mut self) {
        PROBE.set(None);
        RECORDER.set(None);
    }
}

/// Whether a variable is a probe setting of an earlier build. Windows takes a name in any case for
/// the same variable.
pub fn is_probe_setting(name: &OsStr) -> bool {
    let name = name.to_string_lossy();
    let start = name.get(..PROBE_SETTING_PREFIX.len());
    start.is_some_and(|start| {
        start == PROBE_SETTING_PREFIX
            || cfg!(windows) && start.eq_ignore_ascii_case(PROBE_SETTING_PREFIX)
    })
}

/// The error of a run that finds a probe setting of an earlier build in its environment. It would
/// not act on one, but whoever set it expects a run that starts inside the storm.
pub fn refuse_probe_settings() -> Result<(), String> {
    let set = std::env::vars_os().find(|(name, value)| is_probe_setting(name) && !value.is_empty());
    match set {
        None => Ok(()),
        Some((name, _)) => Err(format!(
            "{PROBE_SETTING_KEY}: {} is set. Only `advise --probe-steps` starts a plan inside its \
             storm or leaves out warm-up steps, it takes no variable for that, and nothing it \
             computes is a result; unset the variable",
            name.to_string_lossy()
        )),
    }
}

/// The seconds into its forcing at which a probe on this thread starts.
pub(crate) fn forcing_start() -> Option<f64> {
    let start = PROBE.with_borrow(|probe| probe.as_ref().map(|probe| probe.forcing_start_s));
    start.filter(|&seconds| seconds > 0.0)
}

/// The first of `area_steps` warm-up steps to take on an area of `cells`. A probe takes only a
/// last part of them ([`PROBE_WARMUP_STEPS`]); any other run takes them all.
pub(crate) fn first_warmup_step(area_steps: usize, cells: usize) -> usize {
    if PROBE.with_borrow(Option::is_none) {
        return 1;
    }
    let kept = PROBE_WARMUP_CELL_STEPS / cells.max(1);
    area_steps.saturating_sub(kept.max(PROBE_WARMUP_STEPS)) + 1
}

#[derive(Default)]
struct Tally {
    cells: usize,
    wet: usize,
    coupled: usize,
    solves: usize,
    solve: Duration,
    krylov: usize,
    krylov_solves: usize,
    krylov_failed: usize,
}

/// One linear system of a sampled step and the areas its stage error is taken over.
struct System {
    matrix: CsrMatrix,
    rhs: Vec<f64>,
    areas: Vec<f64>,
}

/// The multigrid counts of a probe.
struct Sampler {
    every: u64,
    /// Time left for whole steps.
    budget: Duration,
    /// The systems of the step in progress.
    systems: Vec<System>,
}

/// Iterations of the solves that ended, their number, and the number of those that did not.
#[derive(Debug, Default, PartialEq)]
struct Sampled {
    iterations: usize,
    solves: usize,
    failed: usize,
}

impl System {
    /// Multigrid iterations until the solve would end on the device; `None` when it gives up.
    fn iterations(&self) -> Option<usize> {
        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-9,
            max_iters: SAMPLE_MAX_ITERATIONS,
            ..AmgOptions::default()
        });
        solver.stop_at_row_residuals(self.areas.iter().copied(), DEVICE_STAGE_ERROR);
        let mut solution = vec![0.0; self.rhs.len()];
        let solved = (solver.analyze(&self.matrix.pattern))
            .and_then(|()| solver.factor_solve(&self.matrix, &self.rhs, &mut solution));
        solved.ok().map(|()| solver.last_iterations())
    }
}

impl Sampler {
    /// Whether the step in progress is sampled, after `solving` steps that solved a system: the
    /// first of them, so that a short record has a count, and every n-th.
    fn due(&self, solving: u64) -> bool {
        (solving == 0 || (solving + 1).is_multiple_of(self.every)) && !self.budget.is_zero()
    }

    /// Solve the systems kept, one per core, and count their iterations.
    fn drain(&mut self) -> Sampled {
        let systems = std::mem::take(&mut self.systems);
        if systems.is_empty() {
            return Sampled::default();
        }
        let started = Instant::now();
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let next = AtomicUsize::new(0);
        let [iterations, solves] = [AtomicUsize::new(0), AtomicUsize::new(0)];
        std::thread::scope(|scope| {
            for _ in 0..cores.min(systems.len()).min(SAMPLE_THREADS) {
                scope.spawn(|| {
                    while let Some(system) = systems.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if let Some(count) = system.iterations() {
                            iterations.fetch_add(count, Ordering::Relaxed);
                            solves.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        self.budget = self.budget.saturating_sub(started.elapsed());
        let solves = solves.into_inner();
        Sampled {
            iterations: iterations.into_inner(),
            solves,
            failed: systems.len() - solves,
        }
    }
}

struct Recorder {
    file: Option<File>,
    stop: Option<u64>,
    steps: u64,
    /// Steps that solved a system.
    solving: u64,
    deadline: Option<Instant>,
    last: Instant,
    tally: Tally,
    sampler: Option<Sampler>,
}

impl Recorder {
    fn new(record: Option<&Path>, stop: Option<u64>) -> Result<Self, String> {
        let open = |path: &Path| {
            let mut file = File::create(path)?;
            writeln!(file, "{HEADER}")?;
            Ok::<_, std::io::Error>(file)
        };
        Ok(Self {
            file: (record.map(open).transpose()).map_err(|e| format!("the step record: {e}"))?,
            stop,
            steps: 0,
            solving: 0,
            deadline: None,
            last: Instant::now(),
            tally: Tally::default(),
            sampler: None,
        })
    }

    fn probe(probe: &Probe) -> Result<Self, String> {
        let deadline = Instant::now().checked_add(probe.limit);
        Ok(Self {
            deadline: Some(deadline.ok_or("the time limit of the probe is beyond the clock")?),
            sampler: Some(Sampler {
                every: probe.sample_every.max(1),
                budget: SAMPLE_TIME,
                systems: Vec::new(),
            }),
            ..Self::new(Some(&probe.record), Some(probe.steps))?
        })
    }

    /// The stop a run ends with, `why` it ends.
    fn stopped(&self, why: &str) -> String {
        format!(
            "{PROBE_COMPLETE}: {} steps, {} with a solve{why}",
            self.steps, self.solving
        )
    }
}

fn parse_steps(value: &str) -> Result<Option<u64>, String> {
    match value.trim() {
        "" => Ok(None),
        text => text
            .parse()
            .ok()
            .filter(|&n| n > 0)
            .map(Some)
            .ok_or_else(|| {
                format!("{STOP_AFTER_STEPS_ENV} must be a positive integer, not {value:?}")
            }),
    }
}

/// Start the record of a time loop, after its warm-up.
pub(crate) fn start() -> Result<(), String> {
    refuse_probe_settings()?;
    let recorder = if let Some(probe) = PROBE.with_borrow(Option::clone) {
        Some(Recorder::probe(&probe)?)
    } else {
        let path = std::env::var_os(STEP_STATS_ENV).filter(|v| !v.is_empty());
        let stop = parse_steps(&std::env::var(STOP_AFTER_STEPS_ENV).unwrap_or_default())?;
        (path.is_some() || stop.is_some())
            .then(|| Recorder::new(path.as_deref().map(Path::new), stop))
            .transpose()?
    };
    RECORDER.set(recorder);
    crate::phases::loop_starts();
    Ok(())
}

/// End the record of a time loop that reached the end of the plan. A probe stops there as well:
/// its state is not the plan's, so its loop returns no output.
pub(crate) fn finish() -> Result<(), String> {
    crate::phases::loop_ends();
    let recorder = RECORDER.take();
    if PROBE.with_borrow(Option::is_none) {
        return Ok(());
    }
    Err(recorder.map_or_else(
        || format!("{PROBE_COMPLETE}: without a record"),
        |r| r.stopped(", at the end of the plan"),
    ))
}

/// Whether this thread's loop records its steps.
pub(crate) fn on() -> bool {
    RECORDER.with_borrow(Option::is_some)
}

fn add(change: impl FnOnce(&mut Tally)) {
    RECORDER.with_borrow_mut(|r| {
        if let Some(r) = r {
            change(&mut r.tally);
        }
    });
}

/// The step-start wetness of one area.
pub(crate) fn wetness(stage: &[f64], bed: impl Fn(usize) -> f64) {
    let wet = stage
        .iter()
        .enumerate()
        .filter(|&(i, &z)| z > bed(i))
        .count();
    add(|t| {
        t.cells += stage.len();
        t.wet += wet;
    });
}

/// The rows of `matrix` (upper triangle by rows) that a nonzero off-diagonal entry touches.
pub(crate) fn coupled_rows(matrix: &CsrMatrix) -> usize {
    let pattern = &matrix.pattern;
    let mut coupled = vec![false; pattern.n];
    for row in 0..pattern.n {
        for k in pattern.row_ptr[row]..pattern.row_ptr[row + 1] {
            let column = pattern.col_idx[k];
            if column != row && matrix.values[k] != 0.0 {
                coupled[row] = true;
                coupled[column] = true;
            }
        }
    }
    coupled.into_iter().filter(|&c| c).count()
}

/// The coupled rows of the first solve of an area's step.
pub(crate) fn coupling(matrix: &CsrMatrix) {
    let rows = coupled_rows(matrix);
    add(|t| t.coupled += rows);
}

/// One linear solve on the host.
pub(crate) fn solve(seconds: Duration) {
    add(|t| {
        t.solves += 1;
        t.solve += seconds;
    });
}

/// Keep the system `matrix x = rhs` when its step is one of the sampled. Its multigrid solve ends
/// as the device's does, on the stage error `|r_i| / areas[i]`.
pub(crate) fn sample(matrix: &CsrMatrix, rhs: &[f64], areas: impl Iterator<Item = f64>) {
    RECORDER.with_borrow_mut(|r| {
        let Some(r) = r else { return };
        let solving = r.solving;
        if let Some(sampler) = r.sampler.as_mut().filter(|s| s.due(solving)) {
            sampler.systems.push(System {
                matrix: matrix.clone(),
                rhs: rhs.to_vec(),
                areas: areas.collect(),
            });
        }
    });
}

/// The linear solves of one device step.
#[cfg(feature = "gpu-amg")]
pub(crate) fn device(solves: i32, krylov: i32, solve_ms: f64) {
    add(|t| {
        t.solves += usize::try_from(solves).unwrap_or(0);
        t.krylov += usize::try_from(krylov).unwrap_or(0);
        t.krylov_solves += usize::try_from(solves).unwrap_or(0);
        t.solve += Duration::try_from_secs_f64(solve_ms * 1e-3).unwrap_or_default();
    });
}

/// Record an accepted step; an error ends the loop.
pub(crate) fn accepted(sim_hours: f64, step_seconds: f64) -> Result<(), String> {
    crate::phases::step();
    RECORDER.with_borrow_mut(|slot| {
        let Some(r) = slot else { return Ok(()) };
        r.steps += 1;
        let now = Instant::now();
        let mut t = std::mem::take(&mut r.tally);
        r.solving += u64::from(t.solves > 0);
        if let Some(sampler) = &mut r.sampler {
            let sampled = sampler.drain();
            t.krylov += sampled.iterations;
            t.krylov_solves += sampled.solves;
            t.krylov_failed += sampled.failed;
        }
        if let Some(file) = &mut r.file {
            writeln!(
                file,
                "{},{sim_hours:.6},{step_seconds:.4},{:.3},{},{},{},{},{:.3},{},{},{}",
                r.steps,
                (now - r.last).as_secs_f64() * 1e3,
                t.cells,
                t.wet,
                t.coupled,
                t.solves,
                t.solve.as_secs_f64() * 1e3,
                t.krylov,
                t.krylov_solves,
                t.krylov_failed,
            )
            .map_err(|e| format!("the step record: {e}"))?;
        }
        if (r.stop).is_some_and(|n| r.solving >= n || r.steps >= n.saturating_mul(DRY_LIMIT)) {
            return Err(r.stopped(""));
        }
        // Whether a step has solved or not: a dry plan must end in time too.
        if r.deadline.is_some_and(|deadline| now >= deadline) {
            return Err(r.stopped(", at the time limit"));
        }
        r.last = Instant::now();
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_unsteady_linalg::CsrPattern;

    #[test]
    fn step_limit_accepts_only_positive_integers() {
        assert_eq!(parse_steps(""), Ok(None));
        assert_eq!(parse_steps("10"), Ok(Some(10)));
        for bad in ["0", "-1", "1.5", "ten"] {
            assert!(parse_steps(bad).unwrap_err().contains(STOP_AFTER_STEPS_ENV));
        }
    }

    fn matrix(values: Vec<f64>) -> CsrMatrix {
        // 0-1 coupled, 1-2 stored, 3 alone.
        CsrMatrix {
            pattern: CsrPattern {
                n: 4,
                row_ptr: vec![0, 2, 4, 5, 6],
                col_idx: vec![0, 1, 1, 2, 2, 3],
            },
            values,
        }
    }

    #[test]
    fn coupled_rows_ignore_zero_entries() {
        let matrix = matrix(vec![2.0, -1.0, 2.0, 0.0, 1.0, 1.0]);
        assert_eq!(coupled_rows(&matrix), 2);
    }

    #[test]
    fn a_loop_without_the_switches_records_nothing() {
        RECORDER.set(None);
        wetness(&[1.0], |_| 0.0);
        assert!(!on());
        assert_eq!(accepted(0.1, 60.0), Ok(()));
        assert_eq!(finish(), Ok(()));
    }

    #[test]
    fn the_step_limit_ends_the_loop() {
        RECORDER.set(Some(Recorder::new(None, Some(2)).unwrap()));
        let solving = || solve(Duration::ZERO);
        // A dry step does not count.
        assert_eq!(accepted(0.1, 60.0), Ok(()));
        solving();
        assert_eq!(accepted(0.2, 60.0), Ok(()));
        solving();
        let stop = accepted(0.3, 60.0).unwrap_err();
        assert_eq!(stop, format!("{PROBE_COMPLETE}: 3 steps, 2 with a solve"));
        // A mesh that stays dry stops too.
        RECORDER.with_borrow_mut(|r| {
            let r = r.as_mut().unwrap();
            (r.steps, r.solving) = (2 * DRY_LIMIT - 1, 0);
        });
        assert!(accepted(0.4, 60.0).is_err());
        // So does one whose time is up, dry or not.
        for wet in [false, true] {
            RECORDER.with_borrow_mut(|r| {
                let r = r.as_mut().unwrap();
                (r.steps, r.solving, r.deadline) = (0, 0, Some(Instant::now()));
            });
            if wet {
                solving();
            }
            assert!(accepted(0.5, 60.0).unwrap_err().ends_with("time limit"));
        }
        RECORDER.set(None);
    }

    fn a_probe(record: &str, limit: Duration) -> Probe {
        let file = format!("fu-step-stats-{}-{record}.csv", std::process::id());
        Probe {
            record: std::env::temp_dir().join(file),
            steps: 10,
            limit,
            forcing_start_s: 600.0,
            sample_every: 4,
        }
    }

    /// The end of the plan ends a probe as its limits do, and with the guard its settings go.
    #[test]
    fn a_probe_ends_with_its_stop_at_the_end_of_the_plan_too() {
        assert_eq!(
            (forcing_start(), first_warmup_step(9000, 100_000)),
            (None, 1)
        );
        let probe = a_probe("end", Duration::from_secs(60));
        let record = probe.record.clone();
        let probing = Probing::begin(probe);
        assert_eq!(forcing_start(), Some(600.0));
        // 200 steps of 100,000 cells make 20 million; a large mesh takes 40.
        assert_eq!(first_warmup_step(9000, 100_000), 8801);
        assert_eq!(first_warmup_step(9000, 5_000_000), 8961);
        assert_eq!(first_warmup_step(10, 100_000), 1);
        start().unwrap();
        solve(Duration::ZERO);
        assert_eq!(accepted(0.1, 60.0), Ok(()));
        let end = finish().unwrap_err();
        assert!(end.starts_with(PROBE_COMPLETE) && end.contains("1 steps, 1 with a solve"));
        drop(probing);
        assert_eq!(
            (forcing_start(), first_warmup_step(9000, 100_000)),
            (None, 1)
        );
        assert!(!on());
        assert_eq!(finish(), Ok(()));
        let text = std::fs::read_to_string(&record).unwrap();
        assert_eq!(text.lines().next(), Some(HEADER));
        assert_eq!(text.lines().count(), 2);
        std::fs::remove_file(record).unwrap();
    }

    #[test]
    fn a_time_limit_beyond_the_clock_is_an_error_and_not_a_panic() {
        let probe = a_probe("clock", Duration::from_secs(u64::MAX));
        assert!(Recorder::probe(&probe).err().unwrap().contains("clock"));
    }

    /// The first solving step is sampled, so that a short record has a count, then every n-th.
    #[test]
    fn a_probe_samples_its_first_solving_step_and_every_nth() {
        let mut sampler = Sampler {
            every: 4,
            budget: SAMPLE_TIME,
            systems: Vec::new(),
        };
        let due: Vec<_> = (0..12).filter(|&solving| sampler.due(solving)).collect();
        assert_eq!(due, [0, 3, 7, 11]);
        sampler.budget = Duration::ZERO;
        assert!(!sampler.due(3));
    }

    /// A solve the multigrid solver gives up is counted as such, and never as iterations.
    #[test]
    fn a_failed_sample_is_no_count() {
        let system = |values| System {
            matrix: matrix(values),
            rhs: vec![1.0, 2.0, 3.0, 4.0],
            areas: vec![1.0; 4],
        };
        let good = || system(vec![2.0, -1.0, 2.0, 0.0, 1.0, 1.0]);
        // Not positive definite.
        let bad = system(vec![-2.0, -1.0, -2.0, 0.0, -1.0, -1.0]);
        assert_eq!(bad.iterations(), None);
        let count = good().iterations().unwrap();
        let mut sampler = Sampler {
            every: 1,
            budget: SAMPLE_TIME,
            systems: vec![good(), bad, good()],
        };
        let sampled = Sampled {
            iterations: 2 * count,
            solves: 2,
            failed: 1,
        };
        assert_eq!(sampler.drain(), sampled);
        assert_eq!(sampler.drain(), Sampled::default());
    }
}
