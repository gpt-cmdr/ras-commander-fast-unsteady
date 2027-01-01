//! The step controller and the clock of a run.

use super::engine::{Engine, Ledger};
use super::par::{GRAIN, SERIAL};
use super::problem::{Plan, Problem, TICKS_PER_SECOND, seconds};
use crate::quarantine::{Mode2Error, PhysicsMode, UnqualifiedMode2Token};

/// Global steps to the end of a base time step from which on they are made equal.
const EVEN_STEPS: i64 = 8;
/// A run has failed when its stable step falls under this many ticks, or when a refused step would
/// have to be halved to less. What is left of a base time step may be shorter: see [`next_step`].
const LEAST_STEP: i64 = 10;
/// A step may exceed the one before it by one part in this many, or by one tick.
const GROWTH: i64 = 20;

/// Saved rows of a run, `f32` as HEC-RAS saves them.
#[derive(Debug, Clone, Default)]
pub struct Rows {
    /// Seconds from the start of the window.
    pub time: Vec<f64>,
    pub depth: Vec<Vec<f32>>,
    pub velocity: Vec<Vec<f32>>,
    pub flow: Vec<Vec<f32>>,
    /// Of each culvert barrel; the depths are of the cells at its two ends.
    pub culvert_flow: Vec<Vec<f32>>,
    pub culvert_velocity: Vec<Vec<f32>>,
    pub culvert_depth: Vec<Vec<f32>>,
}

impl Rows {
    /// Keeps a row of the culverts, looked at as the others are. `depth` is the row of the cells.
    pub(super) fn culverts(
        &mut self,
        p: &Problem,
        t: f64,
        depth: &[f32],
        saved: impl Fn(usize) -> (f64, f64),
    ) -> Result<(), Mode2Error> {
        let (mut flow, mut velocity, mut outside) = (vec![], vec![], vec![]);
        for (i, b) in p.culverts.iter().enumerate() {
            let (q, v) = saved(i);
            flow.push(q as f32);
            velocity.push(v as f32);
            outside.extend(b.ends.map(|e| depth[e.cell as usize]));
        }
        sound("Culvert Flow", t, &flow)?;
        sound("Culvert Velocity", t, &velocity)?;
        self.culvert_flow.push(flow);
        self.culvert_velocity.push(velocity);
        self.culvert_depth.push(outside);
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
pub struct Report {
    pub rows: Rows,
    pub steps: u64,
    pub retries: u64,
    /// Times a step was taken again with finer levels, which is not a refusal.
    pub refined: u64,
    pub warm_up_steps: u64,
    pub start_volume: f64,
    pub end_volume: f64,
    pub ledger: Ledger,
    /// Cumulative rain volumes in physical cell order for the infiltration extension.
    pub rain_by_cell: Option<Vec<super::infiltration::Volumes>>,
    pub wall_s: f64,
}

impl Report {
    /// Volume gained less volume brought in, over all that was brought in and held.
    pub fn volume_error(&self) -> f64 {
        let l = &self.ledger;
        let gained = self.end_volume - self.start_volume;
        let brought = l.inflow + l.sources + l.rain;
        let scale = self.start_volume.abs() + l.inflow + l.sources + l.rain;
        (gained - (brought - l.outflow)) / scale.max(1.0)
    }

    /// Fails unless the rows have the shape of the problem and run from its start to its end, and
    /// every time, volume and saved value is a finite number.
    pub fn check(&self, p: &Problem) -> Result<(), Mode2Error> {
        let bad = |what: String| {
            Err(Mode2Error::Solver(format!(
                "the result is not sound: {what}"
            )))
        };
        if self.rain_by_cell.as_ref().map(Vec::len) != p.infiltration.as_ref().map(|_| p.mesh.nc) {
            return bad("rain ledger does not fit the loss layer".into());
        }
        if let Some(cells) = &self.rain_by_cell {
            for cell in cells {
                cell.check()?;
            }
            let total: super::infiltration::Volumes = cells.iter().copied().sum();
            total.check()?;
            // The hydraulic ledger reduces by blocks per step, then adds over time.
            let tol = (self.steps as f64 + 1024.0) * f64::EPSILON * total.gross;
            if (total.excess - self.ledger.rain - self.ledger.rain_missed).abs() > tol
                || (total.missed - self.ledger.rain_missed).abs() > tol
            {
                return bad("rain ledger disagrees with the hydraulic step totals".into());
            }
        }
        let time = &self.rows.time;
        let ends = [time.first(), time.last()].map(|t| t.copied());
        if ends != [Some(0.0), Some(seconds(p.plan.duration))]
            || time.windows(2).any(|w| !(w[1] > w[0]))
        {
            return bad("its times do not rise from the start of the plan to its end".into());
        }
        for (name, rows, width) in [
            ("Cell Depth", &self.rows.depth, p.mesh.nc),
            ("Face Velocity", &self.rows.velocity, p.mesh.nf),
            ("Face Flow", &self.rows.flow, p.mesh.nf),
            ("Culvert Flow", &self.rows.culvert_flow, p.culverts.len()),
            (
                "Culvert Velocity",
                &self.rows.culvert_velocity,
                p.culverts.len(),
            ),
            (
                "Culvert Outside Depth",
                &self.rows.culvert_depth,
                2 * p.culverts.len(),
            ),
        ] {
            if rows.len() != time.len() {
                return bad(format!(
                    "{name} has {} rows for {} times",
                    rows.len(),
                    time.len()
                ));
            }
            for (row, t) in rows.iter().zip(time) {
                if row.len() != width {
                    return bad(format!(
                        "{name} at {t} s has {} of {width} values",
                        row.len()
                    ));
                }
                sound(name, *t, row)?;
            }
        }
        let l = &self.ledger;
        for (name, value) in [
            ("Start Volume", self.start_volume),
            ("End Volume", self.end_volume),
            ("Boundary Inflow", l.inflow),
            ("Boundary Outflow", l.outflow),
            ("Internal Sources", l.sources),
            ("Inflow Not Entered", l.not_entered),
            ("Rain", l.rain),
            ("Rain Not Taken", l.rain_missed),
            ("Volume Error", self.volume_error()),
        ] {
            if !value.is_finite() {
                return bad(format!("{name} is {value}"));
            }
        }
        Ok(())
    }
}

/// Fails at a value of a saved row that is not a finite number, or at a depth below zero.
pub(super) fn sound(name: &str, t: f64, row: &[f32]) -> Result<(), Mode2Error> {
    let depth = name == "Cell Depth";
    match row
        .iter()
        .position(|v| !v.is_finite() || (depth && *v < 0.0))
    {
        None => Ok(()),
        Some(i) => Err(Mode2Error::Solver(format!(
            "the result is not sound: {name} {i} is {} at {t} s",
            row[i]
        ))),
    }
}

/// What the clock drives: the engine, the one on a CUDA device, or a stand-in in a test. One clock
/// drives them all, so that they choose the same steps. A call fails when a device does.
pub(super) trait Steps {
    /// The longest stable step on the finest level (s) at time `t`.
    fn limits(&mut self, t: i64, ramp: f64) -> Result<f64, Mode2Error>;
    /// Takes a step of `g` ticks, or refuses it and leaves the state as it was.
    fn step(&mut self, g: i64, again: bool) -> Result<bool, Mode2Error>;
}

impl Steps for Engine<'_> {
    fn limits(&mut self, t: i64, ramp: f64) -> Result<f64, Mode2Error> {
        Ok(Engine::limits(self, t, ramp))
    }
    fn step(&mut self, g: i64, again: bool) -> Result<bool, Mode2Error> {
        Engine::step(self, g, again)
    }
}

#[derive(Debug, Default)]
pub(super) struct Clock {
    /// The last global step, in ticks; the next is at most a twentieth longer.
    last: Option<i64>,
    pub steps: u64,
    pub retries: u64,
}

/// The next global step when `left` ticks of a base time step remain and a step of `stable` ticks
/// is the longest that is stable; `None` when that is under [`LEAST_STEP`].
///
/// Near the end of the base step the rest is cut into equal steps. Such a step may be shorter than
/// [`LEAST_STEP`], as 5 and 6 ticks for a rest of 11 at a stable step of 10: it is stable, and
/// nothing longer fits. So a rest never fails a run, whatever its length, and the steps add up to
/// it to the tick.
fn next_step(left: i64, stable: f64, last: Option<i64>) -> Option<i64> {
    // Written so that a limit that is not a number fails.
    if !(stable >= LEAST_STEP as f64) {
        return None;
    }
    let mut longest = last.map_or(left, |g| g + (g / GROWTH).max(1)).min(left);
    if stable < longest as f64 {
        longest = stable as i64;
    }
    let n = (left + longest - 1) / longest;
    Some(if n > EVEN_STEPS { longest } else { left / n })
}

/// Runs from `from` to `from + length`, a whole number of base steps. `forcing` gives the time the
/// boundary flows are read at and the scale they get.
pub(super) fn advance(
    e: &mut impl Steps,
    plan: &Plan,
    clock: &mut Clock,
    from: i64,
    length: i64,
    forcing: &dyn Fn(i64) -> (i64, f64),
) -> Result<(), Mode2Error> {
    let mut left = length;
    let coarse = f64::from(1u32 << (plan.levels - 1));
    while left > 0 {
        let now = from + length - left;
        let (at, ramp) = forcing(now);
        let limit = plan.safety * e.limits(at, ramp)? * coarse;
        let Some(mut g) = next_step(left, limit * TICKS_PER_SECOND as f64, clock.last) else {
            return Err(Mode2Error::Solver(format!(
                "at {} s the longest stable step is {limit:e} s",
                seconds(now)
            )));
        };
        let mut again = false;
        while !e.step(g, again)? {
            g /= 2;
            clock.retries += 1;
            again = true;
            if g < LEAST_STEP {
                return Err(Mode2Error::Solver(format!(
                    "at {} s a cell's stage moves too far, or a value stops being a number, at \
                     any step",
                    seconds(now)
                )));
            }
        }
        left -= g;
        clock.last = Some(g);
        clock.steps += 1;
    }
    Ok(())
}

/// Base step of the warm-up, whatever the plan's own (1 s).
pub(super) const WARM_UP_STEP: i64 = 10_000_000;

/// Runs a problem on one thread. The token is the caller's opt-in to `ras2025-explicit`.
pub fn run(token: &UnqualifiedMode2Token, p: &Problem) -> Result<Report, Mode2Error> {
    run_on(token, p, 1)
}

/// Runs a problem on `threads` threads. The result is that of [`run`] to the bit.
pub fn run_on(
    token: &UnqualifiedMode2Token,
    p: &Problem,
    threads: usize,
) -> Result<Report, Mode2Error> {
    let grain = if threads > 1 { GRAIN } else { SERIAL };
    run_in_tasks_of(token, p, threads, grain)
}

/// As [`run_on`], with the least number of cells or faces that are worth another thread.
pub(super) fn run_in_tasks_of(
    token: &UnqualifiedMode2Token,
    p: &Problem,
    threads: usize,
    grain: usize,
) -> Result<Report, Mode2Error> {
    if token.mode() != PhysicsMode::Ras2025Explicit {
        return Err(Mode2Error::NotOptedIn {
            mode: PhysicsMode::Ras2025Explicit,
        });
    }
    p.check()?;
    let solve = || solve(token, p, grain);
    if threads <= 1 {
        return solve();
    }
    // The whole run is on the pool, so that no loop has to wake it from outside.
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("ras2025-{i}"))
        .build()
        .map_err(|e| Mode2Error::Solver(format!("{threads} threads: {e}")))?
        .install(solve)
}

pub(super) fn solve(
    token: &UnqualifiedMode2Token,
    p: &Problem,
    grain: usize,
) -> Result<Report, Mode2Error> {
    let started = std::time::Instant::now();
    let mut e = Engine::new(p, grain);
    let mut clock = Clock::default();
    let mut report = Report::default();
    let base = p.plan.base_step;
    if p.plan.warm_up > 0 {
        // From dry, with the first flows brought up over half the time and then held.
        let warm = p.plan.warm_up;
        let rise = |t: i64| (0, (2.0 * (t as f64) / warm as f64).min(1.0));
        let mut t = 0;
        while t < warm {
            let length = WARM_UP_STEP.min(warm - t);
            advance(&mut e, &p.plan, &mut clock, t, length, &rise)?;
            t += length;
        }
        report.warm_up_steps = clock.steps;
        clock.steps = 0;
        e.ledger = Ledger::default();
        e.hold_sources();
    } else {
        e.set(&p.depth, &p.velocity);
    }
    e.open_weather(token.first_step_dry_rain());
    report.start_volume = e.volume();
    // A value may be finite and still too large for the `f32` it is saved as, so the rows are
    // looked at as they are saved: the run stops there and not at its end.
    let save = |e: &Engine, t: i64, rows: &mut Rows| {
        let t = seconds(t);
        let depth: Vec<f32> = (0..p.mesh.nc).map(|c| e.saved_depth(c)).collect();
        let velocity: Vec<f32> = e.state.u.iter().map(|&u| u as f32).collect();
        let flow: Vec<f32> = (0..p.mesh.nf).map(|f| e.saved_flow(f)).collect();
        sound("Cell Depth", t, &depth)?;
        sound("Face Velocity", t, &velocity)?;
        sound("Face Flow", t, &flow)?;
        rows.culverts(p, t, &depth, |i| e.saved_culvert(i))?;
        rows.time.push(t);
        rows.depth.push(depth);
        rows.velocity.push(velocity);
        rows.flow.push(flow);
        Ok(())
    };
    // The first row carries the boundary flows of the first step.
    e.limits(0, 1.0);
    save(&e, 0, &mut report.rows)?;
    let mut t = 0;
    while t < p.plan.duration {
        let length = base.min(p.plan.duration - t);
        advance(&mut e, &p.plan, &mut clock, t, length, &|t| (t, 1.0))?;
        t += length;
        if t % p.plan.output_every == 0 || t == p.plan.duration {
            save(&e, t, &mut report.rows)?;
        }
    }
    report.steps = clock.steps;
    report.retries = clock.retries;
    report.refined = e.refined;
    report.end_volume = e.volume();
    report.rain_by_cell = e.storm.map(super::infiltration::Storm::finish);
    report.ledger = e.ledger;
    report.check(p)?;
    report.wall_s = started.elapsed().as_secs_f64();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stands in for the engine: every step up to `stable` ticks is stable, and the steps numbered
    /// in `refuse` are refused.
    struct Fake {
        stable: f64,
        refuse: Vec<usize>,
        tried: usize,
        /// The time each limit was asked at, and the steps taken.
        at: Vec<i64>,
        taken: Vec<i64>,
    }

    impl Steps for Fake {
        fn limits(&mut self, t: i64, _: f64) -> Result<f64, Mode2Error> {
            self.at.push(t);
            Ok(self.stable / TICKS_PER_SECOND as f64)
        }
        fn step(&mut self, g: i64, _: bool) -> Result<bool, Mode2Error> {
            assert!(g >= 1 && g as f64 <= self.stable * 1.000_001, "{g}");
            let good = !self.refuse.contains(&self.tried);
            self.tried += 1;
            if good {
                self.taken.push(g);
            }
            Ok(good)
        }
    }

    /// Two base steps of `length` ticks, with a row saved after each.
    fn walk(length: i64, stable: f64, refuse: &[usize]) -> (Result<(), Mode2Error>, Fake, Clock) {
        let mut e = Fake {
            stable,
            refuse: refuse.to_vec(),
            tried: 0,
            at: vec![],
            taken: vec![],
        };
        let plan = Plan {
            start: 0,
            duration: 2 * length,
            warm_up: 0,
            base_step: length,
            output_every: length,
            levels: 1,
            safety: 1.0,
            least_outflow_step: 0.0,
            damp_ratio: 0.0,
            advection: true,
            implicit: 0.0,
            symmetric: true,
            global: false,
            mixing: None,
        };
        let mut clock = Clock::default();
        for from in [0, length] {
            if let Err(x) = advance(&mut e, &plan, &mut clock, from, length, &|t| (t, 1.0)) {
                return (Err(x), e, clock);
            }
            assert_eq!(
                e.taken.iter().sum::<i64>(),
                from + length,
                "{length}: {:?}",
                e.taken
            );
        }
        (Ok(()), e, clock)
    }

    #[test]
    fn a_rest_of_any_length_is_reached_to_the_tick() {
        for length in (1..=130).chain([1000, 1_000_003]) {
            for stable in [10.5, 11.5, 15.5, 19.5, 20.5, 5000.5] {
                let (done, e, clock) = walk(length, stable, &[]);
                assert_eq!(done, Ok(()), "{length} at {stable}");
                assert_eq!(clock.steps as usize, e.taken.len());
            }
        }
        let first = |left: i64| next_step(left, 10.5, None);
        assert_eq!([9, 10, 11, 19, 20].map(first), [9, 10, 5, 9, 10].map(Some));
        assert_eq!(walk(11, 10.5, &[]).1.taken, [5, 6, 5, 6]);
    }

    #[test]
    fn a_stable_step_that_is_too_short_fails_before_anything_moves() {
        for stable in [9.99, 0.0, f64::NAN] {
            for left in [5, 9, 11, 1000] {
                assert_eq!(next_step(left, stable, None), None);
            }
            let (done, e, _) = walk(20, stable, &[]);
            assert!(
                done.unwrap_err()
                    .to_string()
                    .contains("longest stable step")
            );
            assert!(e.taken.is_empty());
        }
    }

    #[test]
    fn halved_steps_still_end_on_the_time_of_a_row() {
        // Among them the last step before the first row and the first step after it.
        let (done, e, clock) = walk(400, 400.5, &[0, 2, 4, 7]);
        assert_eq!(done, Ok(()));
        assert_eq!(clock.retries, 4);
        assert_eq!(e.taken[..5], [200, 100, 50, 50, 25]);
        assert_eq!(e.taken.iter().sum::<i64>(), 800);
        assert!(e.at.contains(&400), "{:?}", e.at);
        // Refused again and again, a step is halved to no less than ten ticks.
        let (done, e, _) = walk(40, 40.5, &[0, 1, 2]);
        assert!(done.unwrap_err().to_string().contains("at any step"));
        assert!(e.taken.is_empty());
    }

    #[test]
    fn a_step_grows_from_any_length() {
        let mut g = LEAST_STEP;
        for _ in 0..60 {
            let next = next_step(i64::MAX / 4, f64::INFINITY, Some(g)).unwrap();
            assert!(next > g && next - g <= (g / GROWTH).max(1));
            g = next;
        }
    }
}
