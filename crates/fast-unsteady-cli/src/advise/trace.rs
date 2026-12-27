//! From the steps of short probes to the totals of a storm.
//!
//! A probe takes the first steps of the plan, and a second one starts at the peak of its rain and
//! inflow. Beyond them the storm is integrated over its window: each of its spans takes the steps
//! probed at the nearest depth of water fallen so far. A start that solved nothing goes on, dry
//! step after dry step, until more water has come than it saw. Past the deepest probed state, two laws of
//! overland flow go on: the Courant-limited step shrinks as `depth^(-2/3)` (Manning's velocity) in
//! the halvings of the plan, and the wet share grows by the power of the depth it was seen to
//! follow, at most the square (runoff over the losses still to fill).

use fast_unsteady_2d::step_stats;
use fast_unsteady_2d::storm::Storm;

/// One line of the [`step_stats`] record.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Row {
    pub hours: f64,
    pub step_s: f64,
    pub wall_ms: f64,
    pub cells: f64,
    pub wet: f64,
    pub coupled: f64,
    pub solves: f64,
    pub solve_ms: f64,
    pub krylov: f64,
    /// The solves `krylov` counts, and those sampled that gave no count.
    pub krylov_solves: f64,
    pub krylov_failed: f64,
}

impl Row {
    pub fn coupled_share(&self) -> f64 {
        self.coupled / self.cells.max(1.0)
    }
}

/// The steps of a probe that began `start_s` into the forcing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Trace {
    pub start_s: f64,
    pub rows: Vec<Row>,
}

impl Trace {
    /// The record of a probe that sampled its first solving step and every `sample_every`-th.
    pub fn parse(csv: &str, start_s: f64, sample_every: u64) -> Result<Self, String> {
        let mut lines = csv.lines();
        if lines.next() != Some(step_stats::HEADER) {
            return Err("the probe wrote no step record".into());
        }
        let rows = lines.map(|line| {
            let values: Result<Vec<f64>, _> = line.split(',').map(str::parse).collect();
            match values.as_deref() {
                Ok(
                    &[
                        _,
                        hours,
                        step_s,
                        wall_ms,
                        cells,
                        wet,
                        coupled,
                        solves,
                        solve_ms,
                        krylov,
                        krylov_solves,
                        krylov_failed,
                    ],
                ) => Ok(Row {
                    hours,
                    step_s,
                    wall_ms,
                    cells,
                    wet,
                    coupled,
                    solves,
                    solve_ms,
                    krylov,
                    krylov_solves,
                    krylov_failed,
                }),
                _ => Err(format!("unreadable step record {line:?}")),
            }
        });
        let mut rows = rows.collect::<Result<Vec<_>, _>>()?;
        let sampled = rows.iter().filter(|row| row.krylov_solves > 0.0).count();
        let mut solving = (0..rows.len()).filter(|&i| rows[i].solves > 0.0);
        if let (Some(first), Some(second)) = (solving.next(), solving.next()) {
            // The first solving step carries the analysis of the matrix: it takes the times of the
            // next.
            let scale = rows[first].solves / rows[second].solves;
            let next = rows[second];
            rows[first].solve_ms = next.solve_ms * scale;
            rows[first].wall_ms = next.wall_ms - next.solve_ms + next.solve_ms * scale;
            // Its count stands in for later ones a short record does not have. A longer record
            // keeps to the every n-th steps behind the errors in `docs/advise.md`.
            if sample_every > 1 && sampled > 1 {
                (rows[first].krylov, rows[first].krylov_solves) = (0.0, 0.0);
            }
        }
        Ok(Self { start_s, rows })
    }

    pub fn solving(&self) -> impl DoubleEndedIterator<Item = &Row> + Clone {
        self.rows.iter().filter(|row| row.solves > 0.0)
    }

    /// Seconds of the window the probe covered.
    pub fn span_s(&self) -> f64 {
        self.rows.last().map_or(0.0, |row| row.hours * 3600.0)
    }

    /// The coupled share of the last solving step.
    pub fn last_coupled(&self) -> Option<f64> {
        let last = self.solving().next_back()?;
        (last.cells > 0.0).then(|| last.coupled_share())
    }

    /// Whether the start is a dry one: it took steps and none of them solved a system, or the last
    /// that did coupled less than `share` of the cells. `None` for an empty record.
    pub fn dry(&self, share: f64) -> Option<bool> {
        let steps = !self.rows.is_empty();
        steps.then(|| self.last_coupled().is_none_or(|last| last < share))
    }

    /// The solves whose multigrid iterations were counted, and those sampled that gave no count.
    pub fn sampled(&self) -> [f64; 2] {
        let sum = |of: fn(&Row) -> f64| self.rows.iter().map(of).sum::<f64>();
        [sum(|row| row.krylov_solves), sum(|row| row.krylov_failed)]
    }

    /// Whether the only count is that of the first solving step. It stands in for the later ones,
    /// whose systems are harder: more of their cells are wet.
    pub fn stand_in(&self) -> bool {
        let rows = self.solving().enumerate();
        let counted = rows.filter(|(_, row)| row.krylov_solves > 0.0);
        counted.map(|(at, _)| at).eq([0])
    }

    /// The multigrid iterations per solve of those counted.
    pub fn iterations(&self) -> Option<f64> {
        let counted = self.rows.iter().filter(|row| row.krylov_solves > 0.0);
        let [solves, _] = self.sampled();
        (solves > 0.0).then(|| counted.map(|row| row.krylov).sum::<f64>() / solves)
    }

    /// The dry steps of the probe and `more` like them: their number and seconds.
    fn dry_steps(&self, more: f64) -> (f64, f64) {
        let dry = self.rows.iter().filter(|row| row.solves == 0.0);
        let (count, seconds) = dry.fold((0.0, 0.0), |(count, seconds), row| {
            (count + 1.0, seconds + row.wall_ms / 1e3)
        });
        (count + more, seconds * (1.0 + more / f64::max(count, 1.0)))
    }
}

/// How the plan steps through its window.
#[derive(Debug, Clone, Copy)]
pub struct Clock {
    pub window_s: f64,
    /// The shortest step of the Courant control.
    pub shortest_s: f64,
}

/// Sums over the steps of a storm.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Totals {
    /// Steps that solve a system, and those that do not.
    pub steps: f64,
    pub dry_steps: f64,
    pub solves: f64,
    /// Solves and steps weighted by the coupled share of the cells.
    pub coupled_solves: f64,
    pub coupled_steps: f64,
    /// Multigrid iterations of all solves.
    pub iterations: f64,
    /// Time inside and outside the solver on the probed machine.
    pub solve_s: f64,
    pub other_s: f64,
}

/// The rows averaged for one state of the storm.
const NEAREST: usize = 3;
/// The solves of a step after the step halves, against those before.
const SOLVES_PER_HALVING: f64 = 0.9;
/// Multigrid iterations go with the square root of the step, as the condition number does with
/// the step.
const ITERATIONS_PER_HALVING: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Host time of a device step beyond the deepest probed state, against the last probed: the solver
/// rebuilds its hierarchy less often once the wet front has settled.
const SETTLED_HOST: f64 = 0.65;

/// Rows of the probes by the depth of water since the start of each.
struct Table<'a>(Vec<(f64, &'a Row)>);

impl<'a> Table<'a> {
    /// The onset's rows, and the peak's beyond the depth the onset reached.
    fn new(onset: &'a Trace, peak: Option<&'a Trace>, water: &dyn Fn(f64) -> f64) -> Self {
        let mut rows = Vec::new();
        for trace in std::iter::once(onset).chain(peak) {
            let deepest = rows.last().map_or(f64::NEG_INFINITY, |&(depth, _)| depth);
            let start = water(trace.start_s);
            let depth = |row: &Row| water(trace.start_s + row.hours * 3600.0) - start;
            let solving = trace.solving().map(|row| (depth(row), row));
            rows.extend(solving.filter(|&(depth, _)| depth > deepest || trace.start_s == 0.0));
        }
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self(rows)
    }

    fn sampled(&self) -> Self {
        let sampled = self.0.iter().filter(|(_, row)| row.krylov_solves > 0.0);
        Self(sampled.copied().collect())
    }

    fn deepest(&self) -> f64 {
        self.0.last().map_or(0.0, |&(depth, _)| depth)
    }

    /// The mean of `value` over the `count` rows nearest to `depth`: the last ones beyond them.
    fn mean(&self, depth: f64, count: usize, value: impl Fn(&Row) -> f64) -> f64 {
        let mut near: Vec<_> = self.0.iter().rev().collect();
        if depth < self.deepest() {
            near.reverse();
            near.sort_by(|a, b| (a.0 - depth).abs().total_cmp(&(b.0 - depth).abs()));
        }
        near.truncate(count);
        near.iter().map(|(_, row)| value(row)).sum::<f64>() / near.len().max(1) as f64
    }
}

/// What lies beyond the deepest probed state.
struct Beyond {
    deepest: f64,
    step_s: f64,
    /// The depth at which the last step length was first taken.
    halved_at: f64,
    most_halvings: f64,
    share: f64,
    /// Power of the depth the coupled share follows.
    spread: f64,
}

impl Beyond {
    fn new(table: &Table, clock: &Clock) -> Self {
        let deepest = table.deepest().max(1e-9);
        let last = table.0.last().map(|&(_, row)| *row).unwrap_or_default();
        let same = table.0.iter().rev();
        let same = same.take_while(|(_, row)| row.step_s == last.step_s);
        let halved_at = same.last().map_or(deepest, |&(depth, _)| depth).max(1e-9);
        let half = |a: &&(f64, &Row), b: &&(f64, &Row)| {
            let far = |x: f64| (x - 0.5 * deepest).abs();
            far(a.0).total_cmp(&far(b.0))
        };
        let spread = table.0.iter().min_by(half).map_or(0.0, |&(depth, row)| {
            let share = last.coupled_share().max(1e-9) / row.coupled_share().max(1e-9);
            share.ln() / (deepest / depth.max(1e-9)).max(1.01).ln()
        });
        Self {
            deepest,
            step_s: last.step_s,
            halved_at,
            most_halvings: (last.step_s / clock.shortest_s).log2().max(0.0),
            share: last.coupled_share(),
            spread: spread.clamp(0.0, 2.0),
        }
    }

    /// The halvings of the step at `depth`, past the deepest probed state.
    fn halvings(&self, depth: f64) -> f64 {
        let courant = (2.0 / 3.0 * (depth / self.halved_at).log2()).floor();
        courant.clamp(0.0, self.most_halvings)
    }

    fn coupled(&self, depth: f64) -> f64 {
        (self.share * (depth / self.deepest).powf(self.spread)).min(1.0)
    }
}

/// The totals of the storm: from the probes of the host and, second, from those of a device,
/// which take the same steps but record no cells. A host that counted no multigrid solve is given
/// `prior_iterations` for each.
pub fn totals(
    host: (&Trace, Option<&Trace>),
    device: Option<(&Trace, Option<&Trace>)>,
    storm: Option<&Storm>,
    clock: &Clock,
    prior_iterations: f64,
) -> (Totals, Option<Totals>) {
    const SPANS: usize = 1000;
    let water = |seconds: f64| storm.map_or(0.0, |storm| storm.water_at(seconds));
    let table = Table::new(host.0, host.1, &water);
    if table.0.is_empty() {
        return (Totals::default(), None);
    }
    let sampled = table.sampled();
    let beyond = Beyond::new(&table, clock);
    let on_device = device.map(|(onset, peak)| Table::new(onset, peak, &water));
    let on_device = on_device.filter(|table| !table.0.is_empty());
    let (mut on_host, mut on_card) = (Totals::default(), Totals::default());
    let mut add =
        |steps: f64, depth: f64, halvings: f64, solves: f64, coupled: f64, own: Option<&Row>| {
            let fewer = SOLVES_PER_HALVING.powf(halvings);
            let easier = ITERATIONS_PER_HALVING.powf(halvings);
            let near = |value: fn(&Row) -> f64| {
                own.map_or_else(|| table.mean(depth, NEAREST, value), value)
            };
            let per_solve = if sampled.0.is_empty() {
                prior_iterations
            } else {
                sampled.mean(depth, 2, |row| row.krylov / row.krylov_solves)
            };
            on_host.steps += steps;
            on_host.solves += steps * solves;
            on_host.coupled_solves += steps * solves * coupled;
            on_host.coupled_steps += steps * coupled;
            on_host.iterations += steps * solves * per_solve * easier;
            on_host.solve_s += steps * near(|row| row.solve_ms) * fewer / 1e3;
            on_host.other_s += steps * near(|row| row.wall_ms - row.solve_ms) / 1e3;
            if let Some(table) = &on_device {
                let near = |value: fn(&Row) -> f64| table.mean(depth, NEAREST, value);
                let wider = (coupled / beyond.share.max(1e-3)).max(1.0);
                let (wider, settled) = if depth > beyond.deepest {
                    (wider, SETTLED_HOST)
                } else {
                    (1.0, 1.0)
                };
                on_card.steps += steps;
                on_card.solves += steps * near(|row| row.solves) * fewer;
                on_card.iterations += steps * near(|row| row.krylov) * fewer * easier;
                on_card.solve_s += steps * near(|row| row.solve_ms) * fewer * easier * wider / 1e3;
                on_card.other_s += steps * settled * near(|row| row.wall_ms - row.solve_ms) / 1e3;
            }
        };
    for row in host.0.solving() {
        let depth = water(row.hours * 3600.0);
        add(1.0, depth, 0.0, row.solves, row.coupled_share(), Some(row));
    }
    let probed = host.0.span_s();
    // A start that solved nothing: its steps go on until the storm brings more water than it saw.
    let still_dry = (probed > 0.0 && host.0.solving().next().is_none()).then(|| water(probed));
    let mut dry_s = 0.0;
    let span = clock.window_s / SPANS as f64;
    for k in 0..SPANS {
        let end = (k + 1) as f64 * span;
        let begin = probed.max(k as f64 * span);
        if end <= begin {
            continue;
        }
        let depth = water(0.5 * (begin + end));
        if still_dry.is_some_and(|seen| depth <= seen) {
            dry_s += end - begin;
            continue;
        }
        let mut per_second = table.mean(depth, NEAREST, |row| 1.0 / row.step_s.max(1e-3));
        let mut solves = table.mean(depth, NEAREST, |row| row.solves);
        let mut coupled = table.mean(depth, NEAREST, Row::coupled_share);
        let mut halvings = 0.0;
        if depth > beyond.deepest {
            coupled = coupled.max(beyond.coupled(depth)).min(1.0);
            halvings = beyond.halvings(depth);
            if halvings > 0.0 {
                per_second = halvings.exp2() / beyond.step_s;
                solves = (solves * SOLVES_PER_HALVING.powf(halvings)).max(1.0);
            }
        }
        add(
            (end - begin) * per_second,
            depth,
            halvings,
            solves,
            coupled,
            None,
        );
    }
    let more = dry_s * host.0.rows.len() as f64 / probed.max(1e-9);
    let (dry_steps, dry_seconds) = host.0.dry_steps(more);
    on_host.dry_steps = dry_steps;
    on_card.dry_steps = dry_steps;
    on_host.other_s += dry_seconds;
    on_card.other_s += device.map_or(0.0, |(onset, _)| onset.dry_steps(more).1);
    (on_host, on_device.is_some().then_some(on_card))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(start_s: f64, rows: &[(f64, f64, f64, f64)]) -> Trace {
        let row = |&(seconds, step_s, coupled, solves): &(f64, f64, f64, f64)| Row {
            hours: seconds / 3600.0,
            step_s,
            wall_ms: 30.0,
            cells: 100.0,
            wet: coupled,
            coupled,
            solves,
            solve_ms: 10.0,
            krylov: 20.0 * solves,
            krylov_solves: solves,
            krylov_failed: 0.0,
        };
        let rows = rows.iter().map(row).collect();
        Trace { start_s, rows }
    }

    fn near(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-6 * b, "{a} for {b}");
    }

    const FIXED: Clock = Clock {
        window_s: 600.0,
        shortest_s: 60.0,
    };

    #[test]
    fn a_steady_storm_goes_on_as_it_was_probed() {
        let onset = trace(0.0, &[(60.0, 60.0, 100.0, 2.0), (120.0, 60.0, 100.0, 2.0)]);
        let (sum, device) = totals((&onset, None), None, None, &FIXED, 30.0);
        assert!(device.is_none());
        near(sum.steps, 10.0);
        near(sum.solves, 20.0);
        near(sum.coupled_solves, 20.0);
        near(sum.iterations, 400.0);
        near(sum.solve_s, 0.1);
        near(sum.other_s, 0.2);
    }

    #[test]
    fn the_peak_probe_stands_for_the_wet_part_of_the_storm() {
        // Dry drizzle for 300 s, then a burst.
        let water: Vec<f64> = (0..=10)
            .map(|k| f64::from(k) * 0.001 + f64::from((k - 5).max(0)) * 0.1)
            .collect();
        let storm = Storm::of(60.0, water);
        let onset = [60.0, 120.0, 180.0].map(|t| (t, 60.0, 1.0, 1.0));
        let onset = trace(0.0, &onset);
        let peak = [60.0, 120.0, 180.0].map(|t| (t, 60.0, 90.0, 5.0));
        let peak = trace(300.0, &peak);
        let alone = totals((&onset, None), None, Some(&storm), &FIXED, 30.0).0;
        let both = totals(
            (&onset, Some(&peak)),
            Some((&onset, Some(&peak))),
            Some(&storm),
            &FIXED,
            30.0,
        );
        assert!(both.0.solves > 1.8 * alone.solves, "{both:?} {alone:?}");
        // Five wet steps of five solves, 90 % coupled, less a transition.
        let wet = both.0.coupled_solves;
        assert!(wet > 16.0 && wet < 22.5, "{wet}");
        // A device that takes the same solves has the same totals.
        let device = both.1.unwrap();
        assert!(
            (device.solves / both.0.solves - 1.0).abs() < 0.1,
            "{both:?}"
        );
    }

    #[test]
    fn a_deepening_flood_halves_the_step_down_to_the_floor() {
        let water: Vec<f64> = (0..=60).map(|k| f64::from(k) * 0.01).collect();
        let storm = Storm::of(60.0, water);
        let onset = trace(0.0, &[(60.0, 60.0, 50.0, 4.0), (120.0, 60.0, 100.0, 4.0)]);
        let clock = Clock {
            window_s: 3600.0,
            shortest_s: 15.0,
        };
        let steps = |clock| {
            let (sum, _) = totals((&onset, None), None, Some(&storm), &clock, 30.0);
            sum.steps
        };
        let halved = steps(clock);
        assert!(halved > 150.0 && halved < 240.0, "{halved}");
        let fixed = Clock {
            shortest_s: 60.0,
            ..clock
        };
        assert!((steps(fixed) - 60.0).abs() < 1e-6);
    }

    /// The wet part of a storm that starts dry is what its peak was probed for.
    #[test]
    fn a_start_without_a_solve_goes_on_until_the_storm_comes() {
        // Nothing for 300 s, then a burst.
        let water = (0..=10).map(|k| f64::from((k - 5).max(0)) * 0.1).collect();
        let storm = Storm::of(60.0, water);
        let onset = trace(0.0, &[60.0, 120.0, 180.0].map(|t| (t, 60.0, 0.0, 0.0)));
        let peak = trace(300.0, &[60.0, 120.0, 180.0].map(|t| (t, 60.0, 90.0, 5.0)));
        let probes = (&onset, Some(&peak));
        let (host, device) = totals(probes, Some(probes), Some(&storm), &FIXED, 30.0);
        let device = device.unwrap();
        for sum in [&host, &device] {
            near(sum.steps, 5.0);
            near(sum.dry_steps, 5.0);
            near(sum.solves, 25.0);
            near(sum.iterations, 25.0 * 20.0);
        }
        near(host.coupled_solves, 0.9 * 25.0);
        // Five steps of 30 ms, 20 of them outside the solver, and five dry ones of 30.
        near(host.other_s, 0.25);
        // Without the peak there is nothing to go by.
        let (none, _) = totals((&onset, None), None, Some(&storm), &FIXED, 30.0);
        assert_eq!(none, Totals::default());
        assert_eq!((onset.dry(0.15), peak.dry(0.15)), (Some(true), Some(false)));
        assert_eq!(Trace::default().dry(0.15), None);
    }

    /// Solves nobody counted take the prior's iterations, not none.
    #[test]
    fn a_storm_without_a_sample_takes_the_prior() {
        let mut onset = trace(0.0, &[(60.0, 60.0, 100.0, 2.0), (120.0, 60.0, 100.0, 2.0)]);
        for row in &mut onset.rows {
            (row.krylov, row.krylov_solves, row.krylov_failed) = (0.0, 0.0, 1.0);
        }
        let (sum, _) = totals((&onset, None), None, None, &FIXED, 30.0);
        near(sum.iterations, 20.0 * 30.0);
        assert_eq!((onset.iterations(), onset.sampled()), (None, [0.0, 2.0]));
    }

    #[test]
    fn records_are_read_and_the_first_solve_leaves_out_the_analysis() {
        let csv = format!(
            "{}\n1,0.1,60,5,100,0,0,0,0,0,0,0\n2,0.2,60,900,100,10,8,4,800,0,0,4\n\
             3,0.3,30,20,100,20,16,2,10,40,2,0\n4,0.4,30,40,100,40,32,4,30,80,2,0\n",
            step_stats::HEADER
        );
        let trace = Trace::parse(&csv, 0.0, 1).unwrap();
        assert_eq!(trace.solving().count(), 3);
        assert_eq!(
            (trace.rows[1].solve_ms, trace.rows[1].wall_ms),
            (20.0, 30.0)
        );
        assert_eq!(trace.iterations(), Some(30.0));
        assert_eq!(trace.sampled(), [4.0, 4.0]);
        assert_eq!(trace.last_coupled(), Some(0.32));
        assert!((trace.span_s() - 1440.0).abs() < 1e-9);
        assert!(Trace::parse("", 0.0, 1).is_err());
        assert!(Trace::parse(&format!("{}\n1,2\n", step_stats::HEADER), 0.0, 1).is_err());
    }

    /// The count of the first solving step is for a record that has no other.
    #[test]
    fn the_first_sample_yields_to_later_ones() {
        let first = "1,0.1,60,5,100,10,8,2,4,90,2,0\n2,0.2,60,5,100,10,8,2,4,0,0,0\n";
        let later = "3,0.3,60,5,100,10,8,2,4,20,2,0\n";
        let read = |rows: String, every| {
            let csv = format!("{}\n{rows}", step_stats::HEADER);
            let trace = Trace::parse(&csv, 0.0, every).unwrap();
            let solves = trace.sampled()[0];
            (trace.iterations().unwrap(), solves, trace.stand_in())
        };
        assert_eq!(read(first.into(), 10), (45.0, 2.0, true));
        assert_eq!(read(format!("{first}{later}"), 10), (10.0, 2.0, false));
        // A probe that sampled every step keeps them all.
        assert_eq!(read(format!("{first}{later}"), 1), (27.5, 4.0, false));
    }
}
