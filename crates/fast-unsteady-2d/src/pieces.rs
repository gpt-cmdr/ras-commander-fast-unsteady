//! Redoing a computation step that did not converge in smaller pieces.
//!
//! HEC-RAS 7.0.2 accepts the last iterate of a step that reaches the iteration limit with its
//! correction still over the tolerance, and goes on from there. By default such a step is thrown
//! away here and its interval is taken again in halves, the rest of the interval in halves of
//! those when one of them does not converge either, down to 1/2^[`REDO_HALVINGS`] of the step.
//! A step that converges is not touched. `--follow-ras-exactly` accepts every step as HEC-RAS does. See `docs/converged-steps.md`.
//!
//! The interval stays one row of the computation series; the summary extremes and the volumes
//! take every piece.

use crate::model::AreaOutput;
use fast_unsteady_results::twod::AreaIteration;

/// How many times a step that does not converge may be halved.
pub(crate) const REDO_HALVINGS: u32 = 4;

/// The times named in a run's report of the steps that did not converge.
const NAMED_TIMES: usize = 20;

/// Environment form of `--follow-ras-exactly`.
pub const FOLLOW_RAS_EXACTLY_ENV: &str = "FAST_UNSTEADY_FOLLOW_RAS_EXACTLY";

/// Whether the environment asks for `--follow-ras-exactly`.
pub fn follow_ras_exactly_from_env() -> bool {
    fast_unsteady_linalg::settings::switch(FOLLOW_RAS_EXACTLY_ENV, false)
}

/// The halvings a run may take: none when it follows HEC-RAS exactly.
pub(crate) fn halvings(follow_ras_exactly: bool) -> u32 {
    if follow_ras_exactly { 0 } else { REDO_HALVINGS }
}

/// The steps of an area's run that did not converge at first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RedoneSteps {
    /// Steps taken again in smaller pieces, and the pieces that make them up.
    pub steps: u64,
    pub pieces: u64,
    /// The shortest piece, seconds; 0 without one.
    pub shortest_seconds: f64,
    /// Steps with a part that did not converge at the smallest piece either, or, in a run that
    /// follows HEC-RAS exactly, at the step itself. The last iterate stands there, as in HEC-RAS.
    pub unconverged: u64,
    /// The first of their end times, hours after the start.
    pub unconverged_hours: Vec<f64>,
    /// The run followed HEC-RAS exactly.
    pub follows_ras: bool,
}

impl RedoneSteps {
    /// What the run did, for the results file; `None` when it did what HEC-RAS does.
    pub fn summary(&self) -> Option<String> {
        (self.steps > 0).then(|| {
            format!(
                "{} step(s) that did not converge taken again in {} smaller pieces, the shortest {} s; {} step(s) still not converged",
                self.steps, self.pieces, self.shortest_seconds, self.unconverged
            )
        })
    }

    /// The warning of a run that departs from HEC-RAS in some steps, or kept some that did not
    /// converge.
    pub fn warning(&self) -> Option<String> {
        if self.steps == 0 {
            return None;
        }
        let mut text = format!(
            "{} computation step(s) did not converge and were taken again in smaller pieces, down to {} s. HEC-RAS accepts such a step as it is, so the results can differ from HEC-RAS around those times; {} repeats HEC-RAS (docs/converged-steps.md).",
            self.steps,
            self.shortest_seconds,
            crate::route::FOLLOW_RAS_EXACTLY_FLAG
        );
        if self.unconverged > 0 {
            let hours: Vec<_> = (self.unconverged_hours.iter())
                .map(|hour| format!("{hour:.4}"))
                .collect();
            let more = if self.unconverged > hours.len() as u64 {
                ", ..."
            } else {
                ""
            };
            text.push_str(&format!(
                " {} of them did not converge in the smallest pieces either and are kept as they are, as in HEC-RAS: do not rely on the results near the cells that move there (hour {}{more}). A shorter computation interval may help.",
                self.unconverged,
                hours.join(", ")
            ));
        }
        Some(text)
    }
}

/// One piece of a computation interval, in the unit of the times [`Pieces::span`] was given.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Span {
    pub(crate) start: f64,
    pub(crate) end: f64,
    pub(crate) seconds: f64,
    /// The piece's share of the interval.
    pub(crate) share: f64,
}

/// The pieces of one computation interval: 2^`level` equal ones, of which `done` are accepted.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pieces {
    limit: u32,
    level: u32,
    done: u32,
    accepted: u32,
    unconverged: bool,
}

impl Pieces {
    /// `limit`: how many times the interval may be halved; 0 accepts every step as it is.
    pub(crate) fn new(limit: u32) -> Self {
        Self {
            limit,
            level: 0,
            done: 0,
            accepted: 0,
            unconverged: false,
        }
    }

    /// The equal pieces the interval is cut in at present.
    pub(crate) fn count(&self) -> u32 {
        1 << self.level
    }

    /// The next piece of the interval from `start` to `end`, `seconds` long. The whole interval
    /// keeps the given values.
    pub(crate) fn span(&self, start: f64, end: f64, seconds: f64) -> Span {
        if self.level == 0 {
            return Span {
                start,
                end,
                seconds,
                share: 1.0,
            };
        }
        let share = 1.0 / f64::from(self.count());
        let at = |piece: u32| match piece {
            0 => start,
            piece if piece == self.count() => end,
            piece => start + (end - start) * (f64::from(piece) * share),
        };
        Span {
            start: at(self.done),
            end: at(self.done + 1),
            seconds: seconds * share,
            share,
        }
    }

    /// Whether a piece that `converged` or not is as good as the interval needs.
    pub(crate) fn settles(&self, converged: bool) -> bool {
        #[cfg(test)]
        if self.level < forced::level() {
            return false;
        }
        converged
    }

    /// Whether the next piece may still be cut in two.
    pub(crate) fn may_split(&self) -> bool {
        self.level < self.limit
    }

    /// Take the rest of the interval in pieces of half the size.
    pub(crate) fn split(&mut self) {
        self.level += 1;
        self.done *= 2;
    }

    /// Whether no piece of the interval is accepted yet.
    pub(crate) fn first(&self) -> bool {
        self.accepted == 0
    }

    /// Accept a piece; true when it ends the interval.
    pub(crate) fn accept(&mut self, converged: bool) -> bool {
        self.accepted += 1;
        self.done += 1;
        self.unconverged |= !converged;
        self.is_finished()
    }

    /// Whether the interval is taken to its end.
    pub(crate) fn is_finished(&self) -> bool {
        self.done == self.count()
    }

    /// Enter the iterations of the piece about to be accepted: the interval has one record, that
    /// of its worst piece.
    pub(crate) fn record(&self, output: &mut AreaOutput, piece: AreaIteration) {
        output.later_piece = !self.first();
        let worst = match output.iterations.last_mut() {
            Some(row) if output.later_piece => row,
            _ => return output.iterations.push(piece),
        };
        let rank = |record: &AreaIteration| (record.status < 0, record.correction.0.abs());
        if rank(&piece) > rank(worst) {
            *worst = piece;
        }
    }

    /// Enter the finished interval, `seconds` long and ending `end_hours` after the start, in the
    /// run's record.
    pub(crate) fn finish(&self, output: &mut AreaOutput, seconds: f64, end_hours: f64) {
        let redone = &mut output.redone;
        if self.level > 0 {
            let shortest = seconds / f64::from(self.count());
            if redone.steps == 0 || shortest < redone.shortest_seconds {
                redone.shortest_seconds = shortest;
            }
            redone.steps += 1;
            redone.pieces += u64::from(self.accepted);
        }
        if self.unconverged {
            redone.unconverged += 1;
            if redone.unconverged_hours.len() < NAMED_TIMES {
                redone.unconverged_hours.push(end_hours);
            }
        }
    }
}

/// Tests can treat every step as one that converges only in 1/2^`level` pieces.
#[cfg(test)]
pub(crate) mod forced {
    use std::cell::Cell;

    thread_local!(static LEVEL: Cell<u32> = const { Cell::new(0) });

    pub(super) fn level() -> u32 {
        LEVEL.get()
    }

    /// Run `work` with every step of this thread's runs taken in 2^`level` pieces.
    pub(crate) fn with<T>(level: u32, work: impl FnOnce() -> T) -> T {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                LEVEL.set(0);
            }
        }
        let _reset = Reset;
        LEVEL.set(level);
        work()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Walk an interval of 8 s whose pieces converge when `converges` says so for (start, end).
    fn walk(limit: u32, converges: impl Fn(f64, f64) -> bool) -> (Vec<[f64; 2]>, Pieces) {
        let mut pieces = Pieces::new(limit);
        let mut taken = Vec::new();
        loop {
            let span = pieces.span(100.0, 108.0, 8.0);
            assert_eq!(span.end - span.start, span.seconds);
            assert_eq!(span.share * 8.0, span.seconds);
            let converged = converges(span.start, span.end);
            if !converged && pieces.may_split() {
                pieces.split();
                continue;
            }
            taken.push([span.start, span.end]);
            if pieces.accept(converged) {
                return (taken, pieces);
            }
        }
    }

    #[test]
    fn a_step_that_converges_is_the_step_itself() {
        let (start, end, seconds) = (0.1 + 0.2, 1.0 / 3.0, 0.033);
        for limit in [0, REDO_HALVINGS] {
            let span = Pieces::new(limit).span(start, end, seconds);
            assert_eq!(
                [span.start, span.end, span.seconds, span.share],
                [start, end, seconds, 1.0]
            );
            let (taken, pieces) = walk(limit, |_, _| true);
            assert_eq!((taken, pieces.unconverged), (vec![[100.0, 108.0]], false));
        }
    }

    #[test]
    fn the_pieces_cover_the_interval_once() {
        // Hard from 104 s on, where only pieces of 1 s converge.
        let hard = |start: f64, end: f64| end <= 104.0 || end - start <= 1.0;
        let (taken, pieces) = walk(REDO_HALVINGS, hard);
        assert_eq!(
            taken,
            [
                [100.0, 104.0],
                [104.0, 105.0],
                [105.0, 106.0],
                [106.0, 107.0],
                [107.0, 108.0]
            ]
        );
        assert!(!pieces.unconverged);
    }

    #[test]
    fn without_halvings_an_unconverged_step_stands() {
        let (taken, pieces) = walk(0, |_, _| false);
        assert_eq!((taken, pieces.unconverged), (vec![[100.0, 108.0]], true));
        assert_eq!(halvings(true), 0);
    }

    #[test]
    fn the_smallest_piece_is_accepted_as_it_is() {
        let (taken, pieces) = walk(2, |_, _| false);
        assert_eq!(taken.len(), 4);
        assert!(pieces.unconverged && pieces.count() == 4);
    }

    #[test]
    fn an_interval_has_one_record_and_the_run_counts_it() {
        let mesh = crate::forcing::tests::two_cell_area().mesh;
        let mut output = AreaOutput::new(&mesh, &[], 0, false);
        let record = |status, correction| AreaIteration {
            status,
            correction: (correction, 3),
            ..Default::default()
        };
        let mut pieces = Pieces::new(1);
        pieces.split();
        pieces.record(&mut output, record(-1, 0.02));
        assert!(output.iterations.len() == 1 && !output.later_piece);
        assert!(!pieces.accept(false));
        pieces.record(&mut output, record(0, 0.5));
        assert!(pieces.accept(true) && output.later_piece);
        pieces.finish(&mut output, 60.0, 1.5);
        assert_eq!(output.iterations.len(), 1);
        assert_eq!(output.iterations[0].status, -1);
        let expected = RedoneSteps {
            steps: 1,
            pieces: 2,
            shortest_seconds: 30.0,
            unconverged: 1,
            unconverged_hours: vec![1.5],
            follows_ras: false,
        };
        assert_eq!(output.redone, expected);
        let warning = expected.warning().unwrap();
        assert!(warning.contains("down to 30 s") && warning.contains("(hour 1.5000)"));
        assert!(expected.summary().is_some());
        // A run that only kept steps as HEC-RAS does says nothing of its own.
        let kept = RedoneSteps {
            steps: 0,
            follows_ras: true,
            ..expected
        };
        assert!(kept.warning().is_none() && kept.summary().is_none());
    }
}
