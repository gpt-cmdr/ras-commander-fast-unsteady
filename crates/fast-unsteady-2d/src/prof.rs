//! Development phase timer, compiled only with the `phase-profile` feature.
//!
//! Each phase adds its wall time to a process-wide counter. Phases may nest; a
//! nested phase's time is also inside its parent's. Without the feature every
//! call is an empty inline function.

#[cfg(feature = "phase-profile")]
mod imp {
    use std::sync::Mutex;
    use std::time::Instant;

    static TOTALS: Mutex<Vec<(&'static str, f64, u64)>> = Mutex::new(Vec::new());

    pub struct Phase {
        name: &'static str,
        start: Instant,
    }

    impl Drop for Phase {
        fn drop(&mut self) {
            let seconds = self.start.elapsed().as_secs_f64();
            let mut totals = TOTALS.lock().unwrap();
            if let Some(entry) = totals.iter_mut().find(|e| e.0 == self.name) {
                entry.1 += seconds;
                entry.2 += 1;
            } else {
                totals.push((self.name, seconds, 1));
            }
        }
    }

    #[inline]
    pub fn phase(name: &'static str) -> Phase {
        Phase {
            name,
            start: Instant::now(),
        }
    }

    /// Per counter: (name, total). Callers add a whole step's tally at once.
    static COUNTS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

    /// Add `amount` to the counter `name`.
    pub fn count(name: &'static str, amount: u64) {
        let mut counts = COUNTS.lock().unwrap();
        if let Some(entry) = counts.iter_mut().find(|e| e.0 == name) {
            entry.1 += amount;
        } else {
            counts.push((name, amount));
        }
    }

    fn count_report() -> String {
        std::mem::take(&mut *COUNTS.lock().unwrap())
            .into_iter()
            .map(|(name, total)| format!("count {name:<28} {total:>14}\n"))
            .collect()
    }

    /// One line per phase: name, total seconds, calls. Clears the counters.
    pub fn report() -> String {
        let solver = fast_unsteady_linalg::spd_reuse::report() + &count_report();
        let mut totals = std::mem::take(&mut *TOTALS.lock().unwrap());
        totals.sort_by(|a, b| b.1.total_cmp(&a.1));
        totals
            .iter()
            .map(|(name, seconds, calls)| {
                format!("phase {name:<28} {seconds:>10.3} s {calls:>10}\n")
            })
            .chain(std::iter::once(solver))
            .collect()
    }
}

#[cfg(not(feature = "phase-profile"))]
mod imp {
    pub struct Phase;

    // An empty drop keeps scoped phases and explicit `drop` calls identical in both builds.
    impl Drop for Phase {
        #[inline(always)]
        fn drop(&mut self) {}
    }

    #[inline(always)]
    pub fn phase(_: &'static str) -> Phase {
        Phase
    }

    pub fn report() -> String {
        String::new()
    }

    #[inline(always)]
    pub fn count(_: &'static str, _: u64) {}
}

pub use imp::{Phase, count, phase, report};
