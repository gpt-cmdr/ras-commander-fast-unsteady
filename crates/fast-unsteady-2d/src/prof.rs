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

    /// (probe, key) -> last argument bits.
    type LastArguments = std::collections::HashMap<(&'static str, usize), u64>;
    /// Per probe: (name, calls, repeats).
    type MemoCounts = Vec<(&'static str, u64, u64)>;

    thread_local! {
        static MEMO: std::cell::RefCell<(LastArguments, MemoCounts)> = Default::default();
    }

    /// Counts calls whose argument equals the previous call's argument for the same key
    /// (the hit rate a per-key memo of a pure function would have).
    pub fn memo_probe(probe: &'static str, key: usize, argument: u64) {
        MEMO.with(|m| {
            let (last, counts) = &mut *m.borrow_mut();
            let repeat = last.insert((probe, key), argument) == Some(argument);
            if let Some(e) = counts.iter_mut().find(|e| e.0 == probe) {
                e.1 += 1;
                e.2 += u64::from(repeat);
            } else {
                counts.push((probe, 1, u64::from(repeat)));
            }
        });
    }

    fn memo_report() -> String {
        MEMO.with(|m| {
            let (last, counts) = &mut *m.borrow_mut();
            last.clear();
            std::mem::take(counts)
                .into_iter()
                .map(|(p, calls, hits)| {
                    format!(
                        "memo {p:<24} calls {calls:>12} repeats {hits:>12} ({:.1}%)\n",
                        100.0 * hits as f64 / calls.max(1) as f64
                    )
                })
                .collect()
        })
    }

    /// One line per phase: name, total seconds, calls. Clears the counters.
    pub fn report() -> String {
        let solver = fast_unsteady_linalg::spd_reuse::report() + &memo_report();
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
    pub fn memo_probe(_: &'static str, _: usize, _: u64) {}
}

pub use imp::{Phase, memo_probe, phase, report};
