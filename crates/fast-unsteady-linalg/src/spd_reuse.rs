//! Reuse of SPD solver work across solves (strict-safe: every option keeps the bits).
//!
//! | Option | Default | Effect |
//! |---|---|---|
//! | pattern cache | **on** (`FAST_UNSTEADY_SPD_PATTERN_CACHE=0` turns it off) | Keep the analysed handle (MKL `pt`, or faer's symbolic and numeric state) of each CSR pattern when the solver moves to another pattern or is dropped. A later analysis of the same pattern reuses it: MKL continues with phase 23 instead of release and 13; faer skips `factorize_symbolic_cholesky`. Bounded per thread by bytes (`FAST_UNSTEADY_SPD_CACHE_MB`, default 256 MiB) and by entries (`FAST_UNSTEADY_SPD_CACHE_CAPACITY`, default 4096), least recently used first. |
//! | factor skip | **on** (`FAST_UNSTEADY_SPD_SKIP_EQUAL=0` turns it off) | When a factor call's values are bitwise equal to the values last factored on the same handle, skip the numeric factorization (MKL phase 33 instead of 23; faer solve only). |
//! | split phases | off (`FAST_UNSTEADY_PARDISO_SPLIT=1`) | Diagnostic: issue MKL phases 11, 22 and 33 separately instead of 13 and 23. |
//!
//! Two performance studies showed both defaults whole-file bitwise against
//! the build without them on every qualified 2D case, with MKL and with faer: reusing a handle
//! analysed at a pattern's first occurrence gives the same bits as native's fresh phase 13.
//!
//! A program (the CLI) may call [`configure`] once, before the first solver is built, to set the
//! options from its own flags; otherwise they come from the environment on first use.
//!
//! With the `solver-stats` feature, every backend call adds its wall time and count to a
//! process-wide table ([`report`]); pattern and value-equality counters are kept as well.

use crate::settings;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// The reuse options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    pub pattern_cache: bool,
    pub skip_equal: bool,
    pub split_phases: bool,
    /// Most handles kept per thread (least recently used are released first).
    pub capacity: usize,
    /// Most bytes of parked handles kept per thread (estimated; least recently used first).
    pub budget_bytes: usize,
}

/// Per-thread default byte budget of the pattern cache. It counts parked handles only, not the
/// one a solver is using, and it is a ceiling, not an allocation. Every storm of an ensemble has
/// its own cache, so a budget of gigabytes sets the memory of a batch: eight storms of the
/// `kz-2-30-10` plan peaked at 15.4 GiB with 2 GiB each and at 3.5 GiB with 256 MiB, in the same
/// time. A handle larger than the budget is not parked, so a mesh of a million cells analyses a
/// full-domain pattern again when it comes back; raise the budget where that shows.
pub const DEFAULT_BUDGET_BYTES: usize = 256 << 20;

impl Default for Options {
    fn default() -> Self {
        Self {
            pattern_cache: true,
            skip_equal: true,
            split_phases: false,
            capacity: 4096,
            budget_bytes: DEFAULT_BUDGET_BYTES,
        }
    }
}

impl Options {
    /// Everything off: the solver call sequence without any of these reuses.
    pub fn off() -> Self {
        Self {
            pattern_cache: false,
            skip_equal: false,
            ..Self::default()
        }
    }

    /// The defaults, overridden by the environment variables named in the module docs.
    pub fn from_env() -> Self {
        let d = Self::default();
        let number = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
        };
        Self {
            pattern_cache: settings::switch("FAST_UNSTEADY_SPD_PATTERN_CACHE", d.pattern_cache),
            skip_equal: settings::switch("FAST_UNSTEADY_SPD_SKIP_EQUAL", d.skip_equal),
            split_phases: settings::switch("FAST_UNSTEADY_PARDISO_SPLIT", d.split_phases),
            capacity: number("FAST_UNSTEADY_SPD_CACHE_CAPACITY").unwrap_or(d.capacity),
            budget_bytes: number("FAST_UNSTEADY_SPD_CACHE_MB")
                .map_or(d.budget_bytes, |mb| mb.saturating_mul(1 << 20)),
        }
    }
}

static OPTIONS: OnceLock<Options> = OnceLock::new();

/// Set the options for the process. Fails (returning the options in force) once any solver has
/// read them.
pub fn configure(options: Options) -> Result<(), Options> {
    OPTIONS.set(options).map_err(|_| *self::options())
}

pub fn options() -> &'static Options {
    OPTIONS.get_or_init(Options::from_env)
}

/// A reading of one [`Counters`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Handles refused because one handle alone exceeds the byte budget.
    pub oversize: u64,
    pub skipped_factorizations: u64,
    /// Largest per-thread byte total held at once.
    pub peak_bytes: u64,
}

/// The linear-solver work of one solve, sub-solvers included: a factorization of a mesh split into
/// blocks counts each block that is factored on its own.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkStats {
    /// Orderings and symbolic factorizations.
    pub analyses: u64,
    /// Numeric factorizations; those that reuse left out are not counted.
    pub factorizations: u64,
    /// Solves with a right-hand side.
    pub solves: u64,
}

/// The reuse counters of one solve (always compiled; relaxed atomics).
///
/// There is no process-wide total: solves that run at once in one process each count into their
/// own. A solver handle takes the counters of the scope it is built in ([`Counters::install`])
/// and keeps them on whatever thread it later runs; a handle built outside every scope has
/// counters of its own.
#[derive(Debug, Default)]
pub struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    oversize: AtomicU64,
    skipped: AtomicU64,
    peak: AtomicU64,
    analyses: AtomicU64,
    factorizations: AtomicU64,
    solves: AtomicU64,
}

thread_local! {
    static SCOPE: RefCell<Option<Arc<Counters>>> = const { RefCell::new(None) };
}

impl Counters {
    /// Run `f` with every solver this thread builds inside it counting here. The scope the
    /// thread was in before is restored afterwards, also when `f` panics.
    pub fn install<T>(self: &Arc<Self>, f: impl FnOnce() -> T) -> T {
        struct Restore(Option<Arc<Counters>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                SCOPE.set(self.0.take());
            }
        }
        let _restore = Restore(SCOPE.replace(Some(self.clone())));
        f()
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            oversize: self.oversize.load(Ordering::Relaxed),
            skipped_factorizations: self.skipped.load(Ordering::Relaxed),
            peak_bytes: self.peak.load(Ordering::Relaxed),
        }
    }

    pub fn work(&self) -> WorkStats {
        WorkStats {
            analyses: self.analyses.load(Ordering::Relaxed),
            factorizations: self.factorizations.load(Ordering::Relaxed),
            solves: self.solves.load(Ordering::Relaxed),
        }
    }

    #[allow(dead_code)] // Used by the faer and MKL backends.
    pub(crate) fn note_work(&self, analyses: u64, factorizations: u64, solves: u64) {
        for (counter, amount) in [
            (&self.analyses, analyses),
            (&self.factorizations, factorizations),
            (&self.solves, solves),
        ] {
            if amount > 0 {
                counter.fetch_add(amount, Ordering::Relaxed);
            }
        }
    }

    #[allow(dead_code)] // Used by the faer and MKL backends.
    pub(crate) fn note_hit(&self, hit: bool) {
        if hit { &self.hits } else { &self.misses }.fetch_add(1, Ordering::Relaxed);
    }

    #[allow(dead_code)] // Used by the faer, MKL and AMG backends.
    pub(crate) fn note_skipped_factorization(&self) {
        self.skipped.fetch_add(1, Ordering::Relaxed);
    }
}

/// The counters of one solver handle: those of the scope it was built in, else its own.
#[derive(Debug, Clone)]
pub(crate) struct HandleCounters(Arc<Counters>);

impl Default for HandleCounters {
    fn default() -> Self {
        Self(SCOPE.with_borrow(Clone::clone).unwrap_or_default())
    }
}

impl std::ops::Deref for HandleCounters {
    type Target = Counters;

    fn deref(&self) -> &Counters {
        &self.0
    }
}

/// A 64-bit key for a pattern (FNV-1a over n, row pointers and columns). Cache entries also
/// keep the full arrays, so a key collision cannot select the wrong handle.
pub fn pattern_key(
    n: usize,
    row_ptr: impl Iterator<Item = u64>,
    col_idx: impl Iterator<Item = u64>,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    eat(n as u64);
    for v in row_ptr {
        eat(v);
    }
    eat(u64::MAX);
    for v in col_idx {
        eat(v);
    }
    h
}

/// [`pattern_key`] of a zero-based pattern.
pub fn csr_key(pattern: &crate::CsrPattern) -> u64 {
    pattern_key(
        pattern.n,
        pattern.row_ptr.iter().map(|&v| v as u64),
        pattern.col_idx.iter().map(|&v| v as u64),
    )
}

/// Bitwise equality of two value arrays (so +0/-0 and NaN payloads count as different).
pub fn bitwise_equal(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// A small least-recently-used store keyed by pattern, bounded by entries and by bytes.
pub(crate) struct Lru<V> {
    entries: Vec<Entry<V>>,
    clock: u64,
    bytes: usize,
}

struct Entry<V> {
    key: u64,
    stamp: u64,
    bytes: usize,
    value: V,
}

impl<V> Default for Lru<V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            clock: 0,
            bytes: 0,
        }
    }
}

#[allow(dead_code)] // Used by the faer and MKL backends.
impl<V> Lru<V> {
    /// Removes and returns the entry for `key` that `matches`.
    pub(crate) fn take(&mut self, key: u64, matches: impl Fn(&V) -> bool) -> Option<V> {
        let index = self
            .entries
            .iter()
            .position(|e| e.key == key && matches(&e.value))?;
        let entry = self.entries.swap_remove(index);
        self.bytes -= entry.bytes;
        Some(entry.value)
    }

    /// Inserts an entry of about `bytes`; returns the entries evicted to stay within `options`
    /// (the new entry itself when it alone exceeds the byte budget). Evictions count for the
    /// handle that parks the new entry.
    pub(crate) fn put(
        &mut self,
        key: u64,
        value: V,
        bytes: usize,
        options: &Options,
        counters: &Counters,
    ) -> Vec<V> {
        if bytes > options.budget_bytes {
            counters.oversize.fetch_add(1, Ordering::Relaxed);
            return vec![value];
        }
        self.clock += 1;
        self.bytes += bytes;
        self.entries.push(Entry {
            key,
            stamp: self.clock,
            bytes,
            value,
        });
        let mut evicted = Vec::new();
        while self.entries.len() > options.capacity.max(1) || self.bytes > options.budget_bytes {
            let oldest = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.stamp)
                .map(|(i, _)| i)
                .unwrap();
            let entry = self.entries.swap_remove(oldest);
            self.bytes -= entry.bytes;
            counters.evictions.fetch_add(1, Ordering::Relaxed);
            evicted.push(entry.value);
        }
        counters
            .peak
            .fetch_max(self.bytes as u64, Ordering::Relaxed);
        evicted
    }

    pub(crate) fn drain(&mut self) -> Vec<V> {
        self.bytes = 0;
        self.entries.drain(..).map(|e| e.value).collect()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(feature = "solver-stats")]
mod imp {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::Instant;

    #[derive(Default)]
    struct Table {
        timers: Vec<(&'static str, f64, u64)>,
        counters: Vec<(&'static str, u64)>,
        /// Pattern key -> analyses of that pattern, per solver class.
        patterns: HashMap<(&'static str, u64), u64>,
    }

    static TABLE: Mutex<Option<Table>> = Mutex::new(None);

    fn with<R>(f: impl FnOnce(&mut Table) -> R) -> R {
        let mut guard = TABLE.lock().unwrap();
        f(guard.get_or_insert_with(Table::default))
    }

    pub struct Timer {
        name: &'static str,
        start: Instant,
    }

    impl Drop for Timer {
        fn drop(&mut self) {
            let seconds = self.start.elapsed().as_secs_f64();
            with(|t| {
                if let Some(e) = t.timers.iter_mut().find(|e| e.0 == self.name) {
                    e.1 += seconds;
                    e.2 += 1;
                } else {
                    t.timers.push((self.name, seconds, 1));
                }
            });
        }
    }

    #[inline]
    pub fn timer(name: &'static str) -> Timer {
        Timer {
            name,
            start: Instant::now(),
        }
    }

    pub fn count(name: &'static str) {
        count_by(name, 1);
    }

    pub fn count_by(name: &'static str, amount: u64) {
        if amount == 0 {
            return;
        }
        with(|t| {
            if let Some(e) = t.counters.iter_mut().find(|e| e.0 == name) {
                e.1 += amount;
            } else {
                t.counters.push((name, amount));
            }
        });
    }

    pub fn pattern(class: &'static str, key: u64) {
        with(|t| *t.patterns.entry((class, key)).or_insert(0) += 1);
    }

    pub fn report() -> String {
        let t = with(std::mem::take);
        let mut out = String::new();
        let mut timers = t.timers;
        timers.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (name, seconds, calls) in timers {
            let per = if calls > 0 {
                1e3 * seconds / calls as f64
            } else {
                0.0
            };
            out += &format!(
                "solver {name:<26} {seconds:>10.3} s {calls:>10} calls {per:>9.4} ms/call\n"
            );
        }
        for (name, calls) in t.counters {
            out += &format!("solver-count {name:<28} {calls:>10}\n");
        }
        let mut classes: Vec<&'static str> = t.patterns.keys().map(|k| k.0).collect();
        classes.sort_unstable();
        classes.dedup();
        for class in classes {
            let uses: Vec<u64> = t
                .patterns
                .iter()
                .filter(|(k, _)| k.0 == class)
                .map(|(_, &v)| v)
                .collect();
            let total: u64 = uses.iter().sum();
            let distinct = uses.len();
            let once = uses.iter().filter(|&&v| v == 1).count();
            let max = uses.iter().copied().max().unwrap_or(0);
            out += &format!(
                "solver-patterns {class:<20} analyses {total:>8} distinct {distinct:>7} seen-once {once:>7} max-repeat {max:>6} repeat-analyses {:>8}\n",
                total - distinct as u64
            );
        }
        out
    }
}

#[cfg(not(feature = "solver-stats"))]
mod imp {
    pub struct Timer;
    impl Drop for Timer {
        #[inline(always)]
        fn drop(&mut self) {}
    }
    #[inline(always)]
    pub fn timer(_: &'static str) -> Timer {
        Timer
    }
    #[inline(always)]
    pub fn count(_: &'static str) {}
    #[inline(always)]
    pub fn count_by(_: &'static str, _: u64) {}
    #[inline(always)]
    pub fn pattern(_: &'static str, _: u64) {}
    pub fn report() -> String {
        String::new()
    }
}

pub use imp::{Timer, count, count_by, pattern, report, timer};

/// Whether pattern and value statistics are compiled in.
pub const STATS: bool = cfg!(feature = "solver-stats");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_evicts_oldest() {
        let o = Options {
            capacity: 2,
            ..Options::default()
        };
        let c = Counters::default();
        let mut lru = Lru::default();
        assert!(lru.put(1, "a", 1, &o, &c).is_empty());
        assert!(lru.put(2, "b", 1, &o, &c).is_empty());
        assert_eq!(lru.put(3, "c", 1, &o, &c), vec!["a"]);
        assert_eq!(lru.take(2, |_| true), Some("b"));
        assert_eq!(lru.take(2, |_| true), None);
    }

    #[test]
    fn lru_respects_byte_budget() {
        let o = Options {
            budget_bytes: 100,
            ..Options::default()
        };
        let c = Counters::default();
        let mut lru = Lru::default();
        assert!(lru.put(1, "a", 60, &o, &c).is_empty());
        assert_eq!(lru.put(2, "b", 50, &o, &c), vec!["a"]);
        assert_eq!(lru.bytes(), 50);
        // One entry larger than the whole budget is refused, and the others stay.
        assert_eq!(lru.put(3, "c", 101, &o, &c), vec!["c"]);
        assert_eq!(lru.bytes(), 50);
        assert_eq!(lru.take(2, |_| true), Some("b"));
        assert_eq!(lru.bytes(), 0);
        let expected = CacheStats {
            evictions: 1,
            oversize: 1,
            peak_bytes: 60,
            ..CacheStats::default()
        };
        assert_eq!(c.stats(), expected);
    }

    #[test]
    fn a_handle_counts_in_the_scope_it_was_built_in() {
        let (outer, inner) = (Arc::new(Counters::default()), Arc::new(Counters::default()));
        let (a, b) = outer.install(|| {
            let b = inner.install(HandleCounters::default);
            (HandleCounters::default(), b)
        });
        let alone = HandleCounters::default();
        // The thread a handle runs on, and the scope open there, do not matter.
        std::thread::scope(|scope| {
            scope.spawn(|| inner.install(|| a.note_hit(true)));
            scope.spawn(|| b.note_hit(false));
        });
        alone.note_skipped_factorization();
        let of = |hits, misses| CacheStats {
            hits,
            misses,
            ..CacheStats::default()
        };
        assert_eq!(outer.stats(), of(1, 0));
        assert_eq!(inner.stats(), of(0, 1));
        assert_eq!(alone.stats().skipped_factorizations, 1);
        // A panic inside a scope leaves none behind.
        let panicking = std::panic::AssertUnwindSafe(|| inner.install(|| panic!("expected")));
        assert!(std::panic::catch_unwind(panicking).is_err());
        assert!(SCOPE.with_borrow(Option::is_none));
    }

    #[test]
    fn key_depends_on_arrays() {
        let k = |r: &[u64], c: &[u64]| pattern_key(2, r.iter().copied(), c.iter().copied());
        let a = k(&[0, 1, 2], &[0, 1]);
        let b = k(&[0, 2, 3], &[0, 1, 1]);
        assert_ne!(a, b);
        assert!(bitwise_equal(&[1.0, 2.0], &[1.0, 2.0]));
        assert!(!bitwise_equal(&[0.0], &[-0.0]));
    }
}
