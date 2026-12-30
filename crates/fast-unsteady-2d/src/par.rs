//! Deterministic data parallelism for the 2D engines.
//!
//! Every helper is an element map: each item is computed alone from shared, read-only
//! state, so the result is the serial result bit for bit at any thread count and any
//! split. A sum or scatter whose order matters stays serial at its call site, or has
//! each target gather its own terms in the serial order (`dw/parallel.rs`). Without a
//! worker pool (or below a loop's size threshold) every helper runs the plain serial
//! loop.

use rayon::ThreadPool;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Items per parallel task and per reduction chunk. Fixed, so chunk boundaries
/// never depend on the thread count.
pub(crate) const GRAIN: usize = 256;

/// Per-item cost of a loop. A parallel region costs a few microseconds to start, so
/// a loop runs in parallel only when it has enough items to repay that.
#[derive(Clone, Copy)]
pub(crate) enum Cost {
    /// Characteristic traces and face hydraulics: ~200+ ns per item.
    Heavy,
    /// Assembly, velocity fits, and continuity rows: ~20-80 ns per item.
    Light,
    /// The loops of a diffusion-wave step, repeated at every iteration of the step while the
    /// pool's workers are still awake.
    DiffusionStep,
    /// Sequential copies, fills, and streaming reductions: a few ns per item.
    Memory,
}

impl Cost {
    fn minimum_items(self) -> usize {
        match self {
            Cost::Heavy => 8192,
            Cost::Light => 8192,
            // Measured on whole runs: Muncie's diffusion wave (7,257 cells) takes a third less
            // time on 4 threads at 2,048 than at 8,192 items, BaldEagle p19 (3,439) 7 % less.
            // Muncie's SWE-ELM run gains nothing from it.
            Cost::DiffusionStep => 2048,
            Cost::Memory => 65_536,
        }
    }
}

/// Items per partition when `len` items are split into one run per thread: the pool's
/// workers and the caller.
pub(crate) fn run_length(pool: &ThreadPool, len: usize) -> usize {
    len.div_ceil(pool.current_num_threads() + 1).max(GRAIN)
}

/// Run `body` on every part, the first on the calling thread and the rest on the pool.
/// Parts own disjoint data, so the result does not depend on where or when each runs.
/// The calling thread stays the driver, with its thread-local solver settings.
pub(crate) fn run_parts<T: Send>(
    pool: &ThreadPool,
    parts: impl IntoIterator<Item = T>,
    body: impl Fn(T) + Sync,
) {
    let body = &body;
    pool.in_place_scope(|scope| {
        let mut parts = parts.into_iter();
        let first = parts.next();
        for part in parts {
            scope.spawn(move |_| body(part));
        }
        if let Some(first) = first {
            body(first);
        }
    });
}

static FORCE_PARALLEL: AtomicBool = AtomicBool::new(false);

/// Run every loop in parallel whenever a worker pool is set, whatever its size or
/// cost (down to `GRAIN` items). For determinism tests: results never depend on it.
pub fn force_parallel(on: bool) {
    FORCE_PARALLEL.store(on, Ordering::Relaxed);
}

/// The pool to use for `len` items of this cost, or `None` to run serially.
#[inline]
pub(crate) fn pool_for(
    workers: Option<&ThreadPool>,
    len: usize,
    cost: Cost,
) -> Option<&ThreadPool> {
    let minimum = if FORCE_PARALLEL.load(Ordering::Relaxed) {
        GRAIN + 1
    } else {
        cost.minimum_items().max(GRAIN + 1)
    };
    workers.filter(|_| len >= minimum)
}

/// Chunk size for dynamic work-stealing over `len` items across `pool` plus the caller.
#[inline]
fn work_chunk(pool: &ThreadPool, cost: Cost, len: usize) -> usize {
    if FORCE_PARALLEL.load(Ordering::Relaxed) {
        return GRAIN;
    }
    let threads = pool.current_num_threads() + 1;
    let max_chunk = match cost {
        Cost::Heavy => 1024,
        Cost::Light | Cost::DiffusionStep => 4096,
        Cost::Memory => 16_384,
    };
    len.div_ceil(threads * 8).clamp(GRAIN, max_chunk)
}

/// Run `body(start..end)` over disjoint ranges covering `0..len`, using the calling thread plus
/// the pool's threads with lock-free dynamic chunk claiming and zero heap allocation.
pub(crate) fn for_chunks(
    workers: Option<&ThreadPool>,
    cost: Cost,
    len: usize,
    body: impl Fn(Range<usize>) + Sync + Send,
) {
    if len == 0 {
        return;
    }
    match pool_for(workers, len, cost) {
        Some(pool) => {
            let chunk = work_chunk(pool, cost, len);
            let next = AtomicUsize::new(0);
            let body = &body;
            let worker = || loop {
                let start = next.fetch_add(chunk, Ordering::Relaxed);
                if start >= len {
                    break;
                }
                let end = (start + chunk).min(len);
                body(start..end);
            };
            pool.in_place_scope(|scope| {
                for _ in 0..pool.current_num_threads() {
                    scope.spawn(|_| worker());
                }
                worker();
            });
        }
        None => body(0..len),
    }
}

/// Apply `body(index, item)` to every item.
pub(crate) fn each_mut<T: Send>(
    workers: Option<&ThreadPool>,
    cost: Cost,
    items: &mut [T],
    body: impl Fn(usize, &mut T) + Sync + Send,
) {
    let len = items.len();
    match pool_for(workers, len, cost) {
        Some(pool) => {
            let out = DisjointSlice::new(items);
            let body = &body;
            for_chunks(Some(pool), cost, len, |range| {
                // SAFETY: `for_chunks` yields disjoint ranges inside `0..len`.
                let slice = unsafe { out.range_mut(range.clone()) };
                for (offset, item) in slice.iter_mut().enumerate() {
                    body(range.start + offset, item);
                }
            });
        }
        None => {
            for (i, item) in items.iter_mut().enumerate() {
                body(i, item);
            }
        }
    }
}

/// `value(index)` of every index in `0..len`.
pub(crate) fn collect<T: Send + Clone + Default>(
    workers: Option<&ThreadPool>,
    cost: Cost,
    len: usize,
    value: impl Fn(usize) -> T + Sync + Send,
) -> Vec<T> {
    if pool_for(workers, len, cost).is_none() {
        return (0..len).map(value).collect();
    }
    let mut out = vec![T::default(); len];
    each_mut(workers, cost, &mut out, |index, item| *item = value(index));
    out
}

/// Apply `body(start, run)` to consecutive runs that cover `items`; `start` is the index of the
/// run's first item. Without a pool there is one run, so a plain loop over it is the serial loop.
pub(crate) fn each_run<T: Send>(
    workers: Option<&ThreadPool>,
    cost: Cost,
    items: &mut [T],
    body: impl Fn(usize, &mut [T]) + Sync,
) {
    match pool_for(workers, items.len(), cost) {
        Some(pool) => {
            let length = run_length(pool, items.len());
            let runs = items.chunks_mut(length).enumerate();
            run_parts(pool, runs, |(i, run)| body(i * length, run));
        }
        None => body(0, items),
    }
}

/// Run `body(&keys[i])` for every key. Each body must write only data that no other key's
/// body reads or writes.
pub(crate) fn for_each<K: Sync>(
    workers: Option<&ThreadPool>,
    cost: Cost,
    keys: &[K],
    body: impl Fn(&K) + Sync + Send,
) {
    match pool_for(workers, keys.len(), cost) {
        Some(pool) => {
            let body = &body;
            for_chunks(Some(pool), cost, keys.len(), |range| {
                for key in &keys[range] {
                    body(key);
                }
            });
        }
        None => keys.iter().for_each(body),
    }
}

/// Run `body(i)` for every `i` in `0..len`. Each body must write only data that no other
/// index's body reads or writes.
pub(crate) fn for_range(
    workers: Option<&ThreadPool>,
    cost: Cost,
    len: usize,
    body: impl Fn(usize) + Sync + Send,
) {
    match pool_for(workers, len, cost) {
        Some(pool) => {
            let body = &body;
            for_chunks(Some(pool), cost, len, |range| {
                for i in range {
                    body(i);
                }
            });
        }
        None => (0..len).for_each(body),
    }
}

/// A slice that the tasks of one loop write at distinct indices: each key owns its own
/// element, as when keys are distinct cell or node IDs.
pub(crate) struct DisjointSlice<'a, T> {
    start: *mut T,
    len: usize,
    _slice: std::marker::PhantomData<&'a mut [T]>,
}

impl<T> Clone for DisjointSlice<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for DisjointSlice<'_, T> {}

// SAFETY: tasks reach elements only through `element`, whose contract keeps them disjoint.
unsafe impl<T: Send> Send for DisjointSlice<'_, T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for DisjointSlice<'_, T> {}

impl<'a, T> DisjointSlice<'a, T> {
    pub(crate) fn new(slice: &'a mut [T]) -> Self {
        Self {
            start: slice.as_mut_ptr(),
            len: slice.len(),
            _slice: std::marker::PhantomData,
        }
    }

    /// Element `index`.
    ///
    /// # Safety
    /// While the returned reference lives, no other call may use the same `index`.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub(crate) unsafe fn element(&self, index: usize) -> &'a mut T {
        assert!(
            index < self.len,
            "disjoint slice index {index} out of {}",
            self.len
        );
        // SAFETY: in bounds, and exclusive per the contract.
        unsafe { &mut *self.start.add(index) }
    }

    /// Disjoint sub-slice `range`.
    ///
    /// # Safety
    /// While the returned slice lives, no other call may overlap `range`.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub(crate) unsafe fn range_mut(&self, range: Range<usize>) -> &'a mut [T] {
        assert!(
            range.start <= range.end && range.end <= self.len,
            "disjoint slice range {range:?} out of {}",
            self.len
        );
        // SAFETY: in bounds, and exclusive per the contract.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(range.start), range.len()) }
    }
}

/// Fold `scan(range)` over fixed `GRAIN`-multiple chunks of `0..len` and join the chunk
/// results in order with `join`. With `join` associative and `scan` over consecutive ranges
/// equal to the joined scans, the result is the serial `scan(0..len)` at any thread count.
pub(crate) fn ordered_scan<T: Send>(
    workers: Option<&ThreadPool>,
    cost: Cost,
    len: usize,
    scan: impl Fn(std::ops::Range<usize>) -> T + Sync + Send,
    join: impl Fn(T, T) -> T,
) -> T {
    const CHUNK: usize = GRAIN * 16;
    match pool_for(workers, len, cost).filter(|_| len > CHUNK) {
        Some(pool) => {
            let chunk_count = len.div_ceil(CHUNK);
            let mut parts: Vec<Option<T>> = (0..chunk_count).map(|_| None).collect();
            let out = DisjointSlice::new(&mut parts);
            let next = AtomicUsize::new(0);
            let scan = &scan;
            let worker = || loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                if c >= chunk_count {
                    break;
                }
                let start = c * CHUNK;
                let end = (start + CHUNK).min(len);
                let value = scan(start..end);
                // SAFETY: each chunk index `c` is claimed at most once.
                *unsafe { out.element(c) } = Some(value);
            };
            pool.in_place_scope(|scope| {
                for _ in 0..pool.current_num_threads() {
                    scope.spawn(|_| worker());
                }
                worker();
            });
            let mut iter = parts.into_iter().map(|slot| slot.expect("scanned chunk"));
            let first = iter.next().expect("at least one chunk");
            iter.fold(first, join)
        }
        None => scan(0..len),
    }
}
