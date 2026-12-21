//! Deterministic data parallelism for the 2D engines.
//!
//! Every helper is an element map: each item is computed alone from shared, read-only
//! state, so the result is the serial result bit for bit at any thread count and any
//! split. A sum or scatter whose order matters stays serial at its call site, or has
//! each target gather its own terms in the serial order (`dw/parallel.rs`). Without a
//! worker pool (or below a loop's size threshold) every helper runs the plain serial
//! loop.

use rayon::ThreadPool;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Items per parallel task and per reduction chunk. Fixed, so chunk boundaries
/// never depend on the thread count.
pub(crate) const GRAIN: usize = 256;

/// Per-item cost of a loop. A parallel region costs a few microseconds to start, so
/// a loop runs in parallel only when it has enough items to repay that.
#[derive(Clone, Copy)]
pub(crate) enum Cost {
    /// Characteristic traces and velocity fits: 100 ns or more per item.
    Heavy,
    /// Diffusion-wave assembly: a few nanoseconds per face or cell.
    Light,
}

impl Cost {
    fn minimum_items(self) -> usize {
        match self {
            Cost::Heavy => 512,
            Cost::Light => 8192,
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
pub(crate) fn run_parts<T: Send>(pool: &ThreadPool, parts: Vec<T>, body: impl Fn(T) + Sync) {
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

/// Apply `body(index, item)` to every item.
pub(crate) fn each_mut<T: Send>(
    workers: Option<&ThreadPool>,
    cost: Cost,
    items: &mut [T],
    body: impl Fn(usize, &mut T) + Sync + Send,
) {
    match pool_for(workers, items.len(), cost) {
        Some(pool) => pool.install(|| {
            items
                .par_iter_mut()
                .with_min_len(GRAIN)
                .enumerate()
                .for_each(|(i, item)| body(i, item));
        }),
        None => {
            for (i, item) in items.iter_mut().enumerate() {
                body(i, item);
            }
        }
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
        Some(pool) => pool.install(|| keys.par_iter().with_min_len(GRAIN).for_each(body)),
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
        Some(pool) => pool.install(|| (0..len).into_par_iter().with_min_len(GRAIN).for_each(body)),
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
    pub(crate) unsafe fn element(&self, index: usize) -> &'a mut T {
        assert!(
            index < self.len,
            "disjoint slice index {index} out of {}",
            self.len
        );
        // SAFETY: in bounds, and exclusive per the contract.
        unsafe { &mut *self.start.add(index) }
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
            let chunks: Vec<_> = (0..len.div_ceil(CHUNK)).collect();
            let parts: Vec<T> = pool.install(|| {
                chunks
                    .par_iter()
                    .map(|&c| scan(c * CHUNK..((c + 1) * CHUNK).min(len)))
                    .collect()
            });
            let mut parts = parts.into_iter();
            let first = parts.next().expect("at least one chunk");
            parts.fold(first, join)
        }
        None => scan(0..len),
    }
}
