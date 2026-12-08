//! Deterministic data parallelism for the 2D engines.
//!
//! Every helper is an element map: each item is computed alone from shared, read-only
//! state, so the result is the serial result bit for bit at any thread count and any
//! split. Reductions, sums and scatters whose order matters stay serial at their call
//! sites. Without a worker pool (or below a loop's size threshold) every helper runs
//! the plain serial loop.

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
}

impl Cost {
    fn minimum_items(self) -> usize {
        match self {
            Cost::Heavy => 512,
        }
    }
}

static FORCE_PARALLEL: AtomicBool = AtomicBool::new(false);

/// Run every loop in parallel whenever a worker pool is set, whatever its size or
/// cost (down to `GRAIN` items). For determinism tests: results never depend on it.
pub fn force_parallel(on: bool) {
    FORCE_PARALLEL.store(on, Ordering::Relaxed);
}

#[inline]
pub(crate) fn is_forced_parallel() -> bool {
    FORCE_PARALLEL.load(Ordering::Relaxed)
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

/// Collect `map(keys[i])` in order.
pub(crate) fn map_collect<K: Sync, T: Send>(
    workers: Option<&ThreadPool>,
    cost: Cost,
    keys: &[K],
    map: impl Fn(&K) -> T + Sync + Send,
) -> Vec<T> {
    match pool_for(workers, keys.len(), cost) {
        Some(pool) => pool.install(|| keys.par_iter().with_min_len(GRAIN).map(map).collect()),
        None => keys.iter().map(map).collect(),
    }
}
