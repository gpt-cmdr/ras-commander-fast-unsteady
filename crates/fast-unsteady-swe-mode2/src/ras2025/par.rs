//! Loops over lists of cells or faces that give the same bits on any number of threads.
//!
//! A list holds each index once, in rising order, so cutting it in two cuts every output array in
//! two as well: each task owns the slots of its own indices and nothing else, which the borrow
//! checker holds it to. An item is computed from values no task of the loop writes, and the sums
//! inside an item stay in the order of its face list. There is no reduction of floating-point
//! numbers but [`least`], whose answer does not depend on the order.

/// Output arrays that are cut at the same place.
pub(super) trait Columns: Send + Sized {
    fn cut(self, at: usize) -> (Self, Self);
}

impl<T: Send> Columns for &mut [T] {
    fn cut(self, at: usize) -> (Self, Self) {
        self.split_at_mut(at)
    }
}

macro_rules! columns {
    ($($name:ident $slot:tt),+) => {
        impl<$($name: Columns),+> Columns for ($($name,)+) {
            fn cut(self, at: usize) -> (Self, Self) {
                let halves = ($(self.$slot.cut(at),)+);
                (($(halves.$slot.0,)+), ($(halves.$slot.1,)+))
            }
        }
    };
}
columns!(A 0, B 1);
columns!(A 0, B 1, C 2);
columns!(A 0, B 1, C 2, D 3);

/// Items of one task: enough work to repay handing it to another thread.
pub(super) const GRAIN: usize = 512;
/// The grain of a run on one thread.
pub(super) const SERIAL: usize = usize::MAX;

/// Calls `work(i, slot, out)` for every index of a rising list, where slot `slot` of each output
/// array is the one of `i`.
#[inline(always)]
pub(super) fn each<C: Columns>(
    grain: usize,
    list: &[u32],
    mut out: C,
    work: impl Fn(usize, usize, &mut C) + Sync,
) {
    debug_assert!(list.windows(2).all(|w| w[0] < w[1]));
    if list.len() > grain {
        split(grain, list, 0, out, &work);
    } else {
        for &i in list {
            work(i as usize, i as usize, &mut out);
        }
    }
}

fn split<C: Columns, W: Fn(usize, usize, &mut C) + Sync>(
    grain: usize,
    list: &[u32],
    base: usize,
    mut out: C,
    work: &W,
) {
    if list.len() <= grain.max(1) {
        for &i in list {
            work(i as usize, i as usize - base, &mut out);
        }
        return;
    }
    let (low, high) = list.split_at(list.len() / 2);
    let middle = high[0] as usize;
    let (left, right) = out.cut(middle - base);
    rayon::join(
        || split(grain, low, base, left, work),
        || split(grain, high, middle, right, work),
    );
}

/// Whether every index of a list passes a test.
pub(super) fn all(grain: usize, list: &[u32], test: &(impl Fn(usize) -> bool + Sync)) -> bool {
    if list.len() <= grain.max(1) {
        return list.iter().all(|&i| test(i as usize));
    }
    let (low, high) = list.split_at(list.len() / 2);
    let (a, b) = rayon::join(|| all(grain, low, test), || all(grain, high, test));
    a && b
}

/// The least value over a list. `f64::min` passes over a NaN, and no limit is a negative zero, so
/// any order gives the same bits.
pub(super) fn least(grain: usize, list: &[u32], value: &(impl Fn(usize) -> f64 + Sync)) -> f64 {
    if list.len() <= grain.max(1) {
        let values = list.iter().map(|&i| value(i as usize));
        return values.fold(f64::INFINITY, f64::min);
    }
    let (low, high) = list.split_at(list.len() / 2);
    let (a, b) = rayon::join(|| least(grain, low, value), || least(grain, high, value));
    a.min(b)
}

/// Copies an array.
pub(super) fn copy(grain: usize, to: &mut [f64], from: &[f64]) {
    // A copy is far cheaper than an item of the other loops.
    if from.len() / 16 <= grain {
        to.copy_from_slice(from);
        return;
    }
    let middle = from.len() / 2;
    let ((a, b), (x, y)) = (to.split_at_mut(middle), from.split_at(middle));
    rayon::join(|| copy(grain, a, x), || copy(grain, b, y));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_grain_reaches_each_slot_once_and_no_other() {
        let list: Vec<u32> = (0..1000).filter(|i| i % 7 != 3 && i % 11 != 0).collect();
        for grain in [0, 1, 2, 37, 999, SERIAL] {
            let (mut a, mut b) = (vec![0u32; 1000], vec![0.0f64; 1000]);
            each(grain, &list, (&mut a[..], &mut b[..]), |i, k, (a, b)| {
                a[k] += 1;
                b[k] = i as f64;
            });
            for i in 0..1000 {
                let named = list.contains(&(i as u32));
                assert_eq!(a[i], u32::from(named), "{grain} {i}");
                assert_eq!(b[i], if named { i as f64 } else { 0.0 });
            }
            assert!(all(grain, &list, &|i| a[i] == 1));
            assert!(!all(grain, &list, &|i| i != 998));
            assert_eq!(least(grain, &list, &|i| 5000.0 - i as f64), 4001.0);
            let mut c = vec![0.0; 1000];
            copy(grain, &mut c, &b);
            assert_eq!(b, c);
        }
        assert_eq!(least(1, &[], &|_| 0.0), f64::INFINITY);
    }
}
