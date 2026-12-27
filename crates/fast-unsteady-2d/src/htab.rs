//! Preprocessed hydraulic property tables, retained in their native float32 precision.

pub mod certify;

use std::marker::PhantomData;
use std::ops::{Deref, Range};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

/// Zero-copy read-only typed slice backed by a page-aligned [`memmap2::Mmap`] region.
#[derive(Clone)]
pub(crate) struct MmapArray<T: Copy> {
    mmap: Arc<memmap2::Mmap>,
    byte_offset: usize,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: Copy> MmapArray<T> {
    pub(crate) fn new(
        mmap: Arc<memmap2::Mmap>,
        byte_offset: usize,
        len: usize,
    ) -> Result<Self, String> {
        let elem = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        let byte_len = len
            .checked_mul(elem)
            .ok_or_else(|| "mmap array byte length overflow".to_owned())?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| "mmap array offset overflow".to_owned())?;
        if end > mmap.len() {
            return Err(format!(
                "mmap array range {byte_offset}..{end} exceeds file length {}",
                mmap.len()
            ));
        }
        if len > 0 && !(mmap.as_ptr() as usize + byte_offset).is_multiple_of(align) {
            return Err(format!(
                "mmap array offset {byte_offset} is not aligned to {align} bytes"
            ));
        }
        Ok(Self {
            mmap,
            byte_offset,
            len,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: Constructor verified bounds (`byte_offset + len * size_of::<T>() <= mmap.len()`)
        // and alignment for `T`. The underlying `Arc<Mmap>` outlives the returned borrow, and
        // `MmapArray` is only constructed for POD numeric types where all bit patterns are valid.
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_ptr().add(self.byte_offset).cast::<T>(),
                self.len,
            )
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

impl<T: Copy + std::fmt::Debug> std::fmt::Debug for MmapArray<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MmapArray(len={})", self.len)
    }
}

/// Backing storage for curve ranges: either owned `Vec<Range<usize>>` or zero-copy `mmap`ed
/// prefix-sum offsets (`u32`, length `count + 1`).
#[derive(Debug, Clone)]
pub(crate) enum TableRanges {
    Owned(Vec<Range<usize>>),
    Mapped(MmapArray<u32>),
}

impl TableRanges {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Owned(v) => v.len(),
            Self::Mapped(a) => a.len().saturating_sub(1),
        }
    }

    #[inline]
    pub(crate) fn range(&self, index: usize) -> Range<usize> {
        match self {
            Self::Owned(v) => v[index].clone(),
            Self::Mapped(a) => {
                let s = a.as_slice();
                (s[index] as usize)..(s[index + 1] as usize)
            }
        }
    }

    pub(crate) fn iter(&self) -> TableRangesIter<'_> {
        TableRangesIter {
            ranges: self,
            index: 0,
            len: self.len(),
        }
    }

    pub(crate) fn set(&mut self, index: usize, range: Range<usize>) {
        self.to_owned_mut()[index] = range;
    }

    fn to_owned_mut(&mut self) -> &mut Vec<Range<usize>> {
        if let Self::Mapped(a) = self {
            let s = a.as_slice();
            let owned: Vec<Range<usize>> = s
                .windows(2)
                .map(|w| (w[0] as usize)..(w[1] as usize))
                .collect();
            *self = Self::Owned(owned);
        }
        match self {
            Self::Owned(v) => v,
            Self::Mapped(_) => unreachable!(),
        }
    }
}

pub(crate) struct TableRangesIter<'a> {
    ranges: &'a TableRanges,
    index: usize,
    len: usize,
}

impl Iterator for TableRangesIter<'_> {
    type Item = Range<usize>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.len {
            return None;
        }
        let r = self.ranges.range(self.index);
        self.index += 1;
        Some(r)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len - self.index;
        (rem, Some(rem))
    }
}

/// Backing storage for curve knot rows: either owned `Vec<[f32; COLS]>` or zero-copy `mmap`.
#[derive(Debug, Clone)]
pub(crate) enum TableValues<const COLS: usize> {
    Owned(Vec<[f32; COLS]>),
    Mapped(MmapArray<[f32; COLS]>),
}

impl<const COLS: usize> TableValues<COLS> {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[[f32; COLS]] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mapped(a) => a.as_slice(),
        }
    }

    #[cfg(test)]
    pub(crate) fn push(&mut self, row: [f32; COLS]) {
        self.to_owned_mut().push(row);
    }

    pub(crate) fn extend_from_slice(&mut self, rows: &[[f32; COLS]]) {
        self.to_owned_mut().extend_from_slice(rows);
    }

    fn to_owned_mut(&mut self) -> &mut Vec<[f32; COLS]> {
        if let Self::Mapped(a) = self {
            let owned = a.as_slice().to_vec();
            *self = Self::Owned(owned);
        }
        match self {
            Self::Owned(v) => v,
            Self::Mapped(_) => unreachable!(),
        }
    }
}

impl<const COLS: usize> Deref for TableValues<COLS> {
    type Target = [[f32; COLS]];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

#[derive(Debug, Clone)]
pub struct Tables<const COLS: usize> {
    pub(crate) ranges: TableRanges,
    pub(crate) values: TableValues<COLS>,
}

impl<const COLS: usize> Tables<COLS> {
    pub(crate) fn from_owned(ranges: Vec<Range<usize>>, values: Vec<[f32; COLS]>) -> Self {
        Self {
            ranges: TableRanges::Owned(ranges),
            values: TableValues::Owned(values),
        }
    }

    pub(crate) fn from_mapped(offsets: MmapArray<u32>, values: MmapArray<[f32; COLS]>) -> Self {
        Self {
            ranges: TableRanges::Mapped(offsets),
            values: TableValues::Mapped(values),
        }
    }

    #[inline]
    pub fn curve(&self, index: usize) -> &[[f32; COLS]] {
        &self.values.as_slice()[self.ranges.range(index)]
    }

    pub(crate) fn curve_mut(&mut self, index: usize) -> &mut [[f32; COLS]] {
        let range = self.ranges.range(index);
        &mut self.values.to_owned_mut()[range]
    }

    pub(crate) fn set_range(&mut self, index: usize, range: Range<usize>) {
        self.ranges.set(index, range);
    }
}

#[derive(Debug)]
pub struct HydraulicTables {
    /// Elevation, volume. Ghost cells have empty curves.
    pub cell_volume: Arc<Tables<2>>,
    /// Elevation, flow area, wetted perimeter, Manning's n.
    pub face_area: Arc<Tables<4>>,
    /// Last `face_section` result per face at the model's own length and Manning scale.
    pub(crate) face_memo: FaceMemo,
}

impl HydraulicTables {
    /// The same table values with a fresh section memo.
    pub(crate) fn share(&self) -> Self {
        Self {
            cell_volume: self.cell_volume.clone(),
            face_area: self.face_area.clone(),
            face_memo: FaceMemo::new(self.face_area.ranges.len()),
        }
    }
}

/// One memo slot per face, keyed by the elevation's bits. `face_section` is a pure function of
/// the face's curve, length, elevation and Manning scale, so a hit returns exactly what the call
/// would compute. Callers repeat their previous elevation for a face 67-89% of the time
/// (repeat probe). Each slot is a sequence lock, so the opt-in worker pool may read and
/// fill slots concurrently: a reader that races a writer just computes the value itself.
#[derive(Default)]
pub(crate) struct FaceMemo {
    slots: Vec<MemoSlot>,
}

struct MemoSlot {
    sequence: AtomicU32,
    /// The table bracket of the face's last evaluation, tried first by the next one. Only a
    /// hint: every use verifies it against the curve, so a stale value costs one search.
    bracket: AtomicU32,
    elevation: AtomicU64,
    values: [AtomicU64; 4],
}

impl std::fmt::Debug for FaceMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FaceMemo({} slots)", self.slots.len())
    }
}

impl FaceMemo {
    pub(crate) fn new(faces: usize) -> Self {
        Self {
            slots: (0..faces)
                .map(|_| MemoSlot {
                    sequence: AtomicU32::new(0),
                    bracket: AtomicU32::new(0),
                    // A NaN payload `face_section` never memoizes (NaN returns early).
                    elevation: AtomicU64::new(u64::MAX),
                    values: Default::default(),
                })
                .collect(),
        }
    }

    /// `compute(bracket)` for `face` at `elevation`, or the slot's copy of it. `bracket` is the
    /// table bracket of the face's last computed result; `compute` leaves the one it used.
    #[inline]
    pub(crate) fn get_or(
        &self,
        face: usize,
        elevation: f64,
        compute: impl FnOnce(&mut u32) -> (FaceHydraulics, f64),
    ) -> (FaceHydraulics, f64) {
        let Some(slot) = self.slots.get(face) else {
            return compute(&mut 0);
        };
        let bits = elevation.to_bits();
        let before = slot.sequence.load(Ordering::Acquire);
        if before & 1 == 0 && slot.elevation.load(Ordering::Relaxed) == bits {
            let v = slot
                .values
                .each_ref()
                .map(|v| f64::from_bits(v.load(Ordering::Relaxed)));
            fence(Ordering::Acquire);
            if slot.sequence.load(Ordering::Relaxed) == before {
                let section = FaceHydraulics {
                    area: v[0],
                    perimeter: v[1],
                    manning_n: v[2],
                };
                return (section, v[3]);
            }
        }
        let mut bracket = slot.bracket.load(Ordering::Relaxed);
        let result = compute(&mut bracket);
        slot.bracket.store(bracket, Ordering::Relaxed);
        if before & 1 == 0
            && slot
                .sequence
                .compare_exchange(before, before + 1, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            fence(Ordering::Release);
            slot.elevation.store(bits, Ordering::Relaxed);
            let (h, radius) = result;
            for (cell, value) in slot
                .values
                .iter()
                .zip([h.area, h.perimeter, h.manning_n, radius])
            {
                cell.store(value.to_bits(), Ordering::Relaxed);
            }
            slot.sequence.store(before + 2, Ordering::Release);
        }
        result
    }
}

/// Evaluate cell storage and the local wetted area used by the solver.
/// At interior knots, use the segment ending at the knot. Above the table, use the full area.
pub fn cell_storage(curve: &[[f32; 2]], surface_area: f64, elevation: f64) -> (f64, f64) {
    cell_storage_with(curve, surface_area, elevation, search)
}

/// [`cell_storage`], trying the bracket `*hint` before the binary search and leaving the
/// bracket it used there.
#[inline]
pub(crate) fn cell_storage_hinted(
    curve: &[[f32; 2]],
    surface_area: f64,
    elevation: f64,
    hint: &mut u32,
) -> (f64, f64) {
    cell_storage_with(curve, surface_area, elevation, |curve, z| {
        hinted(curve, z, hint)
    })
}

/// Rebuild a volume table around neighboring rows that share an elevation, as HEC-RAS 7.0.2 does
/// when it reads one. Its preprocessor writes such pairs when two elevations round to one float32
/// (eBFE Spring: 48 of 343,014 cells).
///
/// The lower row of the pair moves down to halfway between the row below and the pair, on the line
/// between those two. From there up to the pair the slope is the mean of the slope below the pair
/// and the slope above it (`surface_area` above the last row), and every higher row keeps its
/// distance in volume from the pair. Found by experiment: the repaired table gives native's stages,
/// bit for bit in single cells and within one float32 step with a pair in each of 12,926 cells.
///
/// A pair in the first two rows and three rows at one elevation stay as they are, and the reader
/// refuses them. Native doesn't fill the cell of the first and goes unstable on the second.
pub(crate) fn repair_repeats(curve: &mut [[f32; 2]], surface_area: f64) {
    if curve.windows(2).all(|w| w[0][0] != w[1][0]) {
        return;
    }
    let raw: Vec<_> = curve.iter().map(|row| row.map(f64::from)).collect();
    let slope = |low: [f64; 2], high: [f64; 2]| (high[1] - low[1]) / (high[0] - low[0]);
    let mut shift = 0.0;
    for upper in 2..raw.len() {
        let [below, low, high] = [raw[upper - 2], raw[upper - 1], raw[upper]];
        let above = raw.get(upper + 1).copied();
        if below[0] < low[0] && low[0] == high[0] && above.is_none_or(|row| row[0] > high[0]) {
            let slope_below = slope(below, low);
            let slope_above = above.map_or(surface_area, |row| slope(high, row));
            let middle = f64::from((0.5 * (below[0] + low[0])) as f32);
            let volume = below[1] + slope_below * (middle - below[0]);
            curve[upper - 1] = [middle as f32, (volume + shift) as f32];
            let mean = 0.5 * (slope_below + slope_above);
            shift += volume + mean * (high[0] - middle) - high[1];
        }
        curve[upper][1] = (high[1] + shift) as f32;
    }
}

/// The first row at or above `elevation`. Table elevations increase strictly (checked when the
/// tables are read), so the rows below it are exactly the ones before it.
#[inline]
fn search<const N: usize>(curve: &[[f32; N]], elevation: f64) -> usize {
    curve.partition_point(|row| f64::from(row[0]) < elevation)
}

/// [`search`] in constant time when `*hint` still is the answer: the row before it is below
/// `elevation` and the row at it is not. On an increasing curve only one index passes both
/// tests, so an accepted hint is the searched result.
#[inline]
fn hinted<const N: usize>(curve: &[[f32; N]], elevation: f64, hint: &mut u32) -> usize {
    let at = *hint as usize;
    if at <= curve.len()
        && (at == 0 || f64::from(curve[at - 1][0]) < elevation)
        && curve
            .get(at)
            .is_none_or(|row| f64::from(row[0]) >= elevation)
    {
        return at;
    }
    let found = search(curve, elevation);
    *hint = found as u32;
    found
}

#[inline]
fn cell_storage_with(
    curve: &[[f32; 2]],
    surface_area: f64,
    elevation: f64,
    find: impl FnOnce(&[[f32; 2]], f64) -> usize,
) -> (f64, f64) {
    if curve.is_empty() || elevation.is_nan() {
        return (0.0, 0.0);
    }
    let upper = find(curve, elevation).max(1);
    let low = curve[upper - 1];
    let slope = curve.get(upper).map_or(surface_area, |high| {
        (f64::from(high[1]) - f64::from(low[1])) / (f64::from(high[0]) - f64::from(low[0]))
    });
    let volume = if elevation <= f64::from(curve[0][0]) {
        0.0
    } else {
        f64::from(low[1]) + (elevation - f64::from(low[0])) * slope
    };
    (volume, slope)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FaceHydraulics {
    pub area: f64,
    pub perimeter: f64,
    pub manning_n: f64,
}

/// Evaluate the tabulated face section at an elevation in the model's hydraulic units.
pub fn face_hydraulics(curve: &[[f32; 4]], length: f64, elevation: f64) -> FaceHydraulics {
    face_section(curve, length, elevation, 1.0).0
}

/// The solver interpolates hydraulic radius independently of area and wetted perimeter.
pub(crate) fn face_section(
    curve: &[[f32; 4]],
    length: f64,
    elevation: f64,
    manning_scale: f64,
) -> (FaceHydraulics, f64) {
    face_section_with(curve, length, elevation, manning_scale, search)
}

/// [`face_section`], trying the bracket `*hint` before the binary search and leaving the
/// bracket it used there.
#[inline]
pub(crate) fn face_section_hinted(
    curve: &[[f32; 4]],
    length: f64,
    elevation: f64,
    manning_scale: f64,
    hint: &mut u32,
) -> (FaceHydraulics, f64) {
    face_section_with(curve, length, elevation, manning_scale, |curve, z| {
        hinted(curve, z, hint)
    })
}

#[inline]
fn face_section_with(
    curve: &[[f32; 4]],
    length: f64,
    elevation: f64,
    manning_scale: f64,
    find: impl FnOnce(&[[f32; 4]], f64) -> usize,
) -> (FaceHydraulics, f64) {
    let Some(first) = curve.first() else {
        return (FaceHydraulics::default(), 0.0);
    };
    if elevation.is_nan() {
        return (FaceHydraulics::default(), 0.0);
    }
    let roughness = |n| f64::from((n * manning_scale) as f32);
    if elevation <= f64::from(first[0]) {
        let section = FaceHydraulics {
            area: f64::from(first[1]),
            perimeter: f64::from(first[2]),
            manning_n: roughness(f64::from(first[3])),
        };
        return (section, hydraulic_radius(*first));
    }

    let upper = find(curve, elevation);
    let low_knot = curve[upper - 1];
    let low = low_knot.map(f64::from);
    let low_radius = hydraulic_radius(low_knot);
    if let Some(&high_knot) = curve.get(upper) {
        let high = high_knot.map(f64::from);
        let fraction = (high[0] - elevation) / (low[0] - high[0]);
        let high_radius = hydraulic_radius(high_knot);
        let lower_n = roughness(low[3]);
        let upper_n = roughness(high[3]);
        let section = FaceHydraulics {
            area: high[1] + (high[1] - low[1]) * fraction,
            perimeter: high[2] + (high[2] - low[2]) * fraction,
            manning_n: upper_n + (upper_n - lower_n) * fraction,
        };
        return (section, high_radius + (high_radius - low_radius) * fraction);
    }
    let depth_above_table = elevation - low[0];
    let area = low[1] + depth_above_table * length;
    let radius = if low_radius > 0.0 {
        low_radius * area / low[1]
    } else {
        depth_above_table
    };
    let section = FaceHydraulics {
        area,
        perimeter: low[2],
        manning_n: roughness(low[3]),
    };
    (section, radius)
}

fn hydraulic_radius([_, area, perimeter, _]: [f32; 4]) -> f64 {
    if perimeter > 0.0 {
        f64::from(area / perimeter)
    } else {
        0.0
    }
}

#[cfg(test)]
mod hint_tests {
    use super::*;

    /// Tables that HEC-RAS 7.0.2 was given in a closed cell with a constant inflow, and the volumes
    /// that its stages show it used.
    #[test]
    fn repeated_elevations_are_repaired_as_native_does() {
        let start = [
            [0.0, 0.0],
            [0.5, 20_000.0],
            [1.0, 45_000.0],
            [1.5, 75_000.0],
        ];
        let mend = |rows: &[[f32; 2]]| {
            let mut curve = [&start, rows].concat();
            repair_repeats(&mut curve, 100_000.0);
            curve
        };
        // Slopes 60,000 below the pair and 75,000 above it.
        assert_eq!(
            mend(&[[1.5, 75_001.0], [2.5, 150_001.0], [3.0, 195_001.0]])[3..],
            [
                [1.25, 60_000.0],
                [1.5, 76_875.0],
                [2.5, 151_875.0],
                [3.0, 196_875.0]
            ]
        );
        // The step in volume at the pair is dropped.
        assert_eq!(
            mend(&[[1.5, 80_000.0], [2.5, 150_000.0]])[3..],
            [[1.25, 60_000.0], [1.5, 76_250.0], [2.5, 146_250.0]]
        );
        // Above the last row the slope is the cell's surface area.
        assert_eq!(
            mend(&[[1.5, 75_000.0]])[3..],
            [[1.25, 60_000.0], [1.5, 80_000.0]]
        );
        // Two pairs: the second one's shift adds to the first one's.
        assert_eq!(
            mend(&[
                [1.5, 75_000.0],
                [2.5, 150_000.0],
                [2.5, 150_000.0],
                [3.5, 245_000.0]
            ])[4..],
            [
                [1.5, 76_875.0],
                [2.0, 114_375.0],
                [2.5, 156_875.0],
                [3.5, 251_875.0]
            ]
        );
        // Left alone: no pair, a pair in the first rows, three rows at one elevation.
        for rows in [
            vec![[0.0, 0.0], [1.0, 2.0], [2.0, 5.0]],
            vec![[0.0, 0.0], [0.0, 1.0], [2.0, 5.0]],
            vec![[0.0, 0.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0], [2.0, 5.0]],
        ] {
            let mut curve = rows.clone();
            repair_repeats(&mut curve, 10.0);
            assert_eq!(curve, rows);
        }
    }

    /// Every hint, right, wrong or out of range, gives the searched bracket and the same bits,
    /// below, on, between and above the knots.
    #[test]
    fn a_hinted_lookup_is_the_searched_lookup() {
        let cells: Vec<[f32; 2]> = (0..9)
            .map(|k| [100.0 + 0.5 * k as f32, (k * k) as f32])
            .collect();
        let faces: Vec<[f32; 4]> = (0..9)
            .map(|k| {
                let k = k as f32;
                [100.0 + 0.5 * k, 3.0 * k, 4.0 + k, 0.03 + 0.001 * k]
            })
            .collect();
        for step in -4..50 {
            let z = 100.0 + 0.125 * f64::from(step);
            let want = search(&cells, z);
            let storage = cell_storage(&cells, 25.0, z);
            let (section, radius) = face_section(&faces, 10.0, z, 0.67);
            for start in 0..=11_u32 {
                let mut hint = start;
                assert_eq!(hinted(&cells, z, &mut hint), want, "z {z} hint {start}");
                assert_eq!(hint as usize, want);
                let mut hint = start;
                let got = cell_storage_hinted(&cells, 25.0, z, &mut hint);
                assert_eq!(got.0.to_bits(), storage.0.to_bits());
                assert_eq!(got.1.to_bits(), storage.1.to_bits());
                let mut hint = start;
                let (got, got_radius) = face_section_hinted(&faces, 10.0, z, 0.67, &mut hint);
                assert_eq!(got.area.to_bits(), section.area.to_bits());
                assert_eq!(got.perimeter.to_bits(), section.perimeter.to_bits());
                assert_eq!(got.manning_n.to_bits(), section.manning_n.to_bits());
                assert_eq!(got_radius.to_bits(), radius.to_bits());
            }
        }
    }
}
