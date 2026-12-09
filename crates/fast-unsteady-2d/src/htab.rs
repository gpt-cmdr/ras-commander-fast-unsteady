//! Preprocessed hydraulic property tables, retained in their native float32 precision.

use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

#[derive(Debug)]
pub struct Tables<const COLS: usize> {
    pub(crate) ranges: Vec<Range<usize>>,
    pub(crate) values: Vec<[f32; COLS]>,
}

impl<const COLS: usize> Tables<COLS> {
    pub fn from_parts(ranges: Vec<Range<usize>>, values: Vec<[f32; COLS]>) -> Self {
        Self { ranges, values }
    }

    pub fn curve(&self, index: usize) -> &[[f32; COLS]] {
        &self.values[self.ranges[index].clone()]
    }
}

#[derive(Debug)]
pub struct HydraulicTables {
    /// Elevation, volume. Ghost cells have empty curves.
    pub cell_volume: Tables<2>,
    /// Elevation, flow area, wetted perimeter, Manning's n.
    pub face_area: Tables<4>,
    /// Last `face_section` result per face at the model's own length and Manning scale.
    pub(crate) face_memo: FaceMemo,
}

impl HydraulicTables {
    pub fn from_parts(cell_volume: Tables<2>, face_area: Tables<4>) -> Self {
        let face_count = face_area.ranges.len();
        Self {
            cell_volume,
            face_area,
            face_memo: FaceMemo::new(face_count),
        }
    }
}

/// One memo slot per face, keyed by the elevation's bits. `face_section` is a pure function of
/// the face's curve, length, elevation and Manning scale, so a hit returns exactly what the call
/// would compute. Callers repeat their previous elevation for a face 67-89% of the time.
///
/// Each slot is a 64-byte (one cache line) sequence lock holding `[area, perimeter, manning_n,
/// radius, r^(2/3), r^(4/3)]`, where the two power slots use `u64::MAX` as an unpopulated
/// sentinel so DW and SWE-ELM each cache only the power they need.
#[derive(Default)]
pub(crate) struct FaceMemo {
    slots: Vec<MemoSlot>,
}

const UNSET_POW: u64 = u64::MAX;

#[repr(align(64))]
struct MemoSlot {
    sequence: AtomicU32,
    elevation: AtomicU64,
    values: [AtomicU64; 6],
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
                    // A NaN payload `face_section` never memoizes (NaN returns early).
                    elevation: AtomicU64::new(u64::MAX),
                    values: [
                        AtomicU64::new(0),
                        AtomicU64::new(0),
                        AtomicU64::new(0),
                        AtomicU64::new(0),
                        AtomicU64::new(UNSET_POW),
                        AtomicU64::new(UNSET_POW),
                    ],
                })
                .collect(),
        }
    }

    /// `compute()` for `face` at `elevation`, or the slot's copy of it.
    #[inline]
    pub(crate) fn get_or(
        &self,
        face: usize,
        elevation: f64,
        compute: impl FnOnce() -> (FaceHydraulics, f64),
    ) -> (FaceHydraulics, f64) {
        let Some(slot) = self.slots.get(face) else {
            return compute();
        };
        let bits = elevation.to_bits();
        let before = slot.sequence.load(Ordering::Acquire);
        if before & 1 == 0 && slot.elevation.load(Ordering::Relaxed) == bits {
            let v0 = f64::from_bits(slot.values[0].load(Ordering::Relaxed));
            let v1 = f64::from_bits(slot.values[1].load(Ordering::Relaxed));
            let v2 = f64::from_bits(slot.values[2].load(Ordering::Relaxed));
            let v3 = f64::from_bits(slot.values[3].load(Ordering::Relaxed));
            fence(Ordering::Acquire);
            if slot.sequence.load(Ordering::Relaxed) == before {
                let section = FaceHydraulics {
                    area: v0,
                    perimeter: v1,
                    manning_n: v2,
                };
                return (section, v3);
            }
        }
        let result = compute();
        if before & 1 == 0
            && slot
                .sequence
                .compare_exchange(before, before + 1, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            fence(Ordering::Release);
            slot.elevation.store(bits, Ordering::Relaxed);
            let (h, radius) = result;
            slot.values[0].store(h.area.to_bits(), Ordering::Relaxed);
            slot.values[1].store(h.perimeter.to_bits(), Ordering::Relaxed);
            slot.values[2].store(h.manning_n.to_bits(), Ordering::Relaxed);
            slot.values[3].store(radius.to_bits(), Ordering::Relaxed);
            slot.values[4].store(UNSET_POW, Ordering::Relaxed);
            slot.values[5].store(UNSET_POW, Ordering::Relaxed);
            slot.sequence.store(before + 2, Ordering::Release);
        }
        result
    }

    /// Like [`Self::get_or`], also caching `pow_fn(radius)` in slot `POW_IDX` (`4` for `r^(2/3)`,
    /// `5` for `r^(4/3)`), eliminating redundant `native_pow::pow` calls on memo hits.
    #[inline]
    pub(crate) fn get_or_with_pow<const POW_IDX: usize>(
        &self,
        face: usize,
        elevation: f64,
        compute: impl FnOnce() -> (FaceHydraulics, f64),
        pow_fn: impl FnOnce(f64) -> f64,
    ) -> (FaceHydraulics, f64, f64) {
        let Some(slot) = self.slots.get(face) else {
            let (h, r) = compute();
            let p = if r > 0.0 { pow_fn(r) } else { 0.0 };
            return (h, r, p);
        };
        let bits = elevation.to_bits();
        let before = slot.sequence.load(Ordering::Acquire);
        let mut cached_section: Option<(FaceHydraulics, f64)> = None;
        let mut other_pow_bits = UNSET_POW;
        let other_idx = if POW_IDX == 4 { 5 } else { 4 };
        if before & 1 == 0 && slot.elevation.load(Ordering::Relaxed) == bits {
            let v0 = f64::from_bits(slot.values[0].load(Ordering::Relaxed));
            let v1 = f64::from_bits(slot.values[1].load(Ordering::Relaxed));
            let v2 = f64::from_bits(slot.values[2].load(Ordering::Relaxed));
            let v3 = f64::from_bits(slot.values[3].load(Ordering::Relaxed));
            let p_bits = slot.values[POW_IDX].load(Ordering::Relaxed);
            let o_bits = slot.values[other_idx].load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            if slot.sequence.load(Ordering::Relaxed) == before {
                let section = FaceHydraulics {
                    area: v0,
                    perimeter: v1,
                    manning_n: v2,
                };
                if p_bits != UNSET_POW {
                    return (section, v3, f64::from_bits(p_bits));
                }
                cached_section = Some((section, v3));
                other_pow_bits = o_bits;
            }
        }
        let (h, radius) = match cached_section {
            Some(found) => found,
            None => compute(),
        };
        let pow_val = if radius > 0.0 { pow_fn(radius) } else { 0.0 };
        if before & 1 == 0
            && slot
                .sequence
                .compare_exchange(before, before + 1, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            fence(Ordering::Release);
            slot.elevation.store(bits, Ordering::Relaxed);
            slot.values[0].store(h.area.to_bits(), Ordering::Relaxed);
            slot.values[1].store(h.perimeter.to_bits(), Ordering::Relaxed);
            slot.values[2].store(h.manning_n.to_bits(), Ordering::Relaxed);
            slot.values[3].store(radius.to_bits(), Ordering::Relaxed);
            slot.values[POW_IDX].store(pow_val.to_bits(), Ordering::Relaxed);
            slot.values[other_idx].store(other_pow_bits, Ordering::Relaxed);
            slot.sequence.store(before + 2, Ordering::Release);
        }
        (h, radius, pow_val)
    }
}

/// Hint-accelerated binary search equivalent to
/// `curve.partition_point(|row| f64::from(row[0]) < elevation)`.
///
/// Checks `*hint` and its immediate +/-1 neighbor segments in $O(1)$ before falling back to
/// `partition_point`. Updates `*hint` to the found index (clamped to `u8::MAX`).
#[inline]
pub fn curve_lookup_hinted<const COLS: usize>(
    curve: &[[f32; COLS]],
    elevation: f64,
    hint: &mut u8,
) -> usize {
    let len = curve.len();
    if len == 0 || elevation.is_nan() {
        return 0;
    }
    let h = usize::from(*hint);
    if h == 0 {
        if elevation <= f64::from(curve[0][0]) {
            return 0;
        }
        if len == 1 || elevation <= f64::from(curve[1][0]) {
            *hint = 1;
            return 1;
        }
    } else if h < len {
        let lo = f64::from(curve[h - 1][0]);
        let hi = f64::from(curve[h][0]);
        if lo < elevation {
            if elevation <= hi {
                return h;
            }
            if h + 1 == len || elevation <= f64::from(curve[h + 1][0]) {
                let next = h + 1;
                if next <= u8::MAX as usize {
                    *hint = next as u8;
                }
                return next;
            }
        } else {
            let prev = h - 1;
            if prev == 0 || f64::from(curve[prev - 1][0]) < elevation {
                *hint = prev as u8;
                return prev;
            }
        }
    } else if h == len && f64::from(curve[len - 1][0]) < elevation {
        return len;
    }
    let upper = curve.partition_point(|row| f64::from(row[0]) < elevation);
    *hint = upper.min(u8::MAX as usize) as u8;
    upper
}

/// Hint-accelerated lookup over a flat `f32` elevation slice, equivalent to
/// `elevations.partition_point(|&z| f64::from(z) < elevation)`.
#[inline]
pub fn elev_lookup_hinted(elevations: &[f32], elevation: f64, hint: &mut u8) -> usize {
    let len = elevations.len();
    if len == 0 || elevation.is_nan() {
        return 0;
    }
    let h = usize::from(*hint);
    if h == 0 {
        if elevation <= f64::from(elevations[0]) {
            return 0;
        }
        if len == 1 || elevation <= f64::from(elevations[1]) {
            *hint = 1;
            return 1;
        }
    } else if h < len {
        let lo = f64::from(elevations[h - 1]);
        let hi = f64::from(elevations[h]);
        if lo < elevation {
            if elevation <= hi {
                return h;
            }
            if h + 1 == len || elevation <= f64::from(elevations[h + 1]) {
                let next = h + 1;
                if next <= u8::MAX as usize {
                    *hint = next as u8;
                }
                return next;
            }
        } else {
            let prev = h - 1;
            if prev == 0 || f64::from(elevations[prev - 1]) < elevation {
                *hint = prev as u8;
                return prev;
            }
        }
    } else if h == len && f64::from(elevations[len - 1]) < elevation {
        return len;
    }
    let upper = elevations.partition_point(|&z| f64::from(z) < elevation);
    *hint = upper.min(u8::MAX as usize) as u8;
    upper
}

/// Evaluate cell storage and local wetted area using a cached segment `hint`.
/// Bitwise identical to [`cell_storage`].
#[inline]
pub fn cell_storage_hinted(
    curve: &[[f32; 2]],
    surface_area: f64,
    elevation: f64,
    hint: &mut u8,
) -> (f64, f64) {
    crate::prof::memo_probe("cell_storage", curve.as_ptr() as usize, elevation.to_bits());
    if curve.is_empty() || elevation.is_nan() {
        return (0.0, 0.0);
    }
    let upper = curve_lookup_hinted(curve, elevation, hint).max(1);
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

/// Evaluate cell storage and the local wetted area used by the solver.
/// At interior knots, use the segment ending at the knot. Above the table, use the full area.
pub fn cell_storage(curve: &[[f32; 2]], surface_area: f64, elevation: f64) -> (f64, f64) {
    crate::prof::memo_probe("cell_storage", curve.as_ptr() as usize, elevation.to_bits());
    if curve.is_empty() || elevation.is_nan() {
        return (0.0, 0.0);
    }
    let upper = curve
        .partition_point(|row| f64::from(row[0]) < elevation)
        .max(1);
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

/// Evaluate cell storage and exact left-derivative local wetted area using a cached segment
/// `hint`. Identical to [`cell_storage_hinted`] for `elevation > curve[0][0]`, but returns
/// `(0.0, 0.0)` at or below `curve[0][0]` (zero sub-invert Newton tangent for opt-in
/// `FAST_UNSTEADY_STRICT_VOLUME=1`, outside HEC-RAS 7.0.2 parity).
#[inline]
pub fn cell_storage_hinted_zero_subinvert(
    curve: &[[f32; 2]],
    surface_area: f64,
    elevation: f64,
    hint: &mut u8,
) -> (f64, f64) {
    crate::prof::memo_probe("cell_storage", curve.as_ptr() as usize, elevation.to_bits());
    if curve.is_empty() || elevation.is_nan() {
        return (0.0, 0.0);
    }
    if elevation <= f64::from(curve[0][0]) {
        *hint = 0;
        return (0.0, 0.0);
    }
    let upper = curve_lookup_hinted(curve, elevation, hint).max(1);
    let low = curve[upper - 1];
    let slope = curve.get(upper).map_or(surface_area, |high| {
        (f64::from(high[1]) - f64::from(low[1])) / (f64::from(high[0]) - f64::from(low[0]))
    });
    let volume = f64::from(low[1]) + (elevation - f64::from(low[0])) * slope;
    (volume, slope)
}

/// Evaluate cell storage and exact left-derivative local wetted area.
/// Identical to [`cell_storage`] for `elevation > curve[0][0]`, but returns `(0.0, 0.0)`
/// at or below `curve[0][0]` (zero sub-invert Newton tangent for opt-in
/// `FAST_UNSTEADY_STRICT_VOLUME=1`, outside HEC-RAS 7.0.2 parity).
pub fn cell_storage_zero_subinvert(
    curve: &[[f32; 2]],
    surface_area: f64,
    elevation: f64,
) -> (f64, f64) {
    crate::prof::memo_probe("cell_storage", curve.as_ptr() as usize, elevation.to_bits());
    if curve.is_empty() || elevation.is_nan() {
        return (0.0, 0.0);
    }
    if elevation <= f64::from(curve[0][0]) {
        return (0.0, 0.0);
    }
    let upper = curve
        .partition_point(|row| f64::from(row[0]) < elevation)
        .max(1);
    let low = curve[upper - 1];
    let slope = curve.get(upper).map_or(surface_area, |high| {
        (f64::from(high[1]) - f64::from(low[1])) / (f64::from(high[0]) - f64::from(low[0]))
    });
    let volume = f64::from(low[1]) + (elevation - f64::from(low[0])) * slope;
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
    crate::prof::memo_probe("face_section", curve.as_ptr() as usize, elevation.to_bits());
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

    let upper = curve.partition_point(|row| f64::from(row[0]) < elevation);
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

pub(crate) fn hydraulic_radius([_, area, perimeter, _]: [f32; 4]) -> f64 {
    if perimeter > 0.0 {
        f64::from(area / perimeter)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hinted_cell_storage_is_bitwise_identical_across_edge_cases() {
        let curves: &[&[[f32; 2]]] = &[
            &[],
            &[[10.0, 0.0]],
            &[
                [10.0, 0.0],
                [10.5, 25.0],
                [11.0, 120.0],
                [12.5, 1_500.0],
                [15.0, 12_000.0],
                [20.0, 62_000.0],
            ],
        ];
        let probes = [
            f64::NEG_INFINITY,
            -5.0,
            9.999_999,
            10.0,
            10.000_001,
            10.5,
            10.75,
            11.0,
            12.499_999,
            12.5,
            15.0,
            19.999,
            20.0,
            20.001,
            100.0,
            f64::INFINITY,
            f64::NAN,
        ];
        let surface_area = 10_000.0;
        for &curve in curves {
            let elevs: Vec<f32> = curve.iter().map(|r| r[0]).collect();
            for init_hint in [0u8, 1, 2, 5, 6, 255] {
                let mut hint_a = init_hint;
                let mut hint_b = init_hint;
                for &z in &probes {
                    let expected = cell_storage(curve, surface_area, z);
                    let actual = cell_storage_hinted(curve, surface_area, z, &mut hint_a);
                    assert_eq!(actual.0.to_bits(), expected.0.to_bits(), "z={z}");
                    assert_eq!(actual.1.to_bits(), expected.1.to_bits(), "z={z}");

                    if !curve.is_empty() && !z.is_nan() {
                        let exp_idx = curve.partition_point(|r| f64::from(r[0]) < z);
                        let got_idx = elev_lookup_hinted(&elevs, z, &mut hint_b);
                        assert_eq!(got_idx, exp_idx, "elev_lookup_hinted z={z}");
                    }
                }
            }
        }
    }

    #[test]
    fn hinted_lookup_handles_curves_longer_than_u8_max() {
        let curve: Vec<[f32; 2]> = (0..300)
            .map(|i| [i as f32 * 0.5, (i * i) as f32])
            .collect();
        let mut hint = 0u8;
        for z in [-1.0, 0.0, 64.0, 127.5, 130.25, 149.5, 200.0, 10.25, 149.25] {
            let expected = cell_storage(&curve, 500.0, z);
            let actual = cell_storage_hinted(&curve, 500.0, z, &mut hint);
            assert_eq!(actual.0.to_bits(), expected.0.to_bits(), "z={z}");
            assert_eq!(actual.1.to_bits(), expected.1.to_bits(), "z={z}");
        }
    }
}
