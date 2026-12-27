//! Load-time and opt-in HTAB certifier translating the Wave 2 `T9` predicates
//! (`CertifyModel` + `HypsometricBridge` + `BaseClamp`).
//!
//! Validates every 2D cell volume-elevation table in exact dyadic rational arithmetic over the
//! stored `f32` bits (zero rounding in the check itself, matching `Htab.check` and
//! `Htab.checkStrict` in exact arithmetic):
//!
//! - Cleanly classifies empty curves as perimeter ghost cells (`cell >= physical_cell_count`)
//!   versus active physical interior cells (`cell < physical_cell_count`).
//! - Checks finiteness of all knots and surface area, zero volume at the first knot (`T9.N2`),
//!   strictly increasing elevation knots, non-decreasing volume (`dV/dz >= 0`), convexity of
//!   `V(z)` (`0 <= s_0 <= s_1 <= ... <= s_{m-1} <= surface_area`, `T9.N1`/`T9.N3`), and strictly
//!   positive first slope (`Htab.StrictValid`, `T9.7`).
//! - Characterizes the sub-invert slope behavior (`cell_storage` returns `first_slope` below the
//!   first elevation knot) and native step-8 `BaseClamp` alignment (`H.11`, `H.11d`, `H.11N2`).
//!
//! Opt-in environment controls (zero overhead and zero behavioral change when unset):
//! - `FAST_UNSTEADY_HTAB_AUDIT=1`: certify every loaded flow area and emit a structured summary
//!   line to stderr.
//! - `FAST_UNSTEADY_HTAB_STRICT=1` with `FAST_UNSTEADY_STRICT_VOLUME=1` checks every loaded
//!   flow area and fails fast if any cell
//!   violates `Htab.StrictValid` or ghost/physical empty-curve classification.

use crate::geometry::{FlowArea, Geometry};
use std::fmt;

/// Maximum number of detailed violation records retained per [`HtabCertificationReport`].
pub const MAX_SAMPLE_VIOLATIONS: usize = 64;

/// Classification of a single cell's volume-elevation table relative to mesh topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellTableClass {
    /// Physical cell (`cell < physical_cell_count`) with a non-empty volume-elevation table.
    ActivePhysical,
    /// Perimeter ghost cell (`cell >= physical_cell_count`) with an expected empty table.
    PerimeterGhost,
    /// Physical cell with an empty volume-elevation table (violates `Htab.Valid`).
    ActiveInteriorEmpty,
    /// Perimeter ghost cell with a non-empty table (violates mesh ghost convention).
    UnexpectedGhostTable,
}

/// Violation detected while certifying a cell volume-elevation table against `T9`.
#[derive(Debug, Clone, PartialEq)]
pub enum HtabViolation {
    /// A physical cell (`cell < physical_cell_count`) has an empty volume-elevation table.
    EmptyPhysicalCell { cell: usize },
    /// A perimeter ghost cell (`cell >= physical_cell_count`) has a non-empty table.
    NonEmptyGhostCell { cell: usize, knots: usize },
    /// A stored knot contains a `NaN` or infinite elevation or volume.
    NonFiniteKnot {
        cell: usize,
        knot: usize,
        elevation: f32,
        volume: f32,
    },
    /// The cell surface area is non-finite or negative.
    InvalidSurfaceArea { cell: usize, surface_area: f32 },
    /// The first knot has non-zero volume (`k0.volume != 0.0`, `T9.N2`).
    NonZeroFirstVolume { cell: usize, volume: f32 },
    /// Consecutive elevation knots are not strictly increasing (`z[j] >= z[j + 1]`).
    NonIncreasingElevation {
        cell: usize,
        segment: usize,
        z0: f32,
        z1: f32,
    },
    /// Consecutive volumes decrease (`v[j + 1] < v[j]`, negative discrete surface area).
    DecreasingVolume {
        cell: usize,
        segment: usize,
        v0: f32,
        v1: f32,
    },
    /// Adjacent chord slopes decrease across an interior breakpoint (`s[j + 1] < s[j]`, `T9.N1`).
    NonConvexBreakpoint {
        cell: usize,
        breakpoint: usize,
        prev_slope: f64,
        next_slope: f64,
        normalized_drop: f64,
    },
    /// The top segment slope exceeds the cell's full surface area (`s_last > area`, `T9.N3`).
    TopSlopeExceedsSurfaceArea {
        cell: usize,
        top_slope: f64,
        surface_area: f64,
        normalized_excess: f64,
    },
    /// The table satisfies `Htab.Valid` (or has zero initial slope) but fails `Htab.StrictValid`
    /// because `first_slope <= 0`, leaving the sub-invert Newton diagonal slope non-positive.
    ZeroFirstSlope { cell: usize },
}

/// Result of certifying one non-empty cell volume-elevation curve against `Htab.Valid` and
/// `Htab.StrictValid`.
#[derive(Debug, Clone, PartialEq)]
pub struct CellCurveStatus {
    /// True iff the curve satisfies `Htab.Valid` (non-empty, finite, `v[0] == 0`, strictly
    /// increasing elevations, `0 <= s_0 <= ... <= s_{m-1} <= surface_area`).
    pub valid: bool,
    /// True iff `valid && first_slope > 0` (`Htab.StrictValid`, ensuring strictly positive
    /// sub-invert and in-table slopes for `T9.7`).
    pub strict_valid: bool,
    /// Slope returned by [`crate::htab::cell_storage`] at and below the first knot.
    pub first_slope: f64,
    /// Number of knots in the table.
    pub knot_count: usize,
    /// Number of interior breakpoints checked for convexity (`knot_count.saturating_sub(2)`).
    pub breakpoint_count: usize,
    /// Number of interior breakpoints where `s[j + 1] < s[j]`.
    pub non_convex_breakpoints: usize,
    /// Largest normalized interior slope drop `(s[j] - s[j + 1]) / scale`.
    pub worst_interior_slope_drop: f64,
    /// Normalized top-segment slope excess `(s_last - area) / scale`, or `0.0` if within bound.
    pub top_slope_excess: f64,
    /// Per-curve violations recorded during validation.
    pub violations: Vec<HtabViolation>,
}

/// Summary report produced by [`certify_htab_tables`] for a [`FlowArea`].
#[derive(Debug, Clone, PartialEq)]
pub struct HtabCertificationReport {
    pub area_name: String,
    pub total_cells: usize,
    pub physical_cells: usize,
    pub perimeter_ghost_cells: usize,
    pub active_interior_empty_cells: usize,
    pub unexpected_ghost_table_cells: usize,
    pub single_row_cells: usize,
    pub total_knots: usize,
    pub total_breakpoints: usize,
    /// Number of cells failing `Htab.Valid` or ghost/physical empty-curve classification.
    pub invalid_cells: usize,
    pub non_finite_knot_cells: usize,
    pub invalid_surface_area_cells: usize,
    pub nonzero_first_volume_cells: usize,
    pub non_increasing_elevation_cells: usize,
    pub decreasing_volume_cells: usize,
    pub non_convex_cells: usize,
    pub non_convex_breakpoints: usize,
    pub top_slope_exceeds_area_cells: usize,
    /// Physical cells with `first_slope == 0` (fail `Htab.StrictValid` even if `Htab.Valid`).
    pub zero_first_slope_cells: usize,
    /// Physical cells with strictly positive `first_slope` (where `cell_storage` returns a
    /// positive slope below the invert, per the sub-invert slope rule).
    pub subinvert_positive_slope_cells: usize,
    /// Physical cells whose first table elevation differs from `Cell::minimum_elevation`.
    pub invert_mismatch_cells: usize,
    /// Physical cells whose first table elevation sits strictly above the lowest adjacent face
    /// minimum elevation (native step-8 `BaseClamp` not satisfied).
    pub invert_above_face_min_cells: usize,
    /// Physical cells whose first table elevation equals the lowest adjacent face minimum
    /// elevation (aligned with native step-8 `BaseClamp`).
    pub base_clamp_aligned_cells: usize,
    /// Single-row physical cells whose first elevation equals the lowest adjacent face minimum
    /// elevation (subject to the one-row base-clamp excess caveat `H.11N2`).
    pub single_row_base_clamp_risk_cells: usize,
    /// Minimum `first_slope / surface_area` across strictly valid physical cells (`0.0` if none).
    pub min_first_slope_ratio: f64,
    /// Maximum `first_slope / surface_area` across strictly valid physical cells (`0.0` if none).
    pub max_first_slope_ratio: f64,
    /// Worst normalized interior slope drop `(s[j] - s[j + 1]) / scale`.
    pub worst_interior_slope_drop: f64,
    /// Worst normalized top-slope excess `(s_last - area) / scale`.
    pub worst_top_slope_excess: f64,
    /// Sample of detailed violations (capped at [`MAX_SAMPLE_VIOLATIONS`]).
    pub sample_violations: Vec<HtabViolation>,
}

impl HtabCertificationReport {
    /// True iff all physical cells satisfy `Htab.Valid` and all ghost cells are empty.
    pub fn is_valid(&self) -> bool {
        self.invalid_cells == 0
    }

    /// True iff all physical cells satisfy `Htab.StrictValid` (`Htab.Valid` and
    /// `first_slope > 0`) and all ghost cells are empty.
    pub fn is_strict_valid(&self) -> bool {
        self.invalid_cells == 0 && self.zero_first_slope_cells == 0
    }

    /// Format a compact, structured single-line audit summary suitable for stderr logging.
    pub fn format_summary(&self) -> String {
        let status = if self.is_strict_valid() {
            "STRICT_OK"
        } else if self.is_valid() {
            "VALID_NON_STRICT"
        } else {
            "INVALID"
        };
        format!(
            "htab_audit area={:?} status={} physical={} ghost={} empty_physical={} \
             nonempty_ghost={} knots={} breakpoints={} single_row={} invalid_cells={} \
             non_convex_cells={} non_convex_breaks={} top_excess_cells={} v0_nonzero={} \
             z_not_strict={} v_dec={} zero_first_slope={} subinvert_pos_slope={} \
             first_slope_ratio=[{:.6e},{:.6e}] invert_mismatch={} invert_above_face_min={} \
             base_clamp_aligned={} single_row_base_clamp_risk={} worst_drop={:.3e} \
             worst_top_excess={:.3e}",
            self.area_name,
            status,
            self.physical_cells,
            self.perimeter_ghost_cells,
            self.active_interior_empty_cells,
            self.unexpected_ghost_table_cells,
            self.total_knots,
            self.total_breakpoints,
            self.single_row_cells,
            self.invalid_cells,
            self.non_convex_cells,
            self.non_convex_breakpoints,
            self.top_slope_exceeds_area_cells,
            self.nonzero_first_volume_cells,
            self.non_increasing_elevation_cells,
            self.decreasing_volume_cells,
            self.zero_first_slope_cells,
            self.subinvert_positive_slope_cells,
            self.min_first_slope_ratio,
            self.max_first_slope_ratio,
            self.invert_mismatch_cells,
            self.invert_above_face_min_cells,
            self.base_clamp_aligned_cells,
            self.single_row_base_clamp_risk_cells,
            self.worst_interior_slope_drop,
            self.worst_top_slope_excess,
        )
    }
}

impl fmt::Display for HtabCertificationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_summary())
    }
}

/// Exact 640-bit two's-complement dyadic accumulator scaled by `2^298`.
///
/// Every finite `f32` equals `m * 2^e` with `|m| < 2^24` and `e in [-149, 104]`. The product of
/// any two finite `f32` values therefore has `|m_a * m_b| < 2^48` and exponent `e_a + e_b in
/// [-298, 208]`. Shifting by `+298` places every product cleanly inside bits `0..554`, leaving
/// over 80 bits of signed headroom in `[u64; 10]` for summing up to 8 products with zero
/// rounding, zero overflow, and zero heap allocation.
#[derive(Clone, Copy, Default)]
struct ExactDyadicSum {
    limbs: [u64; 10],
}

impl ExactDyadicSum {
    /// Decode a finite `f32` into `(mantissa, exponent)` such that `x == mantissa * 2^exponent`.
    #[inline]
    fn decode_f32(x: f32) -> (i64, i32) {
        let bits = x.to_bits();
        let sign = (bits >> 31) != 0;
        let exp_bits = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x007f_ffff;
        if exp_bits == 0 && frac == 0 {
            return (0, 0);
        }
        let (mant, exp) = if exp_bits == 0 {
            (frac as i64, -149)
        } else {
            (((1u32 << 23) | frac) as i64, exp_bits - 127 - 23)
        };
        if sign { (-mant, exp) } else { (mant, exp) }
    }

    #[inline]
    fn add_f32_prod(&mut self, a: f32, b: f32, negate: bool) {
        let (ma, ea) = Self::decode_f32(a);
        if ma == 0 {
            return;
        }
        let (mb, eb) = Self::decode_f32(b);
        if mb == 0 {
            return;
        }
        let mut prod = ma * mb;
        if negate {
            prod = -prod;
        }
        let shift = (ea + eb + 298) as usize;
        let word = shift / 64;
        let bit = shift % 64;
        let mag = u128::from(prod.unsigned_abs()) << bit;
        let lo = mag as u64;
        let hi = (mag >> 64) as u64;

        if prod > 0 {
            let (s0, c0) = self.limbs[word].overflowing_add(lo);
            self.limbs[word] = s0;
            let (s1, c1) = self.limbs[word + 1].overflowing_add(hi + u64::from(c0));
            self.limbs[word + 1] = s1;
            let mut carry = u64::from(c1);
            let mut idx = word + 2;
            while carry != 0 && idx < self.limbs.len() {
                let (s, c) = self.limbs[idx].overflowing_add(carry);
                self.limbs[idx] = s;
                carry = u64::from(c);
                idx += 1;
            }
        } else {
            let (s0, b0) = self.limbs[word].overflowing_sub(lo);
            self.limbs[word] = s0;
            let (s1, b1) = self.limbs[word + 1].overflowing_sub(hi + u64::from(b0));
            self.limbs[word + 1] = s1;
            let mut borrow = u64::from(b1);
            let mut idx = word + 2;
            while borrow != 0 && idx < self.limbs.len() {
                let (s, b) = self.limbs[idx].overflowing_sub(borrow);
                self.limbs[idx] = s;
                borrow = u64::from(b);
                idx += 1;
            }
        }
    }

    #[inline]
    fn is_nonneg(&self) -> bool {
        (self.limbs[9] >> 63) == 0
    }
}

/// Exact rational check of `(k1[1] - k0[1]) / (k1[0] - k0[0]) <= (k2[1] - k1[1]) / (k2[0] - k1[0])`
/// assuming finite knots with `k0[0] < k1[0] < k2[0]`.
#[inline]
fn chord_slope_le_exact(k0: [f32; 2], k1: [f32; 2], k2: [f32; 2]) -> bool {
    // Equivalent to (v2 - v1) * (z1 - z0) - (v1 - v0) * (z2 - z1) >= 0.
    // Expanding cancels the v1 * z1 term, leaving six exact f32 products.
    let [z0, v0] = k0;
    let [z1, v1] = k1;
    let [z2, v2] = k2;
    let mut sum = ExactDyadicSum::default();
    sum.add_f32_prod(v2, z1, false);
    sum.add_f32_prod(v2, z0, true);
    sum.add_f32_prod(v1, z0, false);
    sum.add_f32_prod(v1, z2, true);
    sum.add_f32_prod(v0, z2, false);
    sum.add_f32_prod(v0, z1, true);
    sum.is_nonneg()
}

/// Exact rational check of `(k1[1] - k0[1]) / (k1[0] - k0[0]) <= surface_area` assuming finite
/// inputs with `k0[0] < k1[0]`.
#[inline]
fn chord_slope_le_area_exact(k0: [f32; 2], k1: [f32; 2], surface_area: f32) -> bool {
    // Equivalent to surface_area * (z1 - z0) - (v1 - v0) >= 0.
    let [z0, v0] = k0;
    let [z1, v1] = k1;
    let mut sum = ExactDyadicSum::default();
    sum.add_f32_prod(surface_area, z1, false);
    sum.add_f32_prod(surface_area, z0, true);
    sum.add_f32_prod(v1, 1.0f32, true);
    sum.add_f32_prod(v0, 1.0f32, false);
    sum.is_nonneg()
}

/// Apply native step-8 `BaseClamp` (`HypsometricBridge.baseClamp`): lower the first knot's
/// elevation to `min(k0[0], face_min_elevation)`, leaving its volume and all subsequent knots
/// unchanged. An empty table stays empty.
pub fn apply_base_clamp(curve: &[[f32; 2]], face_min_elevation: f32) -> Vec<[f32; 2]> {
    let mut clamped = curve.to_vec();
    if let Some(first) = clamped.first_mut()
        && face_min_elevation.is_finite()
        && face_min_elevation < first[0]
    {
        first[0] = face_min_elevation;
    }
    clamped
}

/// Classify a cell's volume-elevation table as physical vs perimeter ghost.
pub fn classify_cell_table(is_physical: bool, curve: &[[f32; 2]]) -> CellTableClass {
    match (is_physical, curve.is_empty()) {
        (true, false) => CellTableClass::ActivePhysical,
        (false, true) => CellTableClass::PerimeterGhost,
        (true, true) => CellTableClass::ActiveInteriorEmpty,
        (false, false) => CellTableClass::UnexpectedGhostTable,
    }
}

/// Certify a single cell volume-elevation table against `Htab.Valid` and `Htab.StrictValid`.
pub fn certify_cell_curve(curve: &[[f32; 2]], surface_area: f32) -> CellCurveStatus {
    certify_cell_curve_indexed(0, curve, surface_area)
}

fn certify_cell_curve_indexed(
    cell: usize,
    curve: &[[f32; 2]],
    surface_area: f32,
) -> CellCurveStatus {
    let mut violations = Vec::new();
    let knot_count = curve.len();

    if curve.is_empty() {
        violations.push(HtabViolation::EmptyPhysicalCell { cell });
        return CellCurveStatus {
            valid: false,
            strict_valid: false,
            first_slope: 0.0,
            knot_count: 0,
            breakpoint_count: 0,
            non_convex_breakpoints: 0,
            worst_interior_slope_drop: 0.0,
            top_slope_excess: 0.0,
            violations,
        };
    }

    let mut all_finite = true;
    for (knot, &[z, v]) in curve.iter().enumerate() {
        if !z.is_finite() || !v.is_finite() {
            all_finite = false;
            violations.push(HtabViolation::NonFiniteKnot {
                cell,
                knot,
                elevation: z,
                volume: v,
            });
        }
    }

    let area_ok = surface_area.is_finite() && surface_area >= 0.0;
    if !area_ok {
        violations.push(HtabViolation::InvalidSurfaceArea { cell, surface_area });
    }

    if !all_finite {
        return CellCurveStatus {
            valid: false,
            strict_valid: false,
            first_slope: 0.0,
            knot_count,
            breakpoint_count: knot_count.saturating_sub(2),
            non_convex_breakpoints: 0,
            worst_interior_slope_drop: 0.0,
            top_slope_excess: 0.0,
            violations,
        };
    }

    // T9.N2: the first knot must start at zero volume.
    let v0_ok = curve[0][1] == 0.0;
    if !v0_ok {
        violations.push(HtabViolation::NonZeroFirstVolume {
            cell,
            volume: curve[0][1],
        });
    }

    // Single-row table: `slopesOK area 0 k0 []` is `0 <= area`, `firstSlope = area`.
    if knot_count == 1 {
        let valid = v0_ok && area_ok;
        let first_slope = if area_ok {
            f64::from(surface_area)
        } else {
            0.0
        };
        let strict_valid = valid && surface_area > 0.0;
        if valid && !strict_valid {
            violations.push(HtabViolation::ZeroFirstSlope { cell });
        }
        return CellCurveStatus {
            valid,
            strict_valid,
            first_slope,
            knot_count,
            breakpoint_count: 0,
            non_convex_breakpoints: 0,
            worst_interior_slope_drop: 0.0,
            top_slope_excess: 0.0,
            violations,
        };
    }

    // Check strictly increasing elevations and non-decreasing volume across every segment.
    let mut z_strict = true;
    let mut v_nondec = true;
    for seg in 0..knot_count - 1 {
        let [z0, v0] = curve[seg];
        let [z1, v1] = curve[seg + 1];
        if z0 >= z1 {
            z_strict = false;
            violations.push(HtabViolation::NonIncreasingElevation {
                cell,
                segment: seg,
                z0,
                z1,
            });
        }
        if v1 < v0 {
            v_nondec = false;
            violations.push(HtabViolation::DecreasingVolume {
                cell,
                segment: seg,
                v0,
                v1,
            });
        }
    }

    let first_slope = if curve[0][0] < curve[1][0] {
        (f64::from(curve[1][1]) - f64::from(curve[0][1]))
            / (f64::from(curve[1][0]) - f64::from(curve[0][0]))
    } else {
        0.0
    };

    if !z_strict {
        return CellCurveStatus {
            valid: false,
            strict_valid: false,
            first_slope,
            knot_count,
            breakpoint_count: knot_count.saturating_sub(2),
            non_convex_breakpoints: 0,
            worst_interior_slope_drop: 0.0,
            top_slope_excess: 0.0,
            violations,
        };
    }

    let scale = if surface_area.is_finite() && surface_area > 0.0 {
        f64::from(surface_area)
    } else {
        1.0
    };

    // Exact convexity check across all interior breakpoints (T9.N1).
    let breakpoint_count = knot_count - 2;
    let mut non_convex_breakpoints = 0usize;
    let mut worst_interior_slope_drop = 0.0f64;
    for j in 0..breakpoint_count {
        if !chord_slope_le_exact(curve[j], curve[j + 1], curve[j + 2]) {
            non_convex_breakpoints += 1;
            let prev_slope = (f64::from(curve[j + 1][1]) - f64::from(curve[j][1]))
                / (f64::from(curve[j + 1][0]) - f64::from(curve[j][0]));
            let next_slope = (f64::from(curve[j + 2][1]) - f64::from(curve[j + 1][1]))
                / (f64::from(curve[j + 2][0]) - f64::from(curve[j + 1][0]));
            let normalized_drop = ((prev_slope - next_slope) / scale).max(0.0);
            worst_interior_slope_drop = worst_interior_slope_drop.max(normalized_drop);
            violations.push(HtabViolation::NonConvexBreakpoint {
                cell,
                breakpoint: j + 1,
                prev_slope,
                next_slope,
                normalized_drop,
            });
        }
    }

    // Exact top-slope check against full cell surface area (T9.N3).
    let mut top_slope_ok = true;
    let mut top_slope_excess = 0.0f64;
    if area_ok {
        let last = knot_count - 1;
        if !chord_slope_le_area_exact(curve[last - 1], curve[last], surface_area) {
            top_slope_ok = false;
            let top_slope = (f64::from(curve[last][1]) - f64::from(curve[last - 1][1]))
                / (f64::from(curve[last][0]) - f64::from(curve[last - 1][0]));
            top_slope_excess = ((top_slope - f64::from(surface_area)) / scale).max(0.0);
            violations.push(HtabViolation::TopSlopeExceedsSurfaceArea {
                cell,
                top_slope,
                surface_area: f64::from(surface_area),
                normalized_excess: top_slope_excess,
            });
        }
    }

    let valid = v0_ok && area_ok && v_nondec && non_convex_breakpoints == 0 && top_slope_ok;
    // Exact check for `0 < firstSlopeQ`: given `z0 < z1`, `(v1 - v0)/(z1 - z0) > 0 <=> v1 > v0`.
    let first_slope_pos = curve[1][1] > curve[0][1];
    let strict_valid = valid && first_slope_pos;
    if valid && !strict_valid {
        violations.push(HtabViolation::ZeroFirstSlope { cell });
    }

    CellCurveStatus {
        valid,
        strict_valid,
        first_slope,
        knot_count,
        breakpoint_count,
        non_convex_breakpoints,
        worst_interior_slope_drop,
        top_slope_excess,
        violations,
    }
}

/// Certify every cell volume-elevation table of a 2D [`FlowArea`] against the Wave 2 `T9`
/// predicates (`CertifyModel` + `HypsometricBridge` + `BaseClamp`).
pub fn certify_htab_tables(area: &FlowArea) -> HtabCertificationReport {
    let mesh = &area.mesh;
    let total_cells = mesh.cells.len();
    let mut report = HtabCertificationReport {
        area_name: area.name.clone(),
        total_cells,
        physical_cells: mesh.physical_cell_count,
        perimeter_ghost_cells: 0,
        active_interior_empty_cells: 0,
        unexpected_ghost_table_cells: 0,
        single_row_cells: 0,
        total_knots: 0,
        total_breakpoints: 0,
        invalid_cells: 0,
        non_finite_knot_cells: 0,
        invalid_surface_area_cells: 0,
        nonzero_first_volume_cells: 0,
        non_increasing_elevation_cells: 0,
        decreasing_volume_cells: 0,
        non_convex_cells: 0,
        non_convex_breakpoints: 0,
        top_slope_exceeds_area_cells: 0,
        zero_first_slope_cells: 0,
        subinvert_positive_slope_cells: 0,
        invert_mismatch_cells: 0,
        invert_above_face_min_cells: 0,
        base_clamp_aligned_cells: 0,
        single_row_base_clamp_risk_cells: 0,
        min_first_slope_ratio: f64::INFINITY,
        max_first_slope_ratio: 0.0,
        worst_interior_slope_drop: 0.0,
        worst_top_slope_excess: 0.0,
        sample_violations: Vec::new(),
    };

    let push_sample = |samples: &mut Vec<HtabViolation>, v: HtabViolation| {
        if samples.len() < MAX_SAMPLE_VIOLATIONS {
            samples.push(v);
        }
    };

    for cell_idx in 0..total_cells {
        let curve = if cell_idx < area.tables.cell_volume.ranges.len() {
            area.tables.cell_volume.curve(cell_idx)
        } else {
            &[]
        };
        let is_physical = mesh.is_physical_cell(cell_idx);
        match classify_cell_table(is_physical, curve) {
            CellTableClass::PerimeterGhost => {
                report.perimeter_ghost_cells += 1;
                continue;
            }
            CellTableClass::ActiveInteriorEmpty => {
                report.active_interior_empty_cells += 1;
                report.invalid_cells += 1;
                push_sample(
                    &mut report.sample_violations,
                    HtabViolation::EmptyPhysicalCell { cell: cell_idx },
                );
                continue;
            }
            CellTableClass::UnexpectedGhostTable => {
                report.unexpected_ghost_table_cells += 1;
                report.invalid_cells += 1;
                push_sample(
                    &mut report.sample_violations,
                    HtabViolation::NonEmptyGhostCell {
                        cell: cell_idx,
                        knots: curve.len(),
                    },
                );
                continue;
            }
            CellTableClass::ActivePhysical => {}
        }

        let cell = &mesh.cells[cell_idx];
        let status = certify_cell_curve_indexed(cell_idx, curve, cell.surface_area);

        report.total_knots += status.knot_count;
        report.total_breakpoints += status.breakpoint_count;
        if status.knot_count == 1 {
            report.single_row_cells += 1;
        }
        if !status.valid {
            report.invalid_cells += 1;
        }
        report.non_convex_breakpoints += status.non_convex_breakpoints;
        report.worst_interior_slope_drop = report
            .worst_interior_slope_drop
            .max(status.worst_interior_slope_drop);
        report.worst_top_slope_excess = report.worst_top_slope_excess.max(status.top_slope_excess);

        let mut saw_non_finite = false;
        let mut saw_invalid_area = false;
        let mut saw_nonzero_v0 = false;
        let mut saw_z_not_strict = false;
        let mut saw_v_dec = false;
        let mut saw_non_convex = false;
        let mut saw_top_excess = false;
        let mut saw_zero_first_slope = false;

        for v in status.violations {
            match &v {
                HtabViolation::NonFiniteKnot { .. } => saw_non_finite = true,
                HtabViolation::InvalidSurfaceArea { .. } => saw_invalid_area = true,
                HtabViolation::NonZeroFirstVolume { .. } => saw_nonzero_v0 = true,
                HtabViolation::NonIncreasingElevation { .. } => saw_z_not_strict = true,
                HtabViolation::DecreasingVolume { .. } => saw_v_dec = true,
                HtabViolation::NonConvexBreakpoint { .. } => saw_non_convex = true,
                HtabViolation::TopSlopeExceedsSurfaceArea { .. } => saw_top_excess = true,
                HtabViolation::ZeroFirstSlope { .. } => saw_zero_first_slope = true,
                HtabViolation::EmptyPhysicalCell { .. }
                | HtabViolation::NonEmptyGhostCell { .. } => {}
            }
            push_sample(&mut report.sample_violations, v);
        }

        report.non_finite_knot_cells += usize::from(saw_non_finite);
        report.invalid_surface_area_cells += usize::from(saw_invalid_area);
        report.nonzero_first_volume_cells += usize::from(saw_nonzero_v0);
        report.non_increasing_elevation_cells += usize::from(saw_z_not_strict);
        report.decreasing_volume_cells += usize::from(saw_v_dec);
        report.non_convex_cells += usize::from(saw_non_convex);
        report.top_slope_exceeds_area_cells += usize::from(saw_top_excess);
        report.zero_first_slope_cells += usize::from(saw_zero_first_slope);

        if status.strict_valid {
            report.subinvert_positive_slope_cells += 1;
            if cell.surface_area > 0.0 {
                let ratio = status.first_slope / f64::from(cell.surface_area);
                report.min_first_slope_ratio = report.min_first_slope_ratio.min(ratio);
                report.max_first_slope_ratio = report.max_first_slope_ratio.max(ratio);
            }
        }

        // Invert consistency and native step-8 BaseClamp alignment against adjacent faces.
        let z0 = curve[0][0];
        if z0.is_finite() {
            if cell.minimum_elevation.is_finite() && z0 != cell.minimum_elevation {
                report.invert_mismatch_cells += 1;
            }
            let min_face_elev = mesh
                .cell_faces(cell_idx)
                .iter()
                .map(|entry| mesh.faces[entry.face].minimum_elevation)
                .filter(|z| z.is_finite())
                .reduce(f32::min);
            if let Some(zf) = min_face_elev {
                if z0 > zf {
                    report.invert_above_face_min_cells += 1;
                } else if z0 == zf {
                    report.base_clamp_aligned_cells += 1;
                    if status.knot_count == 1 {
                        report.single_row_base_clamp_risk_cells += 1;
                    }
                }
            }
        }
    }

    if !report.min_first_slope_ratio.is_finite() {
        report.min_first_slope_ratio = 0.0;
    }

    report
}

/// Certify every flow area in a loaded 2D [`Geometry`].
pub fn certify_geometry_htab_tables(geometry: &Geometry) -> Vec<HtabCertificationReport> {
    geometry.areas.iter().map(certify_htab_tables).collect()
}

/// Run load-time HTAB audit / strict enforcement according to explicit boolean flags.
///
/// When both `audit` and `strict` are `false`, returns `Ok(None)` immediately without scanning
/// the tables (zero overhead and zero behavioral change).
pub fn audit_or_enforce(
    area: &FlowArea,
    audit: bool,
    strict: bool,
) -> Result<Option<HtabCertificationReport>, String> {
    if !audit && !strict {
        return Ok(None);
    }
    let report = certify_htab_tables(area);
    if audit {
        eprintln!("{}", report.format_summary());
    }
    if strict && !report.is_strict_valid() {
        return Err(format!(
            "HTAB T9 strict certification failed for flow area {:?}: {}",
            area.name,
            report.format_summary()
        ));
    }
    Ok(Some(report))
}

/// Load-time hook reading `FAST_UNSTEADY_HTAB_AUDIT` and `FAST_UNSTEADY_HTAB_STRICT`.
pub fn audit_or_enforce_from_env(
    area: &FlowArea,
) -> Result<Option<HtabCertificationReport>, String> {
    let strict = env_flag("FAST_UNSTEADY_HTAB_STRICT")?;
    if strict && !crate::dw::strict_volume_from_env()? {
        return Err("FAST_UNSTEADY_HTAB_STRICT=1 requires FAST_UNSTEADY_STRICT_VOLUME=1".into());
    }
    audit_or_enforce(area, env_flag("FAST_UNSTEADY_HTAB_AUDIT")?, strict)
}

fn env_flag(name: &str) -> Result<bool, String> {
    match std::env::var(name).as_deref().map(str::trim) {
        Ok("1") => Ok(true),
        Ok("0" | "") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(format!("{name} must be 0 or 1")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::htab::{HydraulicTables, Tables, cell_storage};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};

    /// Construct a minimal single-cell + 4-perimeter-ghost-cell square mesh for unit tests.
    fn make_area(
        cell_curves: Vec<Vec<[f32; 2]>>,
        physical_cell_count: usize,
        surface_areas: &[f32],
        cell_min_elevs: &[f32],
        face_min_elev: f32,
    ) -> FlowArea {
        let cell = |center, minimum_elevation, surface_area, faces| Cell {
            center,
            minimum_elevation,
            surface_area,
            faces,
        };
        let total_cells = cell_curves.len();
        assert_eq!(total_cells, surface_areas.len());
        assert_eq!(total_cells, cell_min_elevs.len());

        let face_points = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let mut faces = Vec::new();
        let mut cell_faces = Vec::new();
        let mut cells = Vec::with_capacity(total_cells);

        // Give each physical cell one face connecting it to a ghost cell (if any exist) or to the
        // next physical cell so adjacent-face minimum elevation checks exercise real topology.
        if total_cells >= 2 {
            for i in 0..physical_cell_count {
                let partner = if i + 1 < total_cells {
                    i + 1
                } else {
                    total_cells - 1
                };
                if partner != i {
                    let fidx = faces.len();
                    faces.push(Face {
                        cells: [i, partner],
                        points: [0, 1],
                        unit_normal: [1.0, 0.0],
                        length: 10.0,
                        minimum_elevation: face_min_elev,
                    });
                    let start = cell_faces.len();
                    cell_faces.push(OrientedFace {
                        face: fidx,
                        orientation: 1,
                    });
                    cells.push(cell(
                        [i as f64 * 10.0, 5.0],
                        cell_min_elevs[i],
                        surface_areas[i],
                        start..cell_faces.len(),
                    ));
                } else {
                    cells.push(cell(
                        [i as f64 * 10.0, 5.0],
                        cell_min_elevs[i],
                        surface_areas[i],
                        0..0,
                    ));
                }
            }
            for g in physical_cell_count..total_cells {
                let start = cell_faces.len();
                for (fidx, face) in faces.iter().enumerate() {
                    if face.cells[1] == g {
                        cell_faces.push(OrientedFace {
                            face: fidx,
                            orientation: -1,
                        });
                    }
                }
                cells.push(cell(
                    [g as f64 * 10.0, 5.0],
                    cell_min_elevs[g],
                    surface_areas[g],
                    start..cell_faces.len(),
                ));
            }
        } else {
            cells.push(cell([5.0, 5.0], cell_min_elevs[0], surface_areas[0], 0..0));
        }

        let mut ranges = Vec::with_capacity(total_cells);
        let mut values = Vec::new();
        for curve in cell_curves {
            let start = values.len();
            values.extend_from_slice(&curve);
            ranges.push(start..values.len());
        }

        let mut face_ranges = Vec::with_capacity(faces.len());
        let mut face_values = Vec::new();
        for _ in 0..faces.len() {
            let start = face_values.len();
            face_values.push([face_min_elev, 0.0, 0.0, 0.03]);
            face_values.push([face_min_elev + 10.0, 100.0, 30.0, 0.03]);
            face_ranges.push(start..face_values.len());
        }

        FlowArea::new(
            "TestArea".to_owned(),
            Mesh::with_edge_vectors(cells, faces, face_points, physical_cell_count, cell_faces),
            HydraulicTables {
                cell_volume: std::sync::Arc::new(Tables::from_owned(ranges, values)),
                face_memo: crate::htab::FaceMemo::new(face_ranges.len()),
                face_area: std::sync::Arc::new(Tables::from_owned(face_ranges, face_values)),
            },
        )
    }

    #[test]
    fn exact_dyadic_handles_extremes_and_equal_slopes_without_rounding() {
        // Collinear slopes with non-power-of-two spacing where f64 division can round.
        assert!(chord_slope_le_exact([0.0, 0.0], [3.0, 1.0], [6.0, 2.0]));
        assert!(chord_slope_le_exact([0.0, 0.0], [3.0, 1.0], [9.0, 3.0]));
        // Tiny subnormal perturbation below exact equality must be rejected.
        let slightly_less = f32::from_bits(3.0f32.to_bits() - 1);
        assert!(!chord_slope_le_exact(
            [0.0, 0.0],
            [3.0, 1.0],
            [9.0, slightly_less]
        ));
        // Tiny subnormal values and f32::MAX must never overflow the 640-bit accumulator.
        let tiny = f32::from_bits(1);
        let tiny2 = f32::from_bits(2);
        let tiny3 = f32::from_bits(3);
        assert!(chord_slope_le_exact(
            [0.0, 0.0],
            [tiny, tiny],
            [tiny2, tiny2]
        ));
        assert!(!chord_slope_le_exact(
            [0.0, 0.0],
            [tiny, tiny2],
            [tiny2, tiny3]
        ));
        assert!(chord_slope_le_area_exact(
            [0.0, 0.0],
            [1.0, f32::MAX],
            f32::MAX
        ));
        assert!(chord_slope_le_area_exact(
            [0.0, 0.0],
            [f32::MAX, f32::MAX],
            1.0
        ));
    }

    #[test]
    fn certifies_valid_convex_hypsometric_table_and_perimeter_ghosts() {
        // Trapezoid hypsometric table built from cumulative areas C = [25, 100, 400, 1000]
        // with bin width Δ = 1.0: V = [0, 62.5, 312.5, 1012.5], area = 1000.0.
        let convex = vec![[10.0, 0.0], [11.0, 62.5], [12.0, 312.5], [13.0, 1012.5]];
        // Unit table from T9.10 (`unit_table_model`): [(0, 0), (1, 1)], area 1.0.
        let unit = vec![[0.0, 0.0], [1.0, 1.0]];
        // Perimeter ghost cell has an empty curve.
        let ghost: Vec<[f32; 2]> = vec![];

        let area = make_area(
            vec![convex, unit, ghost],
            2,
            &[1000.0, 1.0, 0.0],
            &[10.0, 0.0, 0.0],
            10.0,
        );
        let report = certify_htab_tables(&area);
        assert!(report.is_valid());
        assert!(report.is_strict_valid());
        assert_eq!(report.physical_cells, 2);
        assert_eq!(report.perimeter_ghost_cells, 1);
        assert_eq!(report.active_interior_empty_cells, 0);
        assert_eq!(report.unexpected_ghost_table_cells, 0);
        assert_eq!(report.total_knots, 6);
        assert_eq!(report.total_breakpoints, 2);
        assert_eq!(report.subinvert_positive_slope_cells, 2);
        assert!((report.min_first_slope_ratio - 0.0625).abs() < 1e-12);
        assert!((report.max_first_slope_ratio - 1.0).abs() < 1e-12);
        assert!(report.sample_violations.is_empty());
        assert!(report.format_summary().contains("status=STRICT_OK"));
    }

    #[test]
    fn classifies_empty_physical_and_nonempty_ghost_as_violations() {
        let area = make_area(
            vec![
                vec![],                       // physical cell 0: empty -> violation
                vec![[0.0, 0.0], [1.0, 1.0]], // ghost cell 1: non-empty -> violation
                vec![],                       // ghost cell 2: empty -> clean PerimeterGhost
            ],
            1,
            &[100.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            0.0,
        );
        let report = certify_htab_tables(&area);
        assert!(!report.is_valid());
        assert!(!report.is_strict_valid());
        assert_eq!(report.active_interior_empty_cells, 1);
        assert_eq!(report.unexpected_ghost_table_cells, 1);
        assert_eq!(report.perimeter_ghost_cells, 1);
        assert_eq!(report.invalid_cells, 2);
        assert!(matches!(
            report.sample_violations[0],
            HtabViolation::EmptyPhysicalCell { cell: 0 }
        ));
        assert!(matches!(
            report.sample_violations[1],
            HtabViolation::NonEmptyGhostCell { cell: 1, knots: 2 }
        ));
    }

    #[test]
    fn rejects_t9_negative_witnesses_concave_nonzero_v0_top_slope_and_negative_slope() {
        // T9.N1 (`concave_table_rejected`): [(0, 0), (1, 2), (2, 3)], area 1.
        let concave = certify_cell_curve(&[[0.0, 0.0], [1.0, 2.0], [2.0, 3.0]], 1.0);
        assert!(!concave.valid);
        assert!(!concave.strict_valid);
        assert_eq!(concave.non_convex_breakpoints, 1);
        assert!(
            concave
                .violations
                .iter()
                .any(|v| matches!(v, HtabViolation::NonConvexBreakpoint { breakpoint: 1, .. }))
        );

        // T9.N2 (`nonzero_first_volume_rejected`): [(0, 1), (1, 2)], area 1.
        let nonzero_v0 = certify_cell_curve(&[[0.0, 1.0], [1.0, 2.0]], 1.0);
        assert!(!nonzero_v0.valid);
        assert!(nonzero_v0.violations.iter().any(|v| matches!(
            v,
            HtabViolation::NonZeroFirstVolume { volume, .. } if *volume == 1.0
        )));

        // T9.N3 (`top_slope_rejected`): [(0, 0), (1, 2)], area 1.
        let top_excess = certify_cell_curve(&[[0.0, 0.0], [1.0, 2.0]], 1.0);
        assert!(!top_excess.valid);
        assert!(top_excess.top_slope_excess > 0.99);
        assert!(
            top_excess
                .violations
                .iter()
                .any(|v| matches!(v, HtabViolation::TopSlopeExceedsSurfaceArea { .. }))
        );

        // Negative slope (decreasing volume).
        let neg_slope = certify_cell_curve(&[[0.0, 0.0], [1.0, 5.0], [2.0, 4.0]], 10.0);
        assert!(!neg_slope.valid);
        assert!(
            neg_slope
                .violations
                .iter()
                .any(|v| matches!(v, HtabViolation::DecreasingVolume { segment: 1, .. }))
        );

        // Non-increasing elevation knots.
        let flat_z = certify_cell_curve(&[[0.0, 0.0], [1.0, 1.0], [1.0, 2.0]], 10.0);
        assert!(!flat_z.valid);
        assert!(
            flat_z
                .violations
                .iter()
                .any(|v| matches!(v, HtabViolation::NonIncreasingElevation { segment: 1, .. }))
        );

        // Non-finite knot.
        let nan_knot = certify_cell_curve(&[[0.0, 0.0], [f32::NAN, 1.0]], 10.0);
        assert!(!nan_knot.valid);
        assert!(
            nan_knot
                .violations
                .iter()
                .any(|v| matches!(v, HtabViolation::NonFiniteKnot { knot: 1, .. }))
        );
    }

    #[test]
    fn distinguishes_valid_from_strict_valid_on_subinvert_slope() {
        // Zero first slope: passes Htab.Valid (convex, monotone, v0 = 0) but fails StrictValid.
        let zero_first = vec![[10.0, 0.0], [11.0, 0.0], [12.0, 500.0]];
        let status = certify_cell_curve(&zero_first, 1000.0);
        assert!(status.valid);
        assert!(!status.strict_valid);
        assert_eq!(status.first_slope, 0.0);
        assert_eq!(cell_storage(&zero_first, 1000.0, 9.5), (0.0, 0.0));

        // Strictly valid table: positive first slope persists below invert (find-htab-subinvert-slope).
        let pos_first = vec![[10.0, 0.0], [11.0, 250.0], [12.0, 1000.0]];
        let pos_status = certify_cell_curve(&pos_first, 1000.0);
        assert!(pos_status.valid);
        assert!(pos_status.strict_valid);
        assert_eq!(pos_status.first_slope, 250.0);
        assert_eq!(cell_storage(&pos_first, 1000.0, 9.5), (0.0, 250.0));

        let area = make_area(
            vec![zero_first, pos_first, vec![]],
            2,
            &[1000.0, 1000.0, 0.0],
            &[10.0, 10.0, 0.0],
            10.0,
        );
        let report = certify_htab_tables(&area);
        assert!(report.is_valid());
        assert!(!report.is_strict_valid());
        assert_eq!(report.zero_first_slope_cells, 1);
        assert_eq!(report.subinvert_positive_slope_cells, 1);
        assert!(report.format_summary().contains("status=VALID_NON_STRICT"));
    }

    #[test]
    fn t9_base_clamp_preserves_validity_and_flags_one_row_excess_caveat() {
        // H.11 (`baseClamp_valid`) + H.11b (`baseClamp_ge`) + H.11N (`baseClamp_breaks_shift`):
        // Lean witness: rows [(0, 0), (1, 0.51)], area 1.01, base-clamped to zf = -10.
        let original = vec![[0.0f32, 0.0], [1.0, 0.51]];
        let area_val = 1.01f32;
        assert!(certify_cell_curve(&original, area_val).strict_valid);

        let clamped = apply_base_clamp(&original, -10.0);
        assert_eq!(clamped[0], [-10.0, 0.0]);
        assert_eq!(clamped[1], [1.0, 0.51]);

        let clamped_status = certify_cell_curve(&clamped, area_val);
        assert!(clamped_status.valid);
        assert!(clamped_status.strict_valid);
        assert!(clamped_status.first_slope < 0.51);

        // H.11b: clamped volume >= original volume everywhere, and equal from k1[0] upward.
        for &z in &[-15.0, -10.0, -5.0, 0.0, 0.5, 1.0, 2.5] {
            let v_orig = cell_storage(&original, f64::from(area_val), z).0;
            let v_clamp = cell_storage(&clamped, f64::from(area_val), z).0;
            assert!(v_clamp >= v_orig, "H.11b failed at z={z}");
            if z >= 1.0 {
                assert!((v_clamp - v_orig).abs() < 1e-12, "LH.k failed at z={z}");
            }
        }
        // H.11N check at z = 0: clamped volume is 10 * (0.51 / 11) ≈ 0.4636 > 0.02.
        let v_at_zero = cell_storage(&clamped, f64::from(area_val), 0.0).0;
        assert!((v_at_zero - 5.1 / 11.0).abs() < 1e-6);

        // H.11N2 (`baseClamp_one_row_excess`): flat one-row table clamped to -10 gives vol = 10 at z = 0.
        let flat = vec![[0.0f32, 0.0]];
        let flat_clamped = apply_base_clamp(&flat, -10.0);
        assert!(certify_cell_curve(&flat_clamped, 1.0).strict_valid);
        assert_eq!(cell_storage(&flat_clamped, 1.0, 0.0), (10.0, 1.0));

        // Verify FlowArea-level BaseClamp diagnostics:
        // cell 0: one-row base-clamped at face_min (-10.0) -> base_clamp_aligned + single_row_base_clamp_risk
        // cell 1: invert (0.0) > face_min (-10.0) and mismatches minimum_elevation (-5.0)
        let flow = make_area(
            vec![flat_clamped, original, vec![]],
            2,
            &[1.0, area_val, 0.0],
            &[-10.0, -5.0, 0.0],
            -10.0,
        );
        let report = certify_htab_tables(&flow);
        assert!(report.is_strict_valid());
        assert_eq!(report.single_row_cells, 1);
        assert_eq!(report.base_clamp_aligned_cells, 1);
        assert_eq!(report.single_row_base_clamp_risk_cells, 1);
        assert_eq!(report.invert_above_face_min_cells, 1);
        assert_eq!(report.invert_mismatch_cells, 1);
    }

    #[test]
    fn audit_or_enforce_is_noop_when_unset_and_enforces_strict_mode() {
        let invalid_area = make_area(
            vec![vec![[0.0, 0.0], [1.0, 2.0], [2.0, 3.0]], vec![]],
            1,
            &[1.0, 0.0],
            &[0.0, 0.0],
            0.0,
        );

        // Off by default: zero scan, zero error.
        assert_eq!(audit_or_enforce(&invalid_area, false, false).unwrap(), None);

        // Audit-only: returns report without failing.
        let audit_report = audit_or_enforce(&invalid_area, true, false)
            .unwrap()
            .expect("audit report");
        assert!(!audit_report.is_valid());
        assert_eq!(audit_report.non_convex_cells, 1);

        // Strict mode: fails fast with descriptive message.
        let err = audit_or_enforce(&invalid_area, false, true).unwrap_err();
        assert!(err.contains("HTAB T9 strict certification failed"));
        assert!(err.contains("status=INVALID"));

        // Strictly valid area passes strict mode.
        let valid_area = make_area(
            vec![vec![[0.0, 0.0], [1.0, 0.5], [2.0, 1.5]], vec![]],
            1,
            &[1.0, 0.0],
            &[0.0, 0.0],
            0.0,
        );
        let ok_report = audit_or_enforce(&valid_area, false, true)
            .unwrap()
            .expect("strict report");
        assert!(ok_report.is_strict_valid());
    }
}
