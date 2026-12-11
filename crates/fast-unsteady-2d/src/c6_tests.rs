//! Exact `C6` catastrophic-cancellation kill-tests and `LegacyParity` invariance regressions.

use crate::FloatingPointMode;
use crate::boundary::{BoundaryFace, BoundaryKind, BoundaryLine};
#[cfg(feature = "faer")]
use crate::dw::{DiffusionWave, FaceTerm, PreparedFaces, StepControls, faer_solver};
use crate::dw::{FacePressure, pressure_product_with_mode};
use crate::dw_gradient::{FaceGradient, determinant_2x2};
use crate::forcing::{FaceForcing, bed_limited_face_stage_with_mode, distribute_flow_with_mode};
use crate::geometry::FlowArea;
use crate::htab::{
    FaceMemo, HydraulicTables, Tables, face_hydraulics_with_mode, face_section_with_mode,
};
use crate::mesh::{Cell, Face, Mesh, OrientedFace};
use crate::soa::FlowAreaSoa;
use crate::swe_elm::pressure::{
    ActivePressure, FixedContinuityRow, manning_friction_loss, manning_gamma,
    native_pressure_product_with_mode, radius_four_thirds,
};
use fast_unsteady_linalg::{CsrMatrix, CsrPattern};
use std::sync::Mutex;

/// Serialize tests that temporarily mutate `FAST_UNSTEADY_2D_FP_MODE`.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Standard IEEE-754 binary64 ULP spacing `2^(floor(log2(|x|)) - 52)` for normal `x != 0`.
fn ulp_f64(x: f64) -> f64 {
    let abs = x.abs();
    assert!(abs.is_normal(), "expected normal nonzero f64, got {x}");
    let exp = ((abs.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    f64::from_bits(((exp - 52 + 1023) as u64) << 52)
}

/// Exact error-free transformation: `a + b = s + e` with `s = fl(a + b)`.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Exact error-free transformation using FMA: `a * b = p + e` with `p = fl(a * b)`.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Minimal 106-bit double-double oracle for exact ULP measurements against decoded `f64` inputs.
#[derive(Clone, Copy, Debug)]
struct Dd(f64, f64);

impl Dd {
    fn from_f64(x: f64) -> Self {
        Self(x, 0.0)
    }

    fn add(self, rhs: Self) -> Self {
        let (s1, s2) = two_sum(self.0, rhs.0);
        let (t1, t2) = two_sum(self.1, rhs.1);
        let (s1, s2) = two_sum(s1, s2 + t1);
        let (hi, lo) = two_sum(s1, s2 + t2);
        Self(hi, lo)
    }

    fn sub(self, rhs: Self) -> Self {
        self.add(Self(-rhs.0, -rhs.1))
    }

    fn mul(self, rhs: Self) -> Self {
        let (p1, p2) = two_prod(self.0, rhs.0);
        let p2 = p2 + self.0 * rhs.1 + self.1 * rhs.0;
        let (hi, lo) = two_sum(p1, p2);
        Self(hi, lo)
    }

    fn div(self, rhs: Self) -> Self {
        let q1 = self.0 / rhs.0;
        let r = self.sub(rhs.mul(Self::from_f64(q1)));
        let q2 = r.0 / rhs.0;
        let r = r.sub(rhs.mul(Self::from_f64(q2)));
        let q3 = r.0 / rhs.0;
        let (hi, lo) = two_sum(q1, q2);
        let (hi, lo) = two_sum(hi, lo + q3);
        Self(hi, lo)
    }

    fn ulp_error(self, got: f64) -> f64 {
        let diff = Self::from_f64(got).sub(self);
        (diff.0 + diff.1).abs() / ulp_f64(self.0)
    }

    fn rel_error(self, got: f64) -> f64 {
        let diff = Self::from_f64(got).sub(self);
        (diff.0 + diff.1).abs() / (self.0 + self.1).abs()
    }
}

/// Build the 6-neighbor star Laplacian around cell 0 from the C6 audit (`C6-DW-MATVEC`).
fn build_six_neighbor_star() -> (CsrMatrix, Vec<f64>, [f64; 6]) {
    // Non-dyadic hydraulic conductances matching typical 2D mesh face weights.
    let weights = [137.3, 241.7, 89.1, 312.9, 175.4, 204.8];
    let n = 7;
    let mut row_ptr = vec![0];
    let mut col_idx = Vec::new();
    let mut values = Vec::new();

    // Row 0: diagonal + 6 upper-triangle neighbors 1..=6.
    col_idx.push(0);
    let diag0: f64 = weights.iter().sum();
    values.push(diag0);
    for (j, &w) in weights.iter().enumerate() {
        col_idx.push(j + 1);
        values.push(-w);
    }
    row_ptr.push(col_idx.len());

    // Rows 1..=6: only their diagonal entry in upper-triangular CSR.
    for (j, &w) in weights.iter().enumerate() {
        col_idx.push(j + 1);
        values.push(w);
        row_ptr.push(col_idx.len());
    }

    let mut diagonal = vec![0.0; n];
    diagonal[0] = diag0;
    for (j, &w) in weights.iter().enumerate() {
        diagonal[j + 1] = w;
    }

    let matrix = CsrMatrix {
        pattern: CsrPattern {
            n,
            row_ptr,
            col_idx,
        },
        values,
    };
    (matrix, diagonal, weights)
}

#[test]
fn c6_kill_1_dw_and_swe_lake_at_rest_exact_zero() {
    let (matrix, diagonal, _) = build_six_neighbor_star();
    let z0 = 5000.73_f64;
    let stage = vec![z0; 7];

    // 1. DW pressure_product
    let mut out_legacy = vec![0.0; 7];
    let mut out_wb = vec![0.0; 7];
    pressure_product_with_mode(
        &matrix,
        &diagonal,
        &stage,
        &mut out_legacy,
        FloatingPointMode::LegacyParity,
    );
    pressure_product_with_mode(
        &matrix,
        &diagonal,
        &stage,
        &mut out_wb,
        FloatingPointMode::WellBalanced,
    );

    assert!(
        out_legacy[0].abs() > 1e-11,
        "expected LegacyParity lake-at-rest leak at Z0={z0}, got {:.3e}",
        out_legacy[0]
    );
    for (i, &val) in out_wb.iter().enumerate() {
        assert_eq!(
            val, 0.0,
            "WellBalanced DW pressure_product leaked {val:.3e} at cell {i}"
        );
    }

    // 2. SWE-ELM native_pressure_product
    let rows: Vec<FixedContinuityRow> = stage
        .iter()
        .map(|&s| FixedContinuityRow {
            stage: s,
            storage: 0.0,
            storage_derivative: 1.0,
            target: 0.0,
        })
        .collect();
    let mut swe_legacy = vec![0.0; 7];
    let mut swe_wb = vec![0.0; 7];
    native_pressure_product_with_mode(
        &matrix.pattern,
        &matrix.values,
        &rows,
        &mut swe_legacy,
        FloatingPointMode::LegacyParity,
    );
    native_pressure_product_with_mode(
        &matrix.pattern,
        &matrix.values,
        &rows,
        &mut swe_wb,
        FloatingPointMode::WellBalanced,
    );

    assert!(
        swe_legacy[0].abs() > 1e-11,
        "expected LegacyParity SWE lake-at-rest leak at Z0={z0}, got {:.3e}",
        swe_legacy[0]
    );
    for (i, &val) in swe_wb.iter().enumerate() {
        assert_eq!(
            val, 0.0,
            "WellBalanced SWE native_pressure_product leaked {val:.3e} at cell {i}"
        );
    }
    eprintln!(
        "[C6-1 lake-at-rest Z0={z0}] DW legacy leak = {:.3e} ft^3 -> WB = {:.3e}; \
         SWE legacy leak = {:.3e} ft^3 -> WB = {:.3e}",
        out_legacy[0].abs(),
        out_wb[0].abs(),
        swe_legacy[0].abs(),
        swe_wb[0].abs(),
    );
}

#[test]
fn c6_kill_2_dw_and_swe_perturbed_flat_pool_1e_12() {
    let (matrix, diagonal, weights) = build_six_neighbor_star();
    let z0 = 5000.73_f64;
    let dz = 1e-12_f64;
    // Asymmetric perturbations around Z0 so net flux is O(w * dz).
    let offsets = [0.0, 1.0, -2.0, 3.0, -1.0, 2.0, -4.0];
    let stage: Vec<f64> = offsets.iter().map(|&k| z0 + k * dz).collect();

    // Exact 106-bit oracle for row 0: sum_j w_j * (z_0 - z_j).
    let mut exact = Dd::from_f64(0.0);
    for (j, &w) in weights.iter().enumerate() {
        let diff = Dd::from_f64(stage[0]).sub(Dd::from_f64(stage[j + 1]));
        exact = exact.add(Dd::from_f64(w).mul(diff));
    }

    let mut out_legacy = vec![0.0; 7];
    let mut out_wb = vec![0.0; 7];
    pressure_product_with_mode(
        &matrix,
        &diagonal,
        &stage,
        &mut out_legacy,
        FloatingPointMode::LegacyParity,
    );
    pressure_product_with_mode(
        &matrix,
        &diagonal,
        &stage,
        &mut out_wb,
        FloatingPointMode::WellBalanced,
    );

    let legacy_ulps = exact.ulp_error(out_legacy[0]);
    let wb_ulps = exact.ulp_error(out_wb[0]);
    let wb_rel = exact.rel_error(out_wb[0]);
    assert!(
        legacy_ulps > 1e12,
        "expected LegacyParity cancellation cliff (> 1e12 ULP), got {legacy_ulps:.3e} ULP"
    );
    assert!(
        wb_ulps <= 2.0 && wb_rel <= 1e-14,
        "WellBalanced DW perturbed pool error too high: {wb_ulps:.3} ULP, rel={wb_rel:.3e}"
    );

    // Verify SWE-ELM native_pressure_product matches the same accuracy bound.
    let rows: Vec<FixedContinuityRow> = stage
        .iter()
        .map(|&s| FixedContinuityRow {
            stage: s,
            storage: 0.0,
            storage_derivative: 1.0,
            target: 0.0,
        })
        .collect();
    let mut swe_legacy = vec![0.0; 7];
    let mut swe_wb = vec![0.0; 7];
    native_pressure_product_with_mode(
        &matrix.pattern,
        &matrix.values,
        &rows,
        &mut swe_legacy,
        FloatingPointMode::LegacyParity,
    );
    native_pressure_product_with_mode(
        &matrix.pattern,
        &matrix.values,
        &rows,
        &mut swe_wb,
        FloatingPointMode::WellBalanced,
    );
    let swe_legacy_ulps = exact.ulp_error(swe_legacy[0]);
    let swe_wb_ulps = exact.ulp_error(swe_wb[0]);
    let swe_wb_rel = exact.rel_error(swe_wb[0]);
    assert!(swe_legacy_ulps > 1e12);
    assert!(
        swe_wb_ulps <= 2.0 && swe_wb_rel <= 1e-14,
        "WellBalanced SWE perturbed pool error too high: {swe_wb_ulps:.3} ULP, rel={swe_wb_rel:.3e}"
    );
    eprintln!(
        "[C6-2 perturbed pool dz=1e-12] DW legacy={legacy_ulps:.2e} ULP -> WB={wb_ulps:.3} ULP (rel={wb_rel:.2e}); \
         SWE legacy={swe_legacy_ulps:.2e} ULP -> WB={swe_wb_ulps:.3} ULP (rel={swe_wb_rel:.2e})"
    );
}

#[test]
fn c6_kill_3_face_pressure_cut_discharge() {
    let z0 = 1000.0_f64;
    let dz = 1e-12_f64;
    let stage_a = z0 + dz;
    let stage_b = z0;
    let dx = 30.0_f64;
    let inv_dx = 1.0 / dx;
    let factor = 42.5_f64;

    let fp = FacePressure {
        factor,
        inverse_distance: inv_dx,
    };
    let legacy = fp.cut_discharge_with_mode(stage_a, stage_b, FloatingPointMode::LegacyParity);
    let wb = fp.cut_discharge_with_mode(stage_a, stage_b, FloatingPointMode::WellBalanced);

    // Exact 106-bit oracle for factor * (stage_a - stage_b) * inv_dx.
    let exact = Dd::from_f64(factor)
        .mul(Dd::from_f64(stage_a).sub(Dd::from_f64(stage_b)))
        .mul(Dd::from_f64(inv_dx));
    let legacy_ulps = exact.ulp_error(legacy);
    let wb_ulps = exact.ulp_error(wb);

    assert!(
        legacy_ulps > 1e12,
        "expected LegacyParity cut_discharge cancellation (> 1e12 ULP), got {legacy_ulps:.3e} ULP"
    );
    assert!(
        wb_ulps <= 2.0,
        "WellBalanced cut_discharge error {wb_ulps:.3} ULP > 2.0"
    );
    assert_eq!(
        fp.cut_discharge_with_mode(z0, z0, FloatingPointMode::WellBalanced),
        0.0
    );
    eprintln!(
        "[C6-3 cut_discharge Z0=1000 dz=1e-12 dx=30] legacy={legacy_ulps:.2e} ULP -> WB={wb_ulps:.3} ULP"
    );
}

#[test]
fn c6_kill_4_htab_face_section_non_dyadic_bed_threshold() {
    // Non-dyadic f32 knots [100.1, 0.0] to [100.4, 18.7] matching audit Section 3.3.
    let curve: [[f32; 4]; 2] = [
        [100.1_f32, 0.0_f32, 0.0_f32, 0.035_f32],
        [100.4_f32, 18.7_f32, 62.3_f32, 0.035_f32],
    ];
    let z_low = f64::from(curve[0][0]);
    let z_high = f64::from(curve[1][0]);
    let a_high = f64::from(curve[1][1]);
    let eps = 1e-12_f64;
    let elevation = z_low + eps;

    let legacy =
        face_hydraulics_with_mode(&curve, 50.0, elevation, FloatingPointMode::LegacyParity);
    let wb = face_hydraulics_with_mode(&curve, 50.0, elevation, FloatingPointMode::WellBalanced);

    // Exact 106-bit oracle: a_low + (a_high - a_low) * (elevation - z_low) / (z_high - z_low).
    let exact_t = Dd::from_f64(elevation)
        .sub(Dd::from_f64(z_low))
        .div(Dd::from_f64(z_high).sub(Dd::from_f64(z_low)));
    let exact_area = Dd::from_f64(a_high).mul(exact_t);

    let legacy_ulps = exact_area.ulp_error(legacy.area);
    let wb_ulps = exact_area.ulp_error(wb.area);
    assert!(
        legacy_ulps > 1e9,
        "expected LegacyParity HTAB cancellation (> 1e9 ULP), got {legacy_ulps:.3e} ULP"
    );
    assert!(
        wb_ulps <= 2.0,
        "WellBalanced HTAB face_section error {wb_ulps:.3} ULP > 2.0"
    );

    // Verify SoA face_section_with_mode matches AoS bit-for-bit in both modes.
    let (area, _, _) = synthetic_flat_area(2, 2, 50.0, 100.1_f32, &curve);
    let mut soa = FlowAreaSoa::from_flow_area(&area).unwrap();
    for mode in [
        FloatingPointMode::LegacyParity,
        FloatingPointMode::WellBalanced,
    ] {
        let (aos_h, aos_r) = face_section_with_mode(&curve, 50.0, elevation, 1.0, mode);
        let (soa_h, soa_r) = soa
            .tables
            .face_section_with_mode(0, 50.0, elevation, 1.0, mode);
        let (hint_h, hint_r) = soa
            .tables
            .face_section_hinted_with_mode(0, 50.0, elevation, 1.0, mode);
        assert_eq!(aos_h.area.to_bits(), soa_h.area.to_bits());
        assert_eq!(aos_h.perimeter.to_bits(), soa_h.perimeter.to_bits());
        assert_eq!(aos_h.manning_n.to_bits(), soa_h.manning_n.to_bits());
        assert_eq!(aos_r.to_bits(), soa_r.to_bits());
        assert_eq!(aos_h.area.to_bits(), hint_h.area.to_bits());
        assert_eq!(aos_r.to_bits(), hint_r.to_bits());
    }
    eprintln!(
        "[C6-4 htab::face_section eps=1e-12] legacy={legacy_ulps:.2e} ULP -> WB={wb_ulps:.3} ULP"
    );
}

#[test]
fn c6_kill_5_bed_limited_face_stage_and_distribute_flow_exponent() {
    // Part A: bed_limited_face_stage (base_depth = 1.3, transition = 3.0, eps = 1e-12).
    // Place face_invert = 0.0 with invert = [-1.3, -2.8] so base = 0.0, base_depth = 1.3,
    // depth = 1.3 + 1e-12, and bed_limited_face_stage_with_mode returns the increment directly
    // without re-adding a nonzero datum that would mask the C6 cancellation cliff.
    let invert = [-1.3_f64, -2.8_f64];
    let face_invert = 0.0_f64;
    let base_depth = 1.3_f64;
    let transition = 3.0_f64;
    let eps = 1e-12_f64;
    let depth = base_depth + eps;
    let stage = [eps, -1.0_f64];

    let legacy_stage = bed_limited_face_stage_with_mode(
        stage,
        invert,
        face_invert,
        FloatingPointMode::LegacyParity,
    );
    let wb_stage = bed_limited_face_stage_with_mode(
        stage,
        invert,
        face_invert,
        FloatingPointMode::WellBalanced,
    );

    // Exact increment: (depth - base_depth) * (depth + base_depth) / transition.
    let exact_inc = Dd::from_f64(depth)
        .sub(Dd::from_f64(base_depth))
        .mul(Dd::from_f64(depth).add(Dd::from_f64(base_depth)))
        .div(Dd::from_f64(transition));
    let legacy_ulps = exact_inc.ulp_error(legacy_stage);
    let wb_ulps = exact_inc.ulp_error(wb_stage);
    assert!(
        legacy_ulps > 1e10,
        "expected LegacyParity bed-step cancellation (> 1e10 ULP), got {legacy_ulps:.3e}"
    );
    assert!(
        wb_ulps <= 2.5,
        "WellBalanced bed_limited_face_stage error {wb_ulps:.3} ULP > 2.5"
    );

    // Part B: distribute_flow f64 2/3 exponent vs legacy f32 2/3 exponent bias.
    // Build a 2-face boundary line with starkly different hydraulic radii (R1 = 10 ft, R2 = 1 ft)
    // so the f32 vs f64 exponent difference visibly shifts the discharge split between faces!
    let r1 = 10.0_f64;
    let pow_legacy = r1.powf(f64::from(2.0_f32 / 3.0_f32));
    let pow_wb = r1.powf(2.0_f64 / 3.0_f64);
    // Exact 10^(2/3) = (100)^(1/3) = 4.64158883361277889241...
    let exact_r23 = Dd(4.641_588_833_612_779_f64, -2.517_849_972_795_828e-16_f64);
    let legacy_exp_ulps = exact_r23.ulp_error(pow_legacy);
    let wb_exp_ulps = exact_r23.ulp_error(pow_wb);
    assert!(
        legacy_exp_ulps > 1e8,
        "expected f32 2/3 exponent bias > 1e8 ULP, got {legacy_exp_ulps:.3e}"
    );
    assert!(
        wb_exp_ulps <= 2.0,
        "expected f64 2/3 exponent <= 2.0 ULP, got {wb_exp_ulps:.3}"
    );

    // Exercise distribute_flow_with_mode end-to-end on a 2-face boundary line.
    let (mut area, west_faces, _) = synthetic_flat_area(
        2,
        2,
        50.0,
        100.0_f32,
        &[[100.0_f32, 0.0, 0.0, 0.03], [110.0_f32, 500.0, 50.0, 0.03]],
    );
    // Give west face 1 a narrower perimeter so R1 = 10 ft and R2 = 1 ft at stage 110.
    let face0 = west_faces[0];
    let face1 = west_faces[1];
    let mut face_ranges = vec![0..0; area.mesh.faces.len()];
    let mut face_values = Vec::new();
    for (fi, slot) in face_ranges.iter_mut().enumerate() {
        let start = face_values.len();
        if fi == face0 {
            // R = 500 / 50 = 10.0 ft at z = 110
            face_values.push([100.0_f32, 0.0, 0.0, 0.03]);
            face_values.push([110.0_f32, 500.0, 50.0, 0.03]);
        } else if fi == face1 {
            // R = 500 / 500 = 1.0 ft at z = 110
            face_values.push([100.0_f32, 0.0, 0.0, 0.03]);
            face_values.push([110.0_f32, 500.0, 500.0, 0.03]);
        }
        *slot = start..face_values.len();
    }
    area.tables.face_area = Tables {
        ranges: face_ranges,
        values: face_values,
    };
    let line = BoundaryLine {
        name: "Inflow".into(),
        faces: vec![
            BoundaryFace {
                index: face0,
                fraction: 1.0,
            },
            BoundaryFace {
                index: face1,
                fraction: 1.0,
            },
        ],
        kind: BoundaryKind::NormalDepth {
            energy_slope: 0.001,
        },
    };
    let mut q_legacy = [0.0; 2];
    let mut q_wb = [0.0; 2];
    let st_legacy = distribute_flow_with_mode(
        &area,
        &line,
        5000.0,
        0.001,
        None,
        FloatingPointMode::LegacyParity,
        |f, q, _, _| {
            if f == face0 {
                q_legacy[0] = q;
            } else if f == face1 {
                q_legacy[1] = q;
            }
        },
    )
    .unwrap();
    let st_wb = distribute_flow_with_mode(
        &area,
        &line,
        5000.0,
        0.001,
        None,
        FloatingPointMode::WellBalanced,
        |f, q, _, _| {
            if f == face0 {
                q_wb[0] = q;
            } else if f == face1 {
                q_wb[1] = q;
            }
        },
    )
    .unwrap();
    assert!(st_legacy.is_some() && st_wb.is_some());
    // West boundary faces have outward orientation +1, so inflow carries negative signed discharge.
    assert!((q_wb[0] + q_wb[1] + 5000.0).abs() < 1e-2);
    assert!((q_legacy[0] + q_legacy[1] + 5000.0).abs() < 1e-2);
    // Verify individual face share matches the full-f64 2/3-exponent conveyance split.
    let expected_share0 = -f64::from(5000.0_f32 * ((pow_wb / (pow_wb + 1.0)) as f32));
    assert!(
        (q_wb[0] - expected_share0).abs() <= 1e-3,
        "WellBalanced face0 share {} drifted from full-f64 reference {}",
        q_wb[0],
        expected_share0
    );
    eprintln!(
        "[C6-5 bed_limited_face_stage eps=1e-12] inc legacy={legacy_ulps:.2e} ULP -> WB={wb_ulps:.3} ULP; \
         [2/3 exp R=10] legacy={legacy_exp_ulps:.2e} ULP -> WB={wb_exp_ulps:.3} ULP"
    );
}

#[test]
fn c6_kill_6_face_gradient_kahan_fma_determinant() {
    let phi = 0.73_f64;
    for &theta in &[1e-5_f64, 1e-6_f64] {
        let angles = [phi - theta, phi, phi + theta];
        let n = angles.map(|a| [a.cos(), a.sin()]);
        let xx = (n[0][0] * n[0][0] + n[1][0] * n[1][0]) + n[2][0] * n[2][0];
        let xy = (n[0][0] * n[0][1] + n[1][0] * n[1][1]) + n[2][0] * n[2][1];
        let yy = (n[0][1] * n[0][1] + n[1][1] * n[1][1]) + n[2][1] * n[2][1];

        let det_legacy = determinant_2x2(xx, xy, yy, FloatingPointMode::LegacyParity);
        let det_wb = determinant_2x2(xx, xy, yy, FloatingPointMode::WellBalanced);

        // Exact 106-bit oracle for xx * yy - xy * xy on the assembled normal-equation entries.
        let exact = Dd::from_f64(xx)
            .mul(Dd::from_f64(yy))
            .sub(Dd::from_f64(xy).mul(Dd::from_f64(xy)));
        let legacy_ulps = exact.ulp_error(det_legacy);
        let wb_ulps = exact.ulp_error(det_wb);

        assert!(
            legacy_ulps > 1e8,
            "expected LegacyParity determinant cliff (> 1e8 ULP) at theta={theta:.0e}, got {legacy_ulps:.3e}"
        );
        assert!(
            wb_ulps <= 2.0,
            "WellBalanced Dekker determinant error {wb_ulps:.3} ULP > 2.0 at theta={theta:.0e}"
        );
        eprintln!(
            "[C6-6 FaceGradient det theta={theta:.0e}] legacy={legacy_ulps:.2e} ULP -> WB={wb_ulps:.3} ULP"
        );
    }

    // Also confirm FaceGradient::build_with_mode runs cleanly on a closed CCW mesh in both modes.
    let mesh = closed_single_cell_mesh(50.0, 100.0_f32);
    let g_legacy = FaceGradient::build_with_mode(&mesh, FloatingPointMode::LegacyParity).unwrap();
    let g_wb = FaceGradient::build_with_mode(&mesh, FloatingPointMode::WellBalanced).unwrap();
    assert_eq!(g_legacy.len(), g_wb.len());
}

#[test]
fn c6_kill_7_manning_r43_and_friction_loss_complement() {
    // 1. r^(4/3) accuracy at R = 1e-4 ft (exact = (1e-4)^(4/3) = 4.64158883361277889241e-6).
    let r = 1e-4_f64;
    let r43_legacy = radius_four_thirds(r, FloatingPointMode::LegacyParity);
    let r43_wb = radius_four_thirds(r, FloatingPointMode::WellBalanced);
    let exact_r43 = Dd(4.641_588_833_612_779e-6_f64, -2.517_849_972_795_828e-22_f64);
    let legacy_ulps = exact_r43.ulp_error(r43_legacy);
    let wb_ulps = exact_r43.ulp_error(r43_wb);
    assert!(
        wb_ulps <= 2.5,
        "WellBalanced r * cbrt_no_fma(r) error {wb_ulps:.3} ULP > 2.5"
    );

    // 2. Complementary friction loss in deep, slow flow: R = 50 ft, v = 1e-8 ft/s, dt = 1 s.
    let r_deep = 50.0_f64;
    let r43_deep = radius_four_thirds(r_deep, FloatingPointMode::WellBalanced);
    let roughness = 0.025_f64;
    let speed = 1e-8_f64;
    let gravity_step = 32.174_f64;
    let gamma = manning_gamma(r43_deep, roughness, speed, gravity_step);
    let naive_loss = 1.0 - gamma;
    let safe_loss = manning_friction_loss(r43_deep, roughness, speed, gravity_step);

    let drag_dd = Dd::from_f64(roughness)
        .mul(Dd::from_f64(roughness))
        .mul(Dd::from_f64(gravity_step))
        .mul(Dd::from_f64(speed));
    let exact_loss = drag_dd.div(drag_dd.add(Dd::from_f64(r43_deep)));
    let naive_loss_ulps = exact_loss.ulp_error(naive_loss);
    let safe_loss_ulps = exact_loss.ulp_error(safe_loss);
    assert!(
        naive_loss_ulps > 1e10,
        "expected naive 1 - gamma cliff (> 1e10 ULP), got {naive_loss_ulps:.3e}"
    );
    assert!(
        safe_loss_ulps <= 2.0,
        "manning_friction_loss error {safe_loss_ulps:.3} ULP > 2.0"
    );
    eprintln!(
        "[C6-7 manning r^(4/3) R=1e-4] legacy={legacy_ulps:.2} ULP -> WB={wb_ulps:.2} ULP; \
         [1-gamma deep slow] naive={naive_loss_ulps:.2e} ULP -> direct={safe_loss_ulps:.2} ULP"
    );
}

#[test]
fn c6_fp_mode_parsing_and_env_wiring() {
    assert_eq!(
        FloatingPointMode::default(),
        FloatingPointMode::LegacyParity
    );
    assert_eq!(
        FloatingPointMode::parse("well-balanced"),
        Some(FloatingPointMode::WellBalanced)
    );
    assert_eq!(
        FloatingPointMode::parse(" WELL_BALANCED "),
        Some(FloatingPointMode::WellBalanced)
    );
    assert_eq!(
        FloatingPointMode::parse("high-accuracy"),
        Some(FloatingPointMode::WellBalanced)
    );
    assert_eq!(
        FloatingPointMode::parse("c6"),
        Some(FloatingPointMode::WellBalanced)
    );
    assert_eq!(
        FloatingPointMode::parse("legacy"),
        Some(FloatingPointMode::LegacyParity)
    );
    assert_eq!(
        FloatingPointMode::parse("legacy-parity"),
        Some(FloatingPointMode::LegacyParity)
    );
    assert_eq!(FloatingPointMode::parse("unknown"), None);
    assert_eq!(
        FloatingPointMode::from_env_value(Err(std::env::VarError::NotPresent)),
        FloatingPointMode::LegacyParity
    );
    assert_eq!(
        FloatingPointMode::from_env_value(Ok("well-balanced".into())),
        FloatingPointMode::WellBalanced
    );
    assert_eq!(
        FloatingPointMode::from_env_value(Ok("bogus".into())),
        FloatingPointMode::LegacyParity
    );

    let _guard = ENV_LOCK.lock().unwrap();
    let prev = std::env::var_os(FloatingPointMode::ENV_VAR);
    let (area, _, _) = synthetic_flat_area(
        2,
        2,
        50.0,
        100.0_f32,
        &[[100.0_f32, 0.0, 0.0, 0.03], [110.0_f32, 500.0, 50.0, 0.03]],
    );

    // SAFETY: serialized by `ENV_LOCK` for this test.
    unsafe { std::env::set_var(FloatingPointMode::ENV_VAR, "well-balanced") };
    #[cfg(feature = "faer")]
    {
        let dw_env = DiffusionWave::new(&area, faer_solver()).unwrap();
        assert_eq!(dw_env.fp_mode(), FloatingPointMode::WellBalanced);
        // Explicit override beats env var.
        let dw_override = dw_env.with_fp_mode(FloatingPointMode::LegacyParity);
        assert_eq!(dw_override.fp_mode(), FloatingPointMode::LegacyParity);
    }
    let forcing_env = FaceForcing::new(&area, &[]).unwrap();
    let swe_p_env = ActivePressure::new(&area.mesh, &[0, 1, 2, 3]).unwrap();
    assert_eq!(forcing_env.fp_mode(), FloatingPointMode::WellBalanced);
    assert_eq!(swe_p_env.fp_mode(), FloatingPointMode::WellBalanced);

    // Explicit override beats env var even without `faer`.
    let forcing_override =
        FaceForcing::new_with_fp_mode(&area, &[], FloatingPointMode::LegacyParity).unwrap();
    assert_eq!(forcing_override.fp_mode(), FloatingPointMode::LegacyParity);

    // Restore original env state before releasing lock.
    // SAFETY: serialized by `ENV_LOCK` for this test.
    unsafe {
        match prev {
            Some(v) => std::env::set_var(FloatingPointMode::ENV_VAR, v),
            None => std::env::remove_var(FloatingPointMode::ENV_VAR),
        }
    }
}

#[cfg(feature = "faer")]
#[test]
fn c6_legacy_parity_default_is_bit_exact_and_well_balanced_preserves_high_datum_lake_at_rest() {
    let _guard = ENV_LOCK.lock().unwrap();
    let prev = std::env::var_os(FloatingPointMode::ENV_VAR);
    // Ensure this test checks the absent-variable default regardless of parent shell env.
    // SAFETY: serialized by `ENV_LOCK`.
    unsafe { std::env::remove_var(FloatingPointMode::ENV_VAR) };
    struct RestoreEnv(Option<std::ffi::OsString>);
    impl Drop for RestoreEnv {
        fn drop(&mut self) {
            // SAFETY: still holding `ENV_LOCK` until after this guard drops.
            unsafe {
                match self.0.take() {
                    Some(v) => std::env::set_var(FloatingPointMode::ENV_VAR, v),
                    None => std::env::remove_var(FloatingPointMode::ENV_VAR),
                }
            }
        }
    }
    let _restore = RestoreEnv(prev);
    assert_eq!(
        FloatingPointMode::from_env(),
        FloatingPointMode::LegacyParity,
        "absent env variable must default to LegacyParity"
    );

    let datum = 5000.0_f32;
    let curve = [
        [datum, 0.0_f32, 0.0_f32, 0.035_f32],
        [datum + 10.0, 500.0_f32, 50.0_f32, 0.035_f32],
    ];
    let (area, west_faces, east_faces) = synthetic_flat_area(6, 6, 50.0, datum, &curve);
    let n = area.mesh.physical_cell_count;
    let face_count = area.mesh.faces.len();

    let controls = StepControls {
        seconds: 15.0,
        theta: 1.0,
        stage_tolerance: 1e-6,
        volume_tolerance: 1e-6,
        max_iterations: 20,
    };

    // 1. Lake-at-rest at Z0 = 5000.73 ft WITH prescribed boundary stage faces at Z0!
    let z0 = 5000.73_f64;
    let flat_stage = vec![z0; n];
    let sources = vec![0.0; n];
    let mut terms = vec![FaceTerm::Closed; face_count];
    for (fi, face) in area.mesh.faces.iter().enumerate() {
        let [a, b] = face.cells;
        if a < n && b < n {
            // Non-dyadic interior conductances.
            terms[fi] = FaceTerm::Interior {
                conductance: 137.3 + (fi % 7) as f64 * 29.7,
            };
        }
    }
    for &fi in &west_faces {
        terms[fi] = FaceTerm::Stage {
            conductance: 211.3,
            elevation: z0,
        };
    }
    for &fi in &east_faces {
        terms[fi] = FaceTerm::Stage {
            conductance: 189.7,
            elevation: z0,
        };
    }

    let mut dw_wb = DiffusionWave::new(&area, faer_solver())
        .unwrap()
        .with_fp_mode(FloatingPointMode::WellBalanced);
    let wb_rest = dw_wb.step(&flat_stage, &terms, &sources, controls).unwrap();
    assert_eq!(
        wb_rest.maximum_volume_residual, 0.0,
        "WellBalanced DW lake-at-rest with boundary stage faces must have exact 0.0 residual"
    );
    assert_eq!(
        wb_rest.iterations, 0,
        "WellBalanced DW lake-at-rest should need 0 Newton solves"
    );
    for (i, &z) in wb_rest.stage.iter().enumerate() {
        assert_eq!(z.to_bits(), z0.to_bits(), "cell {i} drifted at rest");
    }

    // 2. Transient flow: verify default DiffusionWave::new is 100% bit-exact identical
    // to explicit FloatingPointMode::LegacyParity, and WellBalanced converges closely.
    let mut dw_default = DiffusionWave::new(&area, faer_solver()).unwrap();
    let mut dw_explicit_legacy = DiffusionWave::new(&area, faer_solver())
        .unwrap()
        .with_fp_mode(FloatingPointMode::LegacyParity);
    let mut dw_well_balanced = DiffusionWave::new(&area, faer_solver())
        .unwrap()
        .with_fp_mode(FloatingPointMode::WellBalanced);

    let mut stage_def = flat_stage.clone();
    let mut stage_leg = flat_stage.clone();
    let mut stage_wb = flat_stage;
    for &fi in &west_faces {
        terms[fi] = FaceTerm::Stage {
            conductance: 211.3,
            elevation: z0 + 1.25,
        };
    }
    for &fi in &east_faces {
        terms[fi] = FaceTerm::Stage {
            conductance: 189.7,
            elevation: z0 - 0.15,
        };
    }
    let weights: Vec<f64> = terms
        .iter()
        .map(|t| match *t {
            FaceTerm::Interior { conductance } | FaceTerm::Stage { conductance, .. } => {
                controls.theta * controls.seconds * conductance
            }
            _ => 0.0,
        })
        .collect();
    let pressure: Vec<FacePressure> = terms
        .iter()
        .map(|t| match *t {
            FaceTerm::Interior { conductance } => FacePressure {
                factor: conductance * 50.0,
                inverse_distance: 1.0 / 50.0,
            },
            _ => FacePressure {
                factor: 0.0,
                inverse_distance: 1.0 / 50.0,
            },
        })
        .collect();
    let prepared = PreparedFaces {
        weights: &weights,
        outer_stage_weights: &weights,
        pressure: &pressure,
    };

    for _ in 0..5 {
        let r_def = dw_default
            .step_weighted(&stage_def, &terms, &sources, controls, Some(prepared))
            .unwrap();
        let r_leg = dw_explicit_legacy
            .step_weighted(&stage_leg, &terms, &sources, controls, Some(prepared))
            .unwrap();
        let r_wb = dw_well_balanced
            .step_weighted(&stage_wb, &terms, &sources, controls, Some(prepared))
            .unwrap();

        assert_eq!(r_def.iterations, r_leg.iterations);
        assert_eq!(
            r_def.maximum_volume_residual.to_bits(),
            r_leg.maximum_volume_residual.to_bits()
        );
        for (a, b) in r_def.stage.iter().zip(&r_leg.stage) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in r_def.discharge.iter().zip(&r_leg.discharge) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let max_wb_diff = r_def
            .stage
            .iter()
            .zip(&r_wb.stage)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_wb_diff < 1e-9,
            "transient WellBalanced vs LegacyParity diff {max_wb_diff:.3e} >= 1e-9 ft"
        );
        stage_def = r_def.stage;
        stage_leg = r_leg.stage;
        stage_wb = r_wb.stage;
    }
}

/// Helper building a flat `nx x ny` rectangular 2D `FlowArea` at a given datum with west/east
/// external boundary faces and supplied face-section curve.
fn synthetic_flat_area(
    nx: usize,
    ny: usize,
    dx: f64,
    datum: f32,
    face_curve: &[[f32; 4]],
) -> (FlowArea, Vec<usize>, Vec<usize>) {
    let phys = nx * ny;
    let total_cells = phys + 2 * ny;
    let area_cell = (dx * dx) as f32;

    let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
    for y in 0..=ny {
        for x in 0..=nx {
            face_points.push([x as f64 * dx, y as f64 * dx]);
        }
    }
    let pt = |x: usize, y: usize| y * (nx + 1) + x;

    let mut faces = Vec::new();
    let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); total_cells];
    let mut push_face = |c0: usize, c1: usize, p0: usize, p1: usize, normal: [f32; 2]| {
        let idx = faces.len();
        faces.push(Face {
            cells: [c0, c1],
            points: [p0, p1],
            unit_normal: normal,
            length: dx as f32,
            minimum_elevation: datum,
        });
        cell_face_lists[c0].push(OrientedFace {
            face: idx,
            orientation: 1,
        });
        cell_face_lists[c1].push(OrientedFace {
            face: idx,
            orientation: -1,
        });
        idx
    };

    for y in 0..ny {
        for x in 0..(nx - 1) {
            let a = y * nx + x;
            push_face(a, a + 1, pt(x + 1, y), pt(x + 1, y + 1), [1.0, 0.0]);
        }
    }
    for y in 0..(ny - 1) {
        for x in 0..nx {
            let a = y * nx + x;
            push_face(a, a + nx, pt(x, y + 1), pt(x + 1, y + 1), [0.0, 1.0]);
        }
    }
    let mut west_faces = Vec::with_capacity(ny);
    let mut east_faces = Vec::with_capacity(ny);
    for y in 0..ny {
        west_faces.push(push_face(
            y * nx,
            phys + y,
            pt(0, y),
            pt(0, y + 1),
            [-1.0, 0.0],
        ));
        east_faces.push(push_face(
            y * nx + (nx - 1),
            phys + ny + y,
            pt(nx, y),
            pt(nx, y + 1),
            [1.0, 0.0],
        ));
    }

    let mut flat_cell_faces = Vec::new();
    let mut cells = Vec::with_capacity(total_cells);
    for (i, list) in cell_face_lists.into_iter().enumerate() {
        let start = flat_cell_faces.len();
        flat_cell_faces.extend(list);
        let end = flat_cell_faces.len();
        let center = if i < phys {
            [((i % nx) as f64 + 0.5) * dx, ((i / nx) as f64 + 0.5) * dx]
        } else if i < phys + ny {
            [-0.5 * dx, ((i - phys) as f64 + 0.5) * dx]
        } else {
            [(nx as f64 + 0.5) * dx, ((i - phys - ny) as f64 + 0.5) * dx]
        };
        cells.push(Cell {
            center,
            minimum_elevation: datum,
            surface_area: area_cell,
            faces: start..end,
        });
    }

    let mut vol_ranges = Vec::with_capacity(total_cells);
    let mut vol_values = Vec::with_capacity(phys * 2);
    for i in 0..total_cells {
        let start = vol_values.len();
        if i < phys {
            vol_values.push([datum, 0.0]);
            vol_values.push([datum + 10.0, area_cell * 10.0]);
        }
        vol_ranges.push(start..vol_values.len());
    }

    let face_count = faces.len();
    let mut face_ranges = Vec::with_capacity(face_count);
    let mut face_values = Vec::with_capacity(face_count * face_curve.len());
    for _ in 0..face_count {
        let start = face_values.len();
        face_values.extend_from_slice(face_curve);
        face_ranges.push(start..face_values.len());
    }

    let mesh = Mesh::with_edge_vectors(cells, faces, face_points, phys, flat_cell_faces);
    let tables = HydraulicTables {
        cell_volume: Tables {
            ranges: vol_ranges,
            values: vol_values,
        },
        face_area: Tables {
            ranges: face_ranges,
            values: face_values,
        },
        face_memo: FaceMemo::new(face_count),
    };
    (
        FlowArea {
            name: "SyntheticFlat".into(),
            mesh,
            tables,
        },
        west_faces,
        east_faces,
    )
}

/// Build a closed CCW square cell surrounded by 4 ghost cells for `FaceGradient::build_with_mode`.
fn closed_single_cell_mesh(dx: f64, datum: f32) -> Mesh {
    let face_points = vec![[0.0, 0.0], [dx, 0.0], [dx, dx], [0.0, dx]];
    let area = (dx * dx) as f32;
    let faces = vec![
        Face {
            cells: [0, 1],
            points: [0, 1],
            unit_normal: [0.0, -1.0],
            length: dx as f32,
            minimum_elevation: datum,
        },
        Face {
            cells: [0, 2],
            points: [1, 2],
            unit_normal: [1.0, 0.0],
            length: dx as f32,
            minimum_elevation: datum,
        },
        Face {
            cells: [0, 3],
            points: [2, 3],
            unit_normal: [0.0, 1.0],
            length: dx as f32,
            minimum_elevation: datum,
        },
        Face {
            cells: [0, 4],
            points: [3, 0],
            unit_normal: [-1.0, 0.0],
            length: dx as f32,
            minimum_elevation: datum,
        },
    ];
    let flat_cell_faces = vec![
        OrientedFace {
            face: 0,
            orientation: 1,
        },
        OrientedFace {
            face: 1,
            orientation: 1,
        },
        OrientedFace {
            face: 2,
            orientation: 1,
        },
        OrientedFace {
            face: 3,
            orientation: 1,
        },
        OrientedFace {
            face: 0,
            orientation: -1,
        },
        OrientedFace {
            face: 1,
            orientation: -1,
        },
        OrientedFace {
            face: 2,
            orientation: -1,
        },
        OrientedFace {
            face: 3,
            orientation: -1,
        },
    ];
    let cells = vec![
        Cell {
            center: [0.5 * dx, 0.5 * dx],
            minimum_elevation: datum,
            surface_area: area,
            faces: 0..4,
        },
        Cell {
            center: [0.5 * dx, -0.5 * dx],
            minimum_elevation: datum,
            surface_area: area,
            faces: 4..5,
        },
        Cell {
            center: [1.5 * dx, 0.5 * dx],
            minimum_elevation: datum,
            surface_area: area,
            faces: 5..6,
        },
        Cell {
            center: [0.5 * dx, 1.5 * dx],
            minimum_elevation: datum,
            surface_area: area,
            faces: 6..7,
        },
        Cell {
            center: [-0.5 * dx, 0.5 * dx],
            minimum_elevation: datum,
            surface_area: area,
            faces: 7..8,
        },
    ];
    Mesh::with_edge_vectors(cells, faces, face_points, 1, flat_cell_faces)
}

#[test]
fn c6_cbrt_no_fma_accuracy_and_edge_cases() {
    use crate::tuning::cbrt_no_fma;

    assert_eq!(cbrt_no_fma(0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(cbrt_no_fma(-0.0).to_bits(), (-0.0_f64).to_bits());
    assert!(cbrt_no_fma(f64::NAN).is_nan());
    assert_eq!(cbrt_no_fma(f64::INFINITY), f64::INFINITY);
    assert_eq!(cbrt_no_fma(f64::NEG_INFINITY), f64::NEG_INFINITY);

    // Exact integer and power-of-two cubes.
    for &root in &[
        1.0_f64, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 0.25, 0.5, 16.0, 1000.0, -3.0, -8.0,
    ] {
        let cube = root * root * root;
        assert_eq!(cbrt_no_fma(cube), root, "exact cube failed for root={root}");
    }

    // Subnormal, extreme, and wide hydraulic range checks against std::f64::cbrt (<= 1 ULP).
    let samples = [
        f64::from_bits(1),
        f64::MIN_POSITIVE * 0.5,
        f64::MIN_POSITIVE,
        1e-300,
        1e-100,
        1e-12,
        1e-6,
        1e-4,
        0.123456789,
        1.0,
        2.0,
        std::f64::consts::PI,
        7.999999999999999,
        8.0,
        50.0,
        1e4,
        1e12,
        1e100,
        1e300,
        f64::MAX,
    ];
    for &x in &samples {
        for &val in &[x, -x] {
            let got = cbrt_no_fma(val);
            let reference = val.cbrt();
            let ulp_diff = got.to_bits().abs_diff(reference.to_bits());
            assert!(
                ulp_diff <= 1,
                "cbrt_no_fma({val:e})={got:e} differs from f64::cbrt={reference:e} by {ulp_diff} ULP"
            );
        }
    }
}
