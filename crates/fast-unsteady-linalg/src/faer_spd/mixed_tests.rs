use super::*;
use crate::spd_reuse::bitwise_equal;
use tests::grid;

fn solver(mode: PrecisionMode) -> FaerSpdSolver {
    FaerSpdSolver::with_options(FaerOptions::default()).with_precision_mode(mode)
}

fn solve(solver: &mut FaerSpdSolver, a: &CsrMatrix, rhs: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; a.pattern.n];
    solver.factor_solve(a, rhs, &mut x).unwrap();
    x
}

fn rhs_for(a: &CsrMatrix) -> Vec<f64> {
    let exact: Vec<_> = (0..a.pattern.n)
        .map(|i| 1.0 + (i % 17) as f64 / 32.0)
        .collect();
    let mut rhs = vec![0.0; a.pattern.n];
    mixed::matvec(&a.pattern, &a.values, &exact, &mut rhs);
    rhs
}

fn assert_accuracy(a: &CsrMatrix, rhs: &[f64], x: &[f64], reference: &[f64]) {
    let peak = reference.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let error = x
        .iter()
        .zip(reference)
        .map(|(x, r)| (x - r).abs())
        .fold(0.0, f64::max);
    assert!(
        error <= 1e-11 * peak,
        "relative forward error: {:.3e}",
        error / peak
    );

    // Independently accumulate residuals a row at a time, including the symmetric couplings.
    let mut residual = rhs.to_vec();
    for (i, row) in a.pattern.row_ptr.windows(2).enumerate() {
        let row = row[0]..row[1];
        for (&aij, &j) in a.values[row.clone()].iter().zip(&a.pattern.col_idx[row]) {
            residual[i] -= aij * x[j];
            if j != i {
                residual[j] -= aij * x[i];
            }
        }
    }
    for equilibrated in [false, true] {
        let mut residual_sq = 0.0;
        let mut rhs_sq = 0.0;
        for (i, &b) in rhs.iter().enumerate() {
            let scale = if equilibrated {
                a.values[a.pattern.row_ptr[i]].sqrt().recip()
            } else {
                1.0
            };
            residual_sq += (scale * residual[i]).powi(2);
            rhs_sq += (scale * b).powi(2);
        }
        let relative = residual_sq.sqrt() / rhs_sq.sqrt();
        assert!(
            relative <= 1e-12,
            "equilibrated={equilibrated}: relative residual {relative:.3e}"
        );
    }
}

fn checked_solve(
    a: &CsrMatrix,
    rhs: &[f64],
    mode: PrecisionMode,
) -> (Vec<f64>, Vec<f64>, MixedStats) {
    let mut direct = solver(PrecisionMode::F64);
    let mut mixed = solver(mode);
    direct.analyze(&a.pattern).unwrap();
    mixed.analyze(&a.pattern).unwrap();
    let reference = solve(&mut direct, a, rhs);
    let actual = solve(&mut mixed, a, rhs);
    (actual, reference, mixed.mixed_stats())
}

fn spectral_pair(gap: f64) -> CsrMatrix {
    CsrMatrix {
        pattern: CsrPattern {
            n: 2,
            row_ptr: vec![0, 2, 3],
            col_idx: vec![0, 1, 1],
        },
        values: vec![1.0, gap - 1.0, 1.0],
    }
}

#[test]
fn precision_setting_and_eligibility() {
    use PrecisionMode::*;
    assert_eq!(PrecisionMode::parse("f64"), Some(F64));
    assert_eq!(
        PrecisionMode::parse("auto"),
        Some(AutoMixed { min_rows: 400_000 })
    );
    assert_eq!(
        PrecisionMode::parse(" AUTO:23 "),
        Some(AutoMixed { min_rows: 23 })
    );
    assert_eq!(PrecisionMode::parse("f32-pcg"), Some(MixedF32Pcg));
    assert_eq!(PrecisionMode::parse("auto:-1"), None);
    assert_eq!(PrecisionMode::parse("auto:"), None);
    assert_eq!(PrecisionMode::parse("unknown"), None);
    let auto = solver(PrecisionMode::default());
    assert!(!auto.uses_mixed_precision(399_999, true));
    assert!(auto.uses_mixed_precision(400_000, true));
    assert!(!solver(F64).uses_mixed_precision(usize::MAX, true));
    assert!(!solver(MixedF32Pcg).uses_mixed_precision(400_000, false));
    let variable = FaerSpdSolver::for_variable_patterns().with_precision_mode(MixedF32Pcg);
    assert!(!variable.uses_mixed_precision(usize::MAX, true));
}

#[test]
fn reports_the_selected_and_active_factor_precision() {
    let _guard = tests::FAST_PATH.lock().unwrap();
    let a = spectral_pair(1e-12);
    let mut mixed = solver(PrecisionMode::MixedF32Pcg);
    assert_eq!(mixed.precision(), Precision::Double);
    mixed.analyze(&a.pattern).unwrap();
    assert_eq!(mixed.precision(), Precision::Single);
    mixed.factor(&a).unwrap(); // The small eigenvalue rounds to zero in f32.
    assert_eq!(mixed.precision(), Precision::Double);

    let a = grid(4, 3);
    mixed.analyze(&a.pattern).unwrap();
    mixed.factor(&a).unwrap();
    assert_eq!(mixed.precision(), Precision::Single);

    let mut auto = solver(PrecisionMode::AutoMixed { min_rows: 100 });
    auto.analyze(&a.pattern).unwrap();
    assert_eq!(auto.precision(), Precision::Double);
}

#[test]
fn invalid_precision_env_values_fail_safe_to_f64() {
    for value in ["f64-direct", "auto:1e6", "auto:-1", ""] {
        assert_eq!(
            PrecisionMode::from_env_value(Ok(value.into())),
            PrecisionMode::F64
        );
    }
    assert_eq!(
        PrecisionMode::from_env_value(Err(std::env::VarError::NotPresent)),
        PrecisionMode::default()
    );
}

#[test]
fn auto_below_cutoff_and_variable_patterns_keep_f64_bits() {
    let _guard = tests::FAST_PATH.lock().unwrap();
    let a = grid(173, 5); // 29,929 rows, Ordering::Auto still uses AMD.
    let rhs = rhs_for(&a);
    let (auto, direct, stats) = checked_solve(&a, &rhs, PrecisionMode::default());
    assert!(bitwise_equal(&auto, &direct));
    assert_eq!(stats, MixedStats::default());

    let mut variable =
        FaerSpdSolver::for_variable_patterns().with_precision_mode(PrecisionMode::MixedF32Pcg);
    variable.analyze(&a.pattern).unwrap();
    assert!(bitwise_equal(&solve(&mut variable, &a, &rhs), &direct));
    // Reanalyze a different wet set that also has a mixed factor in the pattern cache.
    let next = grid(16, 10);
    let rhs = rhs_for(&next);
    let mut fixed = FaerSpdSolver::default().with_precision_mode(PrecisionMode::MixedF32Pcg);
    fixed.analyze(&next.pattern).unwrap();
    solve(&mut fixed, &next, &rhs);
    assert_eq!(fixed.mixed_stats().mixed_solves, 1);
    drop(fixed);

    variable.analyze(&next.pattern).unwrap();
    let (_, direct, _) = checked_solve(&next, &rhs, PrecisionMode::F64);
    assert!(bitwise_equal(&solve(&mut variable, &next, &rhs), &direct));
    assert_eq!(variable.mixed_stats(), MixedStats::default());
}

#[test]
fn mixed_diffusion_wave_accuracy_with_both_orderings() {
    let _guard = tests::FAST_PATH.lock().unwrap();
    let a = grid(48, 99);
    let rhs: Vec<f64> = (0..a.pattern.n)
        .map(|i| ((i * 31) % 19) as f64 - 9.0)
        .collect();
    for ordering in [Ordering::Amd, Ordering::NestedDissection] {
        let make = |mode| {
            FaerSpdSolver::with_options(FaerOptions {
                ordering,
                ..FaerOptions::default()
            })
            .with_precision_mode(mode)
        };
        let mut direct = make(PrecisionMode::F64);
        let mut mixed = make(PrecisionMode::MixedF32Pcg);
        direct.analyze(&a.pattern).unwrap();
        mixed.analyze(&a.pattern).unwrap();
        let reference = solve(&mut direct, &a, &rhs);
        let actual = solve(&mut mixed, &a, &rhs);
        assert_accuracy(&a, &rhs, &actual, &reference);
        assert_eq!(mixed.mixed_stats().mixed_solves, 1);
        assert_eq!(mixed.mixed_stats().mixed_fallbacks, 0);
        assert!((1..=6).contains(&mixed.mixed_stats().mixed_total_pcg_iters));
    }
    let (actual, direct, stats) = checked_solve(
        &a,
        &rhs,
        PrecisionMode::AutoMixed {
            min_rows: a.pattern.n,
        },
    );
    assert_accuracy(&a, &rhs, &actual, &direct);
    assert_eq!(stats.mixed_solves, 1);
}

#[test]
fn c1_storage_contrast_and_spectral_cliff() {
    let _guard = tests::FAST_PATH.lock().unwrap();
    let mut contrast = grid(32, 1);
    for i in (0..contrast.pattern.n).step_by(2) {
        contrast.values[contrast.pattern.row_ptr[i]] *= 1e10;
    }
    let rhs = rhs_for(&contrast);
    let (x, direct, stats) = checked_solve(&contrast, &rhs, PrecisionMode::MixedF32Pcg);
    assert_accuracy(&contrast, &rhs, &x, &direct);
    assert_eq!(stats.mixed_solves, 1);
    assert_eq!(stats.mixed_fallbacks, 0);

    let gap = 2f64.powi(-33);
    let (x, direct, stats) =
        checked_solve(&spectral_pair(gap), &[gap; 2], PrecisionMode::MixedF32Pcg);
    assert!(bitwise_equal(&x, &direct));
    assert_eq!(stats.mixed_fallbacks, 1);
    assert_eq!(stats.mixed_total_pcg_iters, 0);
}

#[test]
fn c2_near_zero_and_c3_subnormal_dry_diagonal() {
    let _guard = tests::FAST_PATH.lock().unwrap();
    let mut dry = grid(20, 9);
    dry.values[1..dry.pattern.row_ptr[1]].fill(0.0); // Isolate row zero.
    dry.values[0] = 1e-12;
    let rhs = rhs_for(&dry);
    let (x, direct, stats) = checked_solve(&dry, &rhs, PrecisionMode::MixedF32Pcg);
    assert_accuracy(&dry, &rhs, &x, &direct);
    assert_eq!(stats.mixed_solves, 1);
    assert_eq!(stats.mixed_fallbacks, 0);

    dry.values[0] = 1e-310;
    let rhs = rhs_for(&dry);
    let (x, direct, stats) = checked_solve(&dry, &rhs, PrecisionMode::MixedF32Pcg);
    assert!(bitwise_equal(&x, &direct));
    assert!(x[0].is_finite() && (x[0] - 1.0).abs() < 1e-12);
    assert_eq!(stats.mixed_fallbacks, 1);
    assert_eq!(stats.mixed_total_pcg_iters, 0);
}

#[test]
fn c6_f32_rounding_cliff_recovers_original_factor() {
    for exponent in [23, 25, 26, 33] {
        let gap = 2f64.powi(-exponent);
        let (x, direct, stats) =
            checked_solve(&spectral_pair(gap), &[gap; 2], PrecisionMode::MixedF32Pcg);
        if exponent == 23 {
            assert_eq!(stats.mixed_solves, 1);
            assert_eq!(stats.mixed_fallbacks, 0);
        } else {
            assert!(bitwise_equal(&x, &direct), "gap = 2^-{exponent}");
            assert_eq!(stats.mixed_fallbacks, 1);
        }
    }
}

#[test]
fn c8_refactors_and_solves_after_abrupt_startup_changes() {
    let _guard = tests::FAST_PATH.lock().unwrap();
    let base = grid(24, 3);
    let mut a = base.clone();
    let mut direct = solver(PrecisionMode::F64);
    let mut mixed = solver(PrecisionMode::MixedF32Pcg);
    direct.analyze(&a.pattern).unwrap();
    mixed.analyze(&a.pattern).unwrap();
    for boost in [1e4, 1e7, 1e2] {
        a.values.copy_from_slice(&base.values);
        for i in (0..a.pattern.n).step_by(3) {
            a.values[a.pattern.row_ptr[i]] += boost;
        }
        let rhs = rhs_for(&a);
        let reference = solve(&mut direct, &a, &rhs);
        let actual = solve(&mut mixed, &a, &rhs);
        assert_accuracy(&a, &rhs, &actual, &reference);
        let mut repeated = vec![0.0; rhs.len()];
        mixed.solve(&rhs, &mut repeated).unwrap();
        assert!(bitwise_equal(&actual, &repeated));
    }
    assert_eq!(mixed.mixed_stats().mixed_solves, 6);
    assert_eq!(mixed.mixed_stats().mixed_fallbacks, 0);
}

fn six_iteration_system() -> (CsrMatrix, Vec<f64>) {
    // Eight independent weakly grounded pairs. All edges round to the same value in f32,
    // so the mixed preconditioner leaves eight distinct eigenvalues in the weak modes.
    let gaps = [0.57, 0.70, 0.90, 1.10, 1.30, 1.40, 1.45, 1.49];
    let mut row_ptr = vec![0];
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
    let mut rhs = Vec::new();
    for (i, relative_gap) in gaps.into_iter().enumerate() {
        let gap = relative_gap * 2f64.powi(-24);
        col_idx.extend([2 * i, 2 * i + 1, 2 * i + 1]);
        values.extend([1.0, -1.0 + gap, 1.0]);
        row_ptr.extend([3 * i + 2, 3 * i + 3]);
        rhs.extend([gap, gap]);
    }
    let a = CsrMatrix {
        pattern: CsrPattern {
            n: rhs.len(),
            row_ptr,
            col_idx,
        },
        values,
    };
    (a, rhs)
}

#[test]
fn six_iteration_limit_uses_exact_f64_fallback() {
    let (a, rhs) = six_iteration_system();
    let (x, direct, stats) = checked_solve(&a, &rhs, PrecisionMode::MixedF32Pcg);
    assert!(bitwise_equal(&x, &direct));
    assert_eq!(stats.mixed_fallbacks, 1);
    assert_eq!(stats.mixed_total_pcg_iters, 6);
}

#[test]
fn mixed_circuit_breaker_latches_after_two_failures_and_resets_on_analyze() {
    let _guard = tests::FAST_PATH.lock().unwrap();
    let (mut a, rhs) = six_iteration_system();
    let zero = vec![0.0; rhs.len()];
    let mut x = vec![0.0; rhs.len()];
    let mut mixed = FaerSpdSolver::default().with_precision_mode(PrecisionMode::MixedF32Pcg);
    mixed.analyze(&a.pattern).unwrap();

    for (rhs, mixed_solves, mixed_fallbacks) in [
        (&rhs, 0, 1),
        (&zero, 1, 1),
        (&rhs, 1, 2),
        (&rhs, 1, 3),
        (&rhs, 1, 3),
    ] {
        // Force a numeric refactor without changing the equilibrated matrix.
        for value in &mut a.values {
            *value *= 4.0;
        }
        mixed.factor_solve(&a, rhs, &mut x).unwrap();
        assert_eq!(
            mixed.mixed_stats(),
            MixedStats {
                mixed_solves,
                mixed_fallbacks,
                mixed_total_pcg_iters: 6 * mixed_fallbacks,
            }
        );
    }

    // Reanalysis must retry even when the pattern cache has an exact f64 factor.
    mixed.analyze(&a.pattern).unwrap();
    mixed.factor_solve(&a, &rhs, &mut x).unwrap();
    assert_eq!(mixed.mixed_stats().mixed_fallbacks, 4);
    assert_eq!(mixed.mixed_stats().mixed_total_pcg_iters, 24);
}

#[test]
fn true_residual_failure_uses_exact_f64_fallback() {
    // Cancellation in A*x near [1, 1] limits the explicitly recomputed residual.
    // The real gap is between the representable differences of the unit-sized terms.
    let gap = 3.3 * 2f64.powi(-24);
    let (x, direct, stats) =
        checked_solve(&spectral_pair(gap), &[gap; 2], PrecisionMode::MixedF32Pcg);
    assert!(bitwise_equal(&x, &direct));
    assert_eq!(stats.mixed_fallbacks, 1);
    assert!((1..6).contains(&stats.mixed_total_pcg_iters), "{stats:?}");
}

#[test]
fn solve_fallback_reuses_f64_until_values_change() {
    let mut a = spectral_pair(0.25);
    let mut direct = solver(PrecisionMode::F64);
    let mut mixed = solver(PrecisionMode::MixedF32Pcg);
    direct.analyze(&a.pattern).unwrap();
    mixed.analyze(&a.pattern).unwrap();
    mixed.factor(&a).unwrap();
    let mut x = [0.0; 2];
    mixed.solve(&[0.0; 2], &mut x).unwrap();
    assert_eq!(mixed.mixed_stats().mixed_solves, 1);
    assert_eq!(mixed.mixed_stats().mixed_total_pcg_iters, 0);
    // The PCG dot product underflows, but the f64 direct solution is finite and nonzero.
    let small_rhs = [1e-200, 2e-200];
    mixed.solve(&small_rhs, &mut x).unwrap();
    assert!(bitwise_equal(&x, &solve(&mut direct, &a, &small_rhs)));
    assert_eq!(mixed.mixed_stats().mixed_fallbacks, 1);

    let rhs = [2.0, 3.0];
    mixed.solve(&rhs, &mut x).unwrap();
    assert!(bitwise_equal(&x, &solve(&mut direct, &a, &rhs)));
    assert_eq!(mixed.mixed_stats().mixed_solves, 1);

    a.values[0] += 0.5;
    let x = solve(&mut mixed, &a, &rhs);
    assert_accuracy(&a, &rhs, &x, &solve(&mut direct, &a, &rhs));
    assert_eq!(mixed.mixed_stats().mixed_solves, 2);
    assert_eq!(mixed.mixed_stats().mixed_fallbacks, 1);
}

#[test]
fn invalid_matrix_cannot_leave_a_stale_factor_active() {
    let mut a = spectral_pair(0.25);
    let mut mixed = solver(PrecisionMode::MixedF32Pcg);
    for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        mixed.analyze(&a.pattern).unwrap();
        a.values[0] = 1.0;
        mixed.factor(&a).unwrap();
        a.values[0] = invalid;
        assert!(mixed.factor(&a).is_err());
        assert!(matches!(
            mixed.solve(&[1.0, 2.0], &mut [0.0; 2]),
            Err(SolverError::OutOfOrder(_))
        ));
    }
    assert_eq!(mixed.mixed_stats().mixed_fallbacks, 4);
}

#[test]
fn non_finite_rhs_preserves_the_mixed_factor_without_fallback() {
    let a = spectral_pair(0.25);
    let mut mixed = solver(PrecisionMode::MixedF32Pcg);
    mixed.analyze(&a.pattern).unwrap();
    mixed.factor(&a).unwrap();
    let mut x = [3.0; 2];
    for invalid in [f64::NAN, f64::INFINITY] {
        assert!(matches!(
            mixed.solve(&[1.0, invalid], &mut x),
            Err(SolverError::Backend(message)) if message == "non-finite right-hand side"
        ));
        assert_eq!(x, [3.0; 2]);
        assert_eq!(mixed.mixed_stats(), MixedStats::default());
        assert!(mixed.analysis.as_ref().unwrap().f64_factor.is_none());
    }

    let rhs = [1.0, 2.0];
    mixed.solve(&rhs, &mut x).unwrap();
    assert_eq!(mixed.mixed_stats().mixed_solves, 1);
    assert_eq!(mixed.mixed_stats().mixed_fallbacks, 0);
}
