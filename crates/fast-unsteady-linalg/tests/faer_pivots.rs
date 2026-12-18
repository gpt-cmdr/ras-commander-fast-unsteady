//! faer pivot reporting: zero-based rows for non-positive Cholesky pivots, and an error (not a
//! non-finite solution) for an exactly singular LU system.
#![cfg(feature = "faer")]

use fast_unsteady_linalg::faer_backend::{FaerFd32, FaerSolver};
use fast_unsteady_linalg::faer_spd::FaerSpdSolver;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver, SolverError};

fn diagonal(n: usize) -> CsrPattern {
    CsrPattern {
        n,
        row_ptr: (0..=n).collect(),
        col_idx: (0..n).collect(),
    }
}

#[test]
fn cholesky_non_positive_pivot_is_zero_based() {
    let pattern = diagonal(3);
    let matrix = CsrMatrix {
        pattern: pattern.clone(),
        values: vec![4.0, -1.0, 9.0],
    };
    let mut s = FaerSpdSolver::default();
    s.analyze(&pattern).unwrap();
    assert_eq!(s.factor(&matrix), Err(SolverError::ZeroPivot { row: 1 }));
}

#[test]
fn lu_exact_zero_pivot_is_an_error() {
    let pattern = diagonal(3);
    let matrix = CsrMatrix {
        pattern: pattern.clone(),
        values: vec![2.0, 0.0, 3.0],
    };
    let mut s = FaerSolver::new();
    s.analyze(&pattern).unwrap();
    let mut x = vec![0.0; 3];
    let result = s
        .factor(&matrix)
        .and_then(|()| s.solve(&[1.0, 1.0, 1.0], &mut x));
    assert!(result.is_err(), "singular system solved to {x:?}");
}

#[test]
fn fd32_exact_zero_pivot_is_an_error() {
    let mut s = FaerFd32::fd32(diagonal(3), 1).unwrap();
    let mut x = vec![0.0f32; 3];
    let result = s.factor_solve_fd32(&[2.0, 0.0, 3.0], &[1.0, 1.0, 1.0], &mut x);
    assert!(result.is_err(), "singular system solved to {x:?}");
}
