//! oneMKL runs with its sequential threading layer (no OpenMP runtime is shipped).

#[cfg(feature = "mkl-link")]
#[test]
fn onemkl_reports_the_sequential_layer() {
    // MKL_THREADING_SEQUENTIAL = 1 (mkl_service.h). A second call returns the cached value.
    assert_eq!(fast_unsteady_linalg::mkl_sequential_layer(), Some(1));
    assert_eq!(fast_unsteady_linalg::mkl_sequential_layer(), Some(1));
}

#[cfg(not(feature = "mkl-link"))]
#[test]
fn without_onemkl_there_is_no_layer() {
    assert_eq!(fast_unsteady_linalg::mkl_sequential_layer(), None);
}
