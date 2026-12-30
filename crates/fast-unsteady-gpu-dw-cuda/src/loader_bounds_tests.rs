//! The safe wrappers refuse a host slice of the wrong length before any C call. The library here
//! is a table of counting functions, so the tests need neither the plugin nor a GPU, and an
//! output pointer that would be written out of bounds is never even passed on.

use super::*;
use std::cell::Cell;

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
    static ANALYZE_RC: Cell<i32> = const { Cell::new(0) };
}

const CELLS: usize = 3;
const FACES: usize = 5;

fn called() -> i32 {
    CALLS.set(CALLS.get() + 1);
    0
}

fn calls_of<T>(run: impl FnOnce() -> T) -> (T, usize) {
    let before = CALLS.get();
    let out = run();
    (out, CALLS.get() - before)
}

unsafe extern "C" fn no_text<T>(_: *const T) -> *const c_char {
    c"".as_ptr()
}
unsafe extern "C" fn destroy<T>(_: *mut T) {}
unsafe extern "C" fn probe(_: *mut CudaDeviceInfo) -> i32 {
    called()
}
/// A handle that is never dereferenced: every function of the table ignores it.
unsafe fn hand_out<T>(out: *mut *mut T) -> i32 {
    // SAFETY: the wrapper passes a valid output pointer.
    unsafe { *out = std::ptr::dangling_mut::<u64>().cast() };
    0
}
unsafe extern "C" fn create(_: *const CudaSolveConfig, out: *mut *mut FuGpuAgmgHandle) -> i32 {
    // SAFETY: as `hand_out`.
    unsafe { hand_out(out) }
}
unsafe extern "C" fn analyze(_: *mut FuGpuAgmgHandle, _: i32, _: *const i32, _: *const i32) -> i32 {
    called();
    ANALYZE_RC.get()
}
unsafe extern "C" fn factor_solve(
    _: *mut FuGpuAgmgHandle,
    _: *const f64,
    _: *const f64,
    _: *mut f64,
    _: *mut CudaSolveInfo,
) -> i32 {
    called()
}
unsafe extern "C" fn factor_solve_hinted(
    _: *mut FuGpuAgmgHandle,
    _: *const f64,
    _: *const f64,
    _: *mut f64,
    _: *mut CudaSolveInfo,
    _: i32,
    _: f64,
) -> i32 {
    called()
}
unsafe extern "C" fn dw_create(
    _: *const CudaDwMeshDesc,
    _: *const CudaDwConfig,
    out: *mut *mut FuGpuDwHandle,
) -> i32 {
    // SAFETY: as `hand_out`.
    unsafe { hand_out(out) }
}
unsafe extern "C" fn dw_step(
    _: *mut FuGpuDwHandle,
    _: *const CudaDwStepInput,
    _: *mut CudaDwStepOutput,
) -> i32 {
    called()
}
unsafe extern "C" fn dw_keep_start(_: *mut FuGpuDwHandle, on: i32) -> i32 {
    assert_eq!(on, 1);
    called()
}
unsafe extern "C" fn dw_undo_step(_: *mut FuGpuDwHandle) -> i32 {
    called()
}
unsafe extern "C" fn dw_read1(_: *mut FuGpuDwHandle, _: *mut f64) -> i32 {
    called()
}
unsafe extern "C" fn dw_read2(_: *mut FuGpuDwHandle, _: *mut f64, _: *mut f64) -> i32 {
    called()
}
unsafe extern "C" fn dw_read3(_: *mut FuGpuDwHandle, _: *mut f64, _: *mut f64, _: *mut f64) -> i32 {
    called()
}
unsafe extern "C" fn dw_read5(
    _: *mut FuGpuDwHandle,
    _: *mut f64,
    _: *mut f64,
    _: *mut f64,
    _: *mut f64,
    _: *mut f64,
) -> i32 {
    called()
}
unsafe extern "C" fn dw_set_faces(_: *mut FuGpuDwHandle, _: i32, _: *const i32) -> i32 {
    called()
}
unsafe extern "C" fn dw_read_flows(_: *mut FuGpuDwHandle, _: *mut f64, _: i32) -> i32 {
    called()
}
unsafe extern "C" fn dw_days(_: *mut FuGpuDwHandle, _: f32) -> i32 {
    called()
}
unsafe extern "C" fn dw_days_flag(_: *mut FuGpuDwHandle, _: f32, _: i32) -> i32 {
    called()
}
unsafe extern "C" fn dw_flag(_: *mut FuGpuDwHandle, _: i32) -> i32 {
    called()
}
unsafe extern "C" fn dw_envelope(
    _: *mut FuGpuDwHandle,
    _: *mut f64,
    _: *mut f32,
    _: *mut f64,
    _: *mut f32,
) -> i32 {
    called()
}
unsafe extern "C" fn dw_velocity_envelope(
    _: *mut FuGpuDwHandle,
    _: *mut f32,
    _: *mut f32,
    _: *mut f32,
    _: *mut f32,
    _: *mut u8,
) -> i32 {
    called()
}
unsafe extern "C" fn dw_set_watch(
    _: *mut FuGpuDwHandle,
    _: i32,
    _: *const i32,
    _: i32,
    _: *const i32,
) -> i32 {
    called()
}
unsafe extern "C" fn swe_create(
    _: *const CudaSweMeshDesc,
    _: *const CudaSweConfig,
    out: *mut *mut FuGpuSweHandle,
) -> i32 {
    // SAFETY: as `hand_out`.
    unsafe { hand_out(out) }
}
unsafe extern "C" fn swe_step(
    _: *mut FuGpuSweHandle,
    _: *const CudaSweStepInput,
    _: *mut CudaSweStepOutput,
    _: *mut f64,
) -> i32 {
    called()
}
unsafe extern "C" fn swe_read(
    _: *mut FuGpuSweHandle,
    _: *mut f64,
    _: *mut f64,
    _: *mut f64,
    _: *mut f64,
) -> i32 {
    called()
}
unsafe extern "C" fn swe_set_carry(
    _: *mut FuGpuSweHandle,
    _: i32,
    _: *const i32,
    _: *const f64,
) -> i32 {
    called()
}
unsafe extern "C" fn swe_set_theta(_: *mut FuGpuSweHandle, _: f64) -> i32 {
    called()
}
unsafe extern "C" fn swe_undo(_: *mut FuGpuSweHandle) -> i32 {
    called()
}

unsafe extern "C" fn dw_seed(
    _: *mut FuGpuDwHandle,
    _: *const f64,
    _: *const f64,
    _: *const f64,
    _: *const f64,
    _: *const f64,
    _: *const f64,
    _: *const f64,
) -> i32 {
    called()
}
unsafe extern "C" fn swe_cut(
    _: *mut FuGpuSweHandle,
    _: i32,
    _: *const i32,
    _: *const i32,
    _: *const f32,
) -> i32 {
    called()
}

fn library(hinted: bool) -> &'static AgmgLibrary {
    Box::leak(Box::new(AgmgLibrary {
        fn_dw_enclosure_stats: None,
        fn_dw_refresh_stats: None,
        fn_dw_set_cn_state: Some(dw_seed),
        fn_dw_read_cn_rates: Some(dw_read2),
        fn_dw_read_outer_stage: Some(dw_read1),
        fn_dw_undo: Some((dw_keep_start, dw_undo_step)),
        dw_structure_syms: None,
        swe_io_syms: None,
        dw_io_syms: None,
        _lib: RawLib {
            handle: std::ptr::null_mut(),
        },
        loaded_path: "counting functions".into(),
        fn_probe: probe,
        fn_create: create,
        fn_analyze: analyze,
        fn_factor_solve: factor_solve,
        fn_factor_solve_hinted: hinted.then_some(factor_solve_hinted as FactorSolveHintedFn),
        fn_hierarchy_stats: None,
        fn_destroy: destroy,
        fn_last_error: no_text,
        dw_syms: Some(DwSymbols {
            fn_bridges: None,
            fn_create: dw_create,
            fn_step: dw_step,
            fn_gridded: None,
            fn_read_state: dw_read2,
            fn_read_prev_stage: dw_read1,
            fn_destroy: destroy,
            fn_last_error: no_text,
        }),
        fn_dw_hierarchy_stats: None,
        fn_dw_solver_stats: None,
        fn_set_warm_scale: None,
        fn_dw_read_cn_state: Some(dw_read5),
        dw_region_syms: Some(DwRegionSymbols {
            fn_set_faces: dw_set_faces,
            fn_read_flows: dw_read_flows,
            fn_read_volume_stage: dw_read1,
        }),
        ens_syms: None,
        dw_envelope_syms: Some(DwEnvelopeSymbols {
            fn_start: dw_days,
            fn_update: dw_days,
            fn_read: dw_envelope,
        }),
        dw_velocity_envelope_syms: Some(DwVelocityEnvelopeSymbols {
            fn_start: dw_days,
            fn_update: dw_days_flag,
            fn_read: dw_velocity_envelope,
        }),
        fn_dw_set_dry_step_skip: None,
        fn_dw_set_empty_grid_rule: None,
        fn_dw_set_active_seeds: None,
        dw_volume_audit_syms: None,
        dw_connection_syms: Some(DwConnectionSymbols {
            fn_set_iteration_cap: dw_flag,
            fn_set_watch: dw_set_watch,
            fn_read_watch: dw_read3,
        }),
        fn_dw_set_shared_sessions: None,
        fn_dw_shared_peak: None,
        dw_device_syms: None,
        swe_syms: Some(SweSymbols {
            fn_theta: hinted.then_some(swe_set_theta as SweThetaFn),
            fn_undo: hinted.then_some([swe_undo as SweUndoFn; 2]),
            fn_create_split: None,
            fn_ir_stats: None,
            fn_momentum: None,
            fn_read_sections: None,
            fn_set_cut_faces: Some(swe_cut),
            snapshot: None,
            fn_create: swe_create,
            fn_step: swe_step,
            fn_read_state: swe_read,
            fn_set_carry: swe_set_carry,
            fn_destroy: destroy,
            fn_last_error: no_text,
        }),
    }))
}

fn dw_handle() -> GpuDwHandle {
    // SAFETY: all-zero is a valid descriptor (integers, floats and NULL pointers), and the
    // counting `create` reads neither argument.
    let (mut mesh, cfg) = unsafe { std::mem::zeroed::<(CudaDwMeshDesc, CudaDwConfig)>() };
    mesh.num_cells = CELLS as i32;
    mesh.num_faces = FACES as i32;
    // SAFETY: as above.
    unsafe { library(true).create_dw(&mesh, &cfg) }.expect("counting create")
}

#[test]
fn legacy_plugin_requires_interleaved_tables_and_full_reference_output() {
    let lib = library(false);
    assert!(!lib.has_split_tables() && !lib.has_ir_stats() && !lib.has_refresh_stats());
    let legacy = swe_handle();
    assert!(!legacy.has_reference_watch());
    assert!(legacy.ir_stats().is_none());
}

fn swe_handle() -> GpuSweHandle {
    // SAFETY: as in `dw_handle`.
    let mut mesh = unsafe { std::mem::zeroed::<CudaSweMeshDesc>() };
    mesh.num_cells = CELLS as i32;
    mesh.num_physical = CELLS as i32 - 1;
    mesh.num_faces = FACES as i32;
    // SAFETY: as in `dw_handle`.
    unsafe { library(true).create_swe(&mesh, &CudaSweConfig::default()) }.expect("counting create")
}

fn agmg_handle(hinted: bool) -> GpuHandle {
    library(hinted)
        .create(&CudaSolveConfig::default())
        .expect("counting create")
}

/// `run(lengths)` reaches the plugin once with the expected lengths, and never with any one of
/// them empty, one short or one over.
fn only_exact<const N: usize>(
    what: &str,
    expected: [usize; N],
    mut run: impl FnMut([usize; N]) -> Result<(), FfiError>,
) {
    let (result, calls) = calls_of(|| run(expected));
    assert!(
        result.is_ok() && calls == 1,
        "{what}: {result:?}, {calls} calls"
    );
    for i in 0..N {
        for wrong in [0, expected[i] - 1, expected[i] + 1, expected[i] + 1000] {
            let mut lengths = expected;
            lengths[i] = wrong;
            let (result, calls) = calls_of(|| run(lengths));
            let (status, message) = result.expect_err(what);
            assert_eq!(
                status,
                FfiStatus::InvalidArg,
                "{what} {lengths:?}: {message}"
            );
            assert!(message.contains("exactly"), "{what} {lengths:?}: {message}");
            assert_eq!(calls, 0, "{what} {lengths:?} reached the plugin");
        }
    }
}

#[test]
fn factor_solve_takes_the_analyzed_lengths_only() {
    let (row_ptr, col_idx) = ([0, 2, 4, 5], [0, 1, 1, 2, 2]);
    for hinted in [true, false] {
        let mut h = agmg_handle(hinted);
        let solve = |h: &mut GpuHandle, [values, rhs, sol]: [usize; 3]| {
            h.factor_solve(&vec![1.0; values], &vec![1.0; rhs], &mut vec![0.0; sol])
                .map(drop)
        };
        // Nothing is analyzed yet: there is no length to compare with.
        let (result, calls) = calls_of(|| solve(&mut h, [5, 3, 3]));
        assert_eq!(result.unwrap_err().0, FfiStatus::OutOfOrder);
        assert_eq!(calls, 0);
        h.analyze(3, &row_ptr, &col_idx).unwrap();
        only_exact("factor_solve", [5, 3, 3], |lengths| solve(&mut h, lengths));

        // A failed analysis leaves no pattern to solve with, not the earlier one.
        ANALYZE_RC.set(-6);
        let failed = h.analyze(3, &row_ptr, &col_idx);
        ANALYZE_RC.set(0);
        assert_eq!(failed.unwrap_err().0, FfiStatus::Pattern);
        let (result, calls) = calls_of(|| solve(&mut h, [5, 3, 3]));
        assert_eq!(result.unwrap_err().0, FfiStatus::OutOfOrder);
        assert_eq!(calls, 0);
    }
}

#[test]
fn analyze_refuses_a_malformed_pattern_before_the_plugin() {
    let mut h = agmg_handle(true);
    let refused: &[(&str, i32, &[i32], &[i32])] = &[
        ("no rows", 0, &[0], &[]),
        ("negative order", -1, &[], &[]),
        ("empty row_ptr", 3, &[], &[0, 1, 2]),
        ("short row_ptr", 3, &[0, 1, 2], &[0, 1, 2]),
        ("long row_ptr", 3, &[0, 1, 2, 3, 3], &[0, 1, 2]),
        ("empty col_idx", 3, &[0, 1, 2, 3], &[]),
        ("short col_idx", 3, &[0, 1, 2, 3], &[0, 1]),
        ("long col_idx", 3, &[0, 1, 2, 3], &[0, 1, 2, 2]),
        ("nonzero start", 3, &[1, 2, 3, 4], &[0, 0, 1, 2]),
        ("decreasing row_ptr", 3, &[0, 2, 1, 3], &[0, 1, 2]),
        ("negative row_ptr", 3, &[0, -1, 2, 3], &[0, 1, 2]),
        ("empty row", 3, &[0, 1, 1, 2], &[0, 2]),
        ("missing diagonal", 3, &[0, 1, 2, 3], &[1, 1, 2]),
        ("repeated column", 3, &[0, 3, 4, 5], &[0, 1, 1, 1, 2]),
        ("column past the order", 3, &[0, 2, 3, 4], &[0, 3, 1, 2]),
        ("negative column", 3, &[0, 1, 2, 3], &[-1, 1, 2]),
    ];
    for (what, n, row_ptr, col_idx) in refused {
        let (result, calls) = calls_of(|| h.analyze(*n, row_ptr, col_idx));
        assert_eq!(result.expect_err(what).0, FfiStatus::InvalidArg, "{what}");
        assert_eq!(calls, 0, "{what} reached the plugin");
    }
    let (result, calls) = calls_of(|| h.analyze(1, &[0, 1], &[0]));
    assert!(result.is_ok() && calls == 1);
}

#[test]
fn diffusion_wave_reads_take_the_mesh_lengths_only() {
    let mut h = dw_handle();
    only_exact("read_state", [CELLS, FACES], |[stage, discharge]| {
        h.read_state(Some(&mut vec![0.0; stage]), Some(&mut vec![0.0; discharge]))
    });
    only_exact("read_cn_state", [CELLS; 5], |lengths| {
        let [mut a, mut b, mut c, mut d, mut e] = lengths.map(|n| vec![0.0; n]);
        h.read_cn_state(
            Some(&mut a),
            Some(&mut b),
            Some(&mut c),
            Some(&mut d),
            Some(&mut e),
        )
    });
    only_exact("read_volume_stage", [CELLS], |[n]| {
        h.read_volume_stage(&mut vec![0.0; n])
    });
    only_exact("read_prev_stage", [CELLS], |[n]| {
        h.read_prev_stage(&mut vec![0.0; n])
    });
    only_exact("read_envelope", [CELLS; 4], |[a, b, c, d]| {
        h.read_envelope(
            &mut vec![0.0; a],
            &mut vec![0.0; b],
            &mut vec![0.0; c],
            &mut vec![0.0; d],
        )
    });
    only_exact("read_velocity_envelope", [FACES; 5], |[a, b, c, d, e]| {
        h.read_velocity_envelope(
            &mut vec![0.0; a],
            &mut vec![0.0; b],
            &mut vec![0.0; c],
            &mut vec![0.0; d],
            &mut vec![0; e],
        )
    });
    // An output that is left out is NULL, not an empty slice.
    let (result, calls) = calls_of(|| h.read_state(None, None));
    assert!(result.is_ok() && calls == 1);
    let (result, calls) = calls_of(|| h.read_cn_state(None, None, None, None, None));
    assert!(result.is_ok() && calls == 1);
}

#[test]
fn registered_lists_size_the_watch_and_region_reads() {
    let mut h = dw_handle();
    // Before a list is registered only empty slices match it.
    let (result, calls) = calls_of(|| h.read_watch(&mut [0.0], &mut [0.0], &mut [0.0]));
    assert_eq!(result.unwrap_err().0, FfiStatus::InvalidArg);
    assert_eq!(calls, 0);
    let (result, calls) = calls_of(|| h.read_region_flows(&mut [0.0]));
    assert_eq!(result.unwrap_err().0, FfiStatus::InvalidArg);
    assert_eq!(calls, 0);

    h.set_watch(&[0, 2], &[1, 3, 4]).unwrap();
    only_exact("read_watch", [2, 2, 3], |[a, b, c]| {
        h.read_watch(&mut vec![0.0; a], &mut vec![0.0; b], &mut vec![0.0; c])
    });
    h.set_region_faces(&[0, 1, 4, 2]).unwrap();
    only_exact("read_region_flows", [4], |[n]| {
        h.read_region_flows(&mut vec![0.0; n])
    });
}

#[test]
fn shallow_water_calls_take_the_mesh_lengths_only() {
    let mut h = swe_handle();
    only_exact(
        "swe read_state",
        [CELLS, FACES, FACES, CELLS],
        |[a, b, c, d]| {
            h.read_state(
                Some(&mut vec![0.0; a]),
                Some(&mut vec![0.0; b]),
                Some(&mut vec![0.0; c]),
                Some(&mut vec![0.0; d]),
            )
        },
    );
    let (result, calls) = calls_of(|| h.read_state(None, None, None, None));
    assert!(result.is_ok() && calls == 1);
    // SAFETY: as in `dw_handle`; the counting `step` reads nothing.
    let mut input = unsafe { std::mem::zeroed::<CudaSweStepInput>() };
    input.num_boundary = 2;
    only_exact("swe step", [2], |[n]| {
        // SAFETY: as above.
        unsafe { h.step(&input, &mut vec![0.0; n]) }.map(drop)
    });
    for (faces, velocities) in [(2, 1), (1, 2), (0, 1), (1, 0)] {
        let (result, calls) = calls_of(|| h.set_carry(&vec![0; faces], &vec![0.0; velocities]));
        assert_eq!(result.unwrap_err().0, FfiStatus::InvalidArg);
        assert_eq!(calls, 0);
    }
}

#[test]
fn dw_optional_curve_number_buffers_are_empty_or_exact() {
    let mut h = dw_handle();
    only_exact("outer stage", [CELLS], |[n]| {
        h.read_outer_stage(&mut vec![0.; n])
    });
    for n in [0, 1, CELLS, CELLS + 1] {
        let expected = usize::from(n == 0 || n == CELLS);
        for i in 0..7 {
            let values = vec![0.; n];
            let mut slices: [&[f64]; 7] = [&[]; 7];
            slices[i] = &values;
            let [a, b, c, d, e, f, g] = slices;
            let (result, calls) = calls_of(|| h.set_cn_state(a, b, c, d, e, f, g));
            assert_eq!(calls, expected);
            assert_eq!(result.is_ok(), expected == 1);
        }
        for (a, b) in [(n, CELLS), (CELLS, n)] {
            let (result, calls) = calls_of(|| h.read_cn_rates(&mut vec![0.; a], &mut vec![0.; b]));
            assert_eq!(calls, expected);
            assert_eq!(result.is_ok(), expected == 1);
        }
    }
}

#[test]
fn cut_rows_are_nonempty_and_match_the_flat_table() {
    let mut h = swe_handle();
    for (ends, n) in [
        ([0, 2], 8),
        ([-1, 2], 8),
        ([2, 2], 8),
        ([2, 1], 4),
        ([1, 1000], 0),
        ([1, 2], 7),
        ([1, 2], 9),
    ] {
        let (result, calls) = calls_of(|| h.set_cut_faces(&[0, 1], &ends, &vec![0.; n]));
        assert_eq!(calls, 0);
        assert_eq!(result.unwrap_err().0, FfiStatus::InvalidArg);
    }
    h.set_cut_faces(&[0, 1], &[1, 2], &[0.; 8]).unwrap();
    h.set_cut_faces(&[], &[], &[]).unwrap();
}

#[test]
fn ensemble_offsets_cannot_escape_the_declared_pattern() {
    use crate::ensemble::check_row_ptr;
    for ptr in [[1, 2, 3], [0, 100000, 1], [0, -1, 1], [0, 0, 1]] {
        assert_eq!(check_row_ptr(&ptr).unwrap_err().0, FfiStatus::InvalidArg);
    }
    check_row_ptr(&[0, 2, 3]).unwrap();
}

#[test]
fn swe_set_theta_forwards_when_exported_and_refuses_when_absent() {
    let mut with_theta = swe_handle();
    assert!(with_theta.has_set_theta());
    let (res, calls) = calls_of(|| with_theta.set_theta(0.6));
    assert!(res.is_ok());
    assert_eq!(calls, 1);

    // SAFETY: zeroed descriptor; counting create reads nothing.
    let mut mesh = unsafe { std::mem::zeroed::<CudaSweMeshDesc>() };
    mesh.num_cells = CELLS as i32;
    mesh.num_physical = CELLS as i32 - 1;
    mesh.num_faces = FACES as i32;
    // `library(false)` omits optional `fu_gpu_swe_set_theta`.
    let mut without_theta =
        unsafe { library(false).create_swe(&mesh, &CudaSweConfig::default()) }.unwrap();
    assert!(!without_theta.has_set_theta());
    let (res, calls) = calls_of(|| without_theta.set_theta(0.6));
    let (status, msg) = res.unwrap_err();
    assert_eq!(status, FfiStatus::AbiMismatch);
    assert!(msg.contains("fu_gpu_swe_set_theta"), "{msg}");
    assert_eq!(calls, 0);
}

#[test]
fn a_step_is_undone_only_with_both_exports() {
    let mut dw = dw_handle();
    assert!(dw.can_undo());
    let (res, calls) = calls_of(|| dw.keep_start().and_then(|()| dw.undo_step()));
    assert!(res.is_ok() && calls == 2);

    let mut session = swe_handle();
    assert!(session.can_undo());
    let (res, calls) = calls_of(|| session.keep_start().and_then(|()| session.undo_step()));
    assert!(res.is_ok() && calls == 2);

    // SAFETY: zeroed descriptor; counting create reads nothing.
    let mut mesh = unsafe { std::mem::zeroed::<CudaSweMeshDesc>() };
    mesh.num_cells = CELLS as i32;
    mesh.num_physical = CELLS as i32 - 1;
    mesh.num_faces = FACES as i32;
    let mut old = unsafe { library(false).create_swe(&mesh, &CudaSweConfig::default()) }.unwrap();
    assert!(!old.can_undo());
    let (res, calls) = calls_of(|| old.undo_step());
    assert!(res.unwrap_err().1.contains("fu_gpu_swe_undo_step") && calls == 0);
}

#[test]
fn cuda_plugin_header_declares_swe_set_theta_and_export_parity_guard() {
    let header = include_str!("../cuda/agmg_plugin.h");
    assert!(
        header.contains("fu_gpu_swe_set_theta(FuGpuSweHandle *h, double theta)"),
        "agmg_plugin.h must declare fu_gpu_swe_set_theta"
    );
    let build_sh = include_str!("../cuda/build_plugin.sh");
    assert!(
        build_sh.contains("nm -D --defined-only libfast_unsteady_gpu_agmg.so"),
        "build_plugin.sh must enforce nm -D export parity against agmg_plugin.h"
    );
    assert!(
        build_sh.contains("-fmad=false")
            && !build_sh.contains("agmg_plugin.cu dw_vram_engine.cu ensemble_agmg.cu \"${SWE_OBJ}\" \"${IO_OBJ}\" -o libfast_unsteady_gpu_agmg.so\n")
            || build_sh.contains("-fmad=false \\\n    -Xcompiler -fPIC -Xcompiler -ffp-contract=off -shared"),
        "build_plugin.sh must compile all CUDA translation units with -fmad=false"
    );
}
