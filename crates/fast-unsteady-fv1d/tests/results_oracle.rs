//! The three FV cell datasets round-trip through the results writer at native output intervals.

use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_fd1d::{engine::Engine, model::Model, report};
use fast_unsteady_h5::{File, image::read_image, write_new};
use fast_unsteady_results::{BASE_TS, CellStages, UNSTEADY, computed_fv1d};
use std::collections::BTreeSet;
use std::path::PathBuf;

#[cfg(any(feature = "faer", feature = "mkl-link"))]
#[test]
#[ignore = "requires both FV bundles and a new results directory"]
fn write_computed_fv_plans() {
    use fast_unsteady_fv1d::plan::solve;
    use fast_unsteady_linalg::LinearSolver;

    let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_Q1D_RESULTS_OUT").unwrap());
    std::fs::create_dir_all(&root).unwrap();
    let backends: &[fn() -> Box<dyn LinearSolver>] = &[
        #[cfg(feature = "faer")]
        || Box::new(fast_unsteady_fv1d::DefaultSolver::default()),
        #[cfg(feature = "mkl-link")]
        || Box::new(fast_unsteady_fv1d::native_parity_solver()),
    ];
    for (label, variable) in [
        ("JH", "FAST_UNSTEADY_Q1D_JH_HDF"),
        ("3R", "FAST_UNSTEADY_Q1D_3R_HDF"),
    ] {
        let input = PathBuf::from(std::env::var_os(variable).unwrap());
        let bundle = Bundle::open(&input, None).unwrap();
        for make_solver in backends {
            let mut solver = make_solver();
            let start = std::time::Instant::now();
            let solved = solve(&bundle, &mut *solver).unwrap();
            let mut image =
                fast_unsteady_h5::image::read_image_passthrough(&input, &["Results"]).unwrap();
            solved.tree.apply(&mut image);
            let candidate = root.join(format!("{label}-{}.hdf", solver.name()));
            write_new(&image, &candidate).unwrap();
            assert!(H5::open(&candidate).unwrap().exists(UNSTEADY).unwrap());
            println!(
                "{label} {} {:.3} ms hydraulic, {:.3} ms total, {} steps and {} solves",
                solver.name(),
                solved.hydraulic_time.as_secs_f64() * 1000.0,
                start.elapsed().as_secs_f64() * 1000.0,
                solved.simulation_steps + solved.warmup_steps,
                solved.solves,
            );
        }
    }
}

#[test]
#[ignore = "requires the retained FV and FD plans on the validation host"]
fn finite_volume_cell_datasets_match_native_layout() {
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    for (label, fv_input, fv_result, fd_input) in [
        (
            "JH",
            "FAST_UNSTEADY_Q1D_JH_HDF",
            "FAST_UNSTEADY_Q1D_JH_ORACLE",
            "FAST_UNSTEADY_JH_BUNDLE",
        ),
        (
            "3R",
            "FAST_UNSTEADY_Q1D_3R_HDF",
            "FAST_UNSTEADY_Q1D_3R_ORACLE",
            "FAST_UNSTEADY_3R_BUNDLE",
        ),
    ] {
        let fv = Bundle::open(&path(fv_input), None).unwrap();
        let native = H5::open(&path(fv_result)).unwrap();
        let fd = Bundle::open(&path(fd_input), None).unwrap();
        let model = Model::from_bundle(&fd, None).unwrap();
        let output = Engine::new(&model).run().unwrap();
        // Use the FD fields to exercise the common writer. Only FV cell datasets are compared.
        let values = report::values(&model, &output, 0.0);
        let base_cells = format!("{BASE_TS}/Cross Sections/Cells");
        let (shape, native_base) = native.f32_array(&base_cells).unwrap();
        let [rows, columns] = [shape[0] as usize, shape[1] as usize];
        let steps = values.iterations.len() - 1;
        assert_eq!(steps % (rows - 1), 0);
        let stride = steps / (rows - 1);
        let mut stages = vec![f32::NAN; (steps + 1) * columns];
        for (i, row) in native_base.chunks_exact(columns).enumerate() {
            stages[(i * stride) * columns..(i * stride + 1) * columns].copy_from_slice(row);
        }

        let xs = fv.cross_sections().unwrap();
        let tree = computed_fv1d(
            &fv.summary,
            &xs,
            &values,
            CellStages {
                cells_per_row: columns,
                stages: &stages,
            },
        )
        .unwrap();
        let dir = std::env::temp_dir().join(format!("fu-fv-writer-{}-{label}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("results.hdf");
        let mut image = File::default();
        tree.apply(&mut image);
        write_new(&image, &path).unwrap();
        let written = H5::open(&path).unwrap();
        let decoded = read_image(&path).unwrap();
        let expected_paths = dataset_paths(&native);
        assert_eq!(expected_paths.len(), 64);
        assert_eq!(dataset_paths(&written), expected_paths);
        for key in expected_paths {
            let actual = written.dataset(&key).unwrap().unwrap();
            let reference = native.dataset(&key).unwrap().unwrap();
            assert_eq!(actual.shape(), reference.shape(), "{label}, {key}");
            let datatype = |raw: &[u8]| {
                (
                    raw[0] & 0x0f,
                    u32::from_le_bytes(raw[4..8].try_into().unwrap()),
                )
            };
            assert_eq!(
                datatype(&actual.raw_datatype().unwrap()),
                datatype(&reference.raw_datatype().unwrap()),
                "{label}, {key}",
            );
            assert_eq!(
                written.attrs(&key).unwrap().into_keys().collect::<Vec<_>>(),
                native.attrs(&key).unwrap().into_keys().collect::<Vec<_>>(),
                "{label}, {key}",
            );
        }
        assert_eq!(decoded.hard_links.len(), 2);
        for block in ["Base Output", "DSS Hydrograph Output", "DSS Profile Output"] {
            let key = format!(
                "{UNSTEADY}/Output/Output Blocks/{block}/Unsteady Time Series/Cross Sections/Cells"
            );
            let (shape, actual) = written.f32_array(&key).unwrap();
            let (expected_shape, expected) = native.f32_array(&key).unwrap();
            assert_eq!(shape, expected_shape, "{label}, {block}");
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let dataset = decoded.datasets.iter().find(|d| d.name == key).unwrap();
            assert_eq!(
                dataset.max_shape.as_deref(),
                Some(&[u64::MAX, columns as u64][..])
            );
            assert_eq!(dataset.storage.deflate, Some(1));
            assert!(dataset.attrs.is_empty());
            println!("{label} {block} Cells {shape:?} matched");
        }
        drop(written);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
#[test]
#[ignore = "requires the retained Hager p06 bundle and a new output filename"]
fn write_hager_lateral_pool_results() {
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let input = path("FAST_UNSTEADY_Q1D_HAGER_BUNDLE");
    let output = path("FAST_UNSTEADY_Q1D_HAGER_OUTPUT");
    let bundle = Bundle::open(&input, None).unwrap();
    let start = std::time::Instant::now();
    #[cfg(feature = "mkl-link")]
    let mut solver = fast_unsteady_fv1d::native_parity_solver();
    #[cfg(not(feature = "mkl-link"))]
    let mut solver = fast_unsteady_fv1d::DefaultSolver::default();
    let result = fast_unsteady_fv1d::plan::solve(&bundle, &mut solver).unwrap();
    let mut image = fast_unsteady_h5::image::read_image_passthrough(&input, &["Results"]).unwrap();
    result.tree.apply(&mut image);
    write_new(&image, &output).unwrap();
    println!(
        "Hager FV {:.3} s solve and write, {} steps, {} solves",
        start.elapsed().as_secs_f64(),
        result.simulation_steps,
        result.solves
    );
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
#[test]
#[ignore = "requires a retained FV crossing bundle and a new output filename"]
fn write_crossing_results() {
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let input = path("FAST_UNSTEADY_Q1D_CROSSING_BUNDLE");
    let output = path("FAST_UNSTEADY_Q1D_CROSSING_OUTPUT");
    let bundle = Bundle::open(&input, None).unwrap();
    let start = std::time::Instant::now();
    #[cfg(feature = "mkl-link")]
    let mut solver = fast_unsteady_fv1d::native_parity_solver();
    #[cfg(not(feature = "mkl-link"))]
    let mut solver = fast_unsteady_fv1d::DefaultSolver::default();
    let result = fast_unsteady_fv1d::plan::solve_crossings(&bundle, &mut solver).unwrap();
    let mut image = fast_unsteady_h5::image::read_image_passthrough(&input, &["Results"]).unwrap();
    result.tree.apply(&mut image);
    write_new(&image, &output).unwrap();
    println!(
        "crossing FV {:.3} s solve and write, {} steps, {} warm-up steps, {} solves",
        start.elapsed().as_secs_f64(),
        result.simulation_steps,
        result.warmup_steps,
        result.solves
    );
}

fn dataset_paths(hdf: &H5) -> BTreeSet<String> {
    let mut pending = vec![UNSTEADY.to_owned()];
    let mut names = BTreeSet::new();
    while let Some(path) = pending.pop() {
        let (groups, datasets) = hdf.members(&path).unwrap();
        pending.extend(groups.into_iter().map(|name| format!("{path}/{name}")));
        names.extend(datasets.into_iter().map(|name| format!("{path}/{name}")));
    }
    names
}
