//! Pool continuity against the first retained Hager p06 FV system.

use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_fd1d::steady::XGeometry;
use fast_unsteady_fv1d::{
    continuity::{CellStorage, FrozenContinuity},
    grid::Grid,
    momentum::FaceMomentum,
    pool::{HagerWeir, attach_lateral_pool},
};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
struct CapturedSystem {
    ia: Vec<usize>,
    ja: Vec<usize>,
    a: Vec<f64>,
    b: Vec<f64>,
}

#[test]
#[ignore = "requires the Hager p06 FV bundle, native output and sparse-system trace"]
fn captured_hager_pool_row_matches_bitwise() {
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let bundle = Bundle::open(&path("FAST_UNSTEADY_Q1D_HAGER_BUNDLE"), None).unwrap();
    let native = H5::open(&path("FAST_UNSTEADY_Q1D_HAGER_NATIVE")).unwrap();
    let capture = std::fs::read_to_string(path("FAST_UNSTEADY_Q1D_HAGER_TRACE")).unwrap();
    let first: CapturedSystem = capture
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|row| row["event"] == "pardiso" && row["phase"] == 13 && row["n"] == 21)
        .map(|row| serde_json::from_value(row).unwrap())
        .unwrap();
    let geometry =
        XGeometry::read_with_lateral(&bundle.summary.execution_sidecar.path, true).unwrap();
    let grid = attach_lateral_pool(&bundle, Grid::read(&bundle.h5).unwrap()).unwrap();
    assert_eq!(grid.pool_river_cells(), [9, 10]);
    let order = grid.cell_face_order(&geometry).unwrap();

    let output = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let (_, cells) = native
        .f32_array(&format!("{output}/Cross Sections/Cells"))
        .unwrap();
    let (_, discharge) = native
        .f32_array(&format!(
            "{output}/Lateral Structures/Brunner 1 599/HW TW Segments/Flow"
        ))
        .unwrap();
    let (headwater_shape, headwater) = native
        .f32_array(&format!(
            "{output}/Lateral Structures/Brunner 1 599/HW TW Segments/Water Surface HW"
        ))
        .unwrap();
    let (_, tailwater) = native
        .f32_array(&format!(
            "{output}/Lateral Structures/Brunner 1 599/HW TW Segments/Water Surface TW"
        ))
        .unwrap();
    let (shape, face_stage) = native
        .f32_array(&format!("{output}/Cross Sections/Water Surface"))
        .unwrap();
    let (_, face_flow) = native
        .f32_array(&format!("{output}/Cross Sections/Flow"))
        .unwrap();
    let segment_width = headwater_shape[1] as usize;
    let weir = HagerWeir::read(&bundle).unwrap();
    let pool_stage = grid.initial_pool_stage_ft().unwrap() as f32;
    let (profile, transfer) = weir.computed_profile(&bundle, pool_stage).unwrap();
    assert_eq!(profile.elevation_ft.len(), shape[1] as usize);
    for (i, (&z, &q)) in profile
        .elevation_ft
        .iter()
        .zip(&profile.discharge_cfs)
        .enumerate()
    {
        assert_eq!(
            (z as f32).to_bits(),
            face_stage[i].to_bits(),
            "face {i} stage"
        );
        assert_eq!(
            (q as f32).to_bits(),
            face_flow[i].to_bits(),
            "face {i} flow"
        );
    }
    let (_, pool_flow) = native
        .f32_array(&format!("{output}/Storage Areas/Flow"))
        .unwrap();
    assert_eq!(
        transfer.to_bits(),
        pool_flow[0].to_bits(),
        "steady pool exchange"
    );
    let initial_faces: Vec<_> = profile.elevation_ft.iter().map(|&z| z as f32).collect();
    let initial_flow: Vec<_> = profile.discharge_cfs.iter().map(|&q| q as f32).collect();
    let energy = weir
        .starting_energy_heads(&geometry, &initial_faces, &initial_flow)
        .unwrap();
    for (row, (stages, receiving_stages)) in headwater
        .chunks_exact(segment_width)
        .zip(tailwater.chunks_exact(segment_width))
        .enumerate()
    {
        assert!(
            receiving_stages
                .iter()
                .all(|&stage| stage == receiving_stages[0])
        );
        let flows = weir
            .exchanges_at_headwater(stages, f64::from(receiving_stages[0]), &energy)
            .unwrap();
        for (segment, flow) in flows.iter().enumerate() {
            assert_eq!(
                flow.discharge_cfs.to_bits(),
                discharge[3 * row + segment].to_bits(),
                "row {row} segment {segment}, steady energy heads {energy:?}"
            );
        }
    }
    let stages = profile.cell_stages(&grid).unwrap();
    for (i, &stage) in stages.iter().enumerate() {
        assert_eq!((stage as f32).to_bits(), cells[i].to_bits(), "cell {i}");
    }
    let storage: Vec<_> = grid
        .cells()
        .iter()
        .zip(&stages)
        .map(|(table, &stage)| {
            let p = table.at_stage(stage).unwrap();
            CellStorage {
                previous_volume: p.volume,
                trial_volume: p.volume,
                trial_surface_area: p.surface_area,
            }
        })
        .collect();
    let exchanges = weir
        .exchanges(&initial_faces, f64::from(pool_stage), &energy)
        .unwrap();
    let face_terms = vec![
        FaceMomentum {
            pressure_ft2: 0.0,
            constant_ft3: 0.0
        };
        grid.faces().len()
    ];
    let mut balance = FrozenContinuity::with_pool_exchanges(
        &grid,
        &order,
        &face_terms,
        &exchanges,
        &stages,
        60.0,
    )
    .unwrap();
    let (matrix, rhs) = balance.assemble(&stages, &storage).unwrap();
    assert_eq!(
        matrix.pattern.row_ptr,
        first.ia.iter().map(|x| x - 1).collect::<Vec<_>>()
    );
    assert_eq!(
        matrix.pattern.col_idx,
        first.ja.iter().map(|x| x - 1).collect::<Vec<_>>()
    );
    assert_eq!(
        matrix.values[..3]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        first.a[..3].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(rhs[0].to_bits(), first.b[0].to_bits());
}

#[cfg(feature = "faer")]
#[test]
#[ignore = "requires the Hager p06 FV bundle and first accepted step trace"]
fn advance_hager_pool_with_computed_startup() {
    use fast_unsteady_fv1d::{
        DefaultSolver, boundary,
        clock::Schedule,
        continuity::IterationLimits,
        step::{LateralStep, WetStep, WetStepState},
    };
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let bundle = Bundle::open(&path("FAST_UNSTEADY_Q1D_HAGER_BUNDLE"), None).unwrap();
    let capture = std::fs::read(path("FAST_UNSTEADY_Q1D_HAGER_ACCEPTED")).unwrap();
    let expected: Vec<f64> = serde_json::from_slice(&capture).unwrap();
    let grid = attach_lateral_pool(&bundle, Grid::read(&bundle.h5).unwrap()).unwrap();
    let geometry =
        XGeometry::read_with_lateral(&bundle.summary.execution_sidecar.path, true).unwrap();
    let boundaries = boundary::read(&bundle.h5, &grid).unwrap();
    let weir = HagerWeir::read(&bundle).unwrap();
    let (profile, _) = weir
        .computed_profile(&bundle, grid.initial_pool_stage_ft().unwrap() as f32)
        .unwrap();
    let z: Vec<_> = profile.elevation_ft.iter().map(|&z| z as f32).collect();
    let q: Vec<_> = profile.discharge_cfs.iter().map(|&q| q as f32).collect();
    let energy = weir.starting_energy_heads(&geometry, &z, &q).unwrap();
    let previous = WetStepState::starting(
        profile.cell_stages(&grid).unwrap(),
        profile.velocities_ft_s(&grid).unwrap(),
    );
    let step = WetStep {
        grid: &grid,
        geometry: &geometry,
        boundaries: &boundaries,
        iteration: IterationLimits::read(&bundle.summary).unwrap(),
        gravity_ft_s2: 32.174,
    };
    let mut solver = DefaultSolver::default();
    step.prepare_solver(&mut solver).unwrap();
    let time = Schedule::read(&bundle.summary)
        .unwrap()
        .steps()
        .next()
        .unwrap();
    let solution = step
        .advance_with_pool(
            &mut solver,
            &previous,
            time.dt_seconds,
            time.elapsed_hours,
            Some(LateralStep {
                weir: &weir,
                starting_face_stage_ft: &z,
                starting_energy_heads_ft: &energy,
            }),
        )
        .unwrap();
    assert_eq!(solution.state.cell_stage_ft.len(), expected.len());
    let error = solution
        .state
        .cell_stage_ft
        .iter()
        .zip(&expected)
        .map(|(&actual, &native)| (actual - native).abs())
        .fold(0.0, f64::max);
    assert!(
        error < 1e-10,
        "max stage error {error} ft, {} passes, Rust {:?}",
        solution.passes,
        solution.state.cell_stage_ft
    );
    assert_eq!(solution.passes, 2);
    let native = H5::open(&path("FAST_UNSTEADY_Q1D_HAGER_NATIVE")).unwrap();
    let (shape, cells) = native
        .f32_array("Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Cross Sections/Cells")
        .unwrap();
    let width = shape[1] as usize;
    let mut state = previous;
    for (index, time) in Schedule::read(&bundle.summary)
        .unwrap()
        .steps()
        .take(120)
        .enumerate()
    {
        let solution = step
            .advance_with_pool(
                &mut solver,
                &state,
                time.dt_seconds,
                time.elapsed_hours,
                Some(LateralStep {
                    weir: &weir,
                    starting_face_stage_ft: &z,
                    starting_energy_heads_ft: &energy,
                }),
            )
            .unwrap_or_else(|error| panic!("step {}: {error}", index + 1));
        state = solution.state;
        if (index + 1).is_multiple_of(60) {
            let row = (index + 1) / 60;
            let expected = &cells[row * width..];
            let differences: Vec<_> = state
                .cell_stage_ft
                .iter()
                .zip(expected)
                .enumerate()
                .filter_map(|(i, (&actual, &native))| {
                    let actual = actual as f32;
                    (actual.to_bits() != native.to_bits()).then_some((i, actual, native))
                })
                .collect();
            assert!(differences.is_empty(), "row {row}: {differences:?}");
        }
    }
}
