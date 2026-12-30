//! The first output row of fixed-step diffusion-wave plans against their native HEC-RAS 7.0.2
//! results: the stage and flow of every boundary line and of each of its faces, the mesh water
//! surface, and `Face Flow` and `Face Water Surface` where the native holds them.
//!
//! `FAST_UNSTEADY_FIRST_ROW_CASES` lists the cases as `bundle|native`, separated by `;`: a
//! pre-solve bundle and the native result of the same plan. The run stops at the first output
//! interval. A useful set is a dry start with flow and stage lines, and a warmed-up start with a
//! stage line that carries flow and additional output variables.

#![cfg(feature = "faer")]

use fast_unsteady_2d::{additional_outputs::AdditionalOutputs, dw, model::Model};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_results::twod::DssIntervals;
use std::path::Path;

const BASE: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas";
/// Two float32 steps at 1,000 ft.
const STAGE_TOLERANCE_FT: f32 = 1.3e-4;
/// A tenth of the L2 limit: a few interior faces are 0.0006 ft off on this row.
const SECTION_TOLERANCE_FT: f32 = 1e-3;
const FLOW_TOLERANCE: f32 = 5e-5;

#[test]
fn the_first_row_matches_native() {
    let Ok(cases) = std::env::var("FAST_UNSTEADY_FIRST_ROW_CASES") else {
        eprintln!("skipping the first-row oracle: set FAST_UNSTEADY_FIRST_ROW_CASES");
        return;
    };
    for case in cases.split(';').filter(|case| !case.trim().is_empty()) {
        let (bundle, native) = case.trim().split_once('|').expect("bundle|native");
        check(Path::new(bundle), Path::new(native));
    }
}

fn check(bundle: &Path, native: &Path) {
    let label = bundle.display();
    let bundle = Bundle::open(bundle, None).unwrap();
    let native = H5::open(native).unwrap();
    let mut model = Model::read(&bundle)
        .unwrap()
        .with_additional_outputs(AdditionalOutputs {
            face_flow: true,
            face_water_surface: true,
            ..Default::default()
        });
    let dss = DssIntervals::read(&bundle, model.base_step_seconds()).unwrap();
    model.end = model.end.min(model.start + model.output_seconds);
    let output = model
        .run_fixed_step_outputs(dw::faer_solver, dss.hydrograph_seconds)
        .unwrap();
    for (area, result) in model.geometry.areas.iter().zip(&output.areas) {
        let root = format!("{BASE}/{}", area.name);
        let row = |dataset: &str, width: usize| -> Option<Vec<f32>> {
            let (_, values) = native.f32_array(&format!("{root}/{dataset}")).ok()?;
            Some(values[..width].to_vec())
        };
        let near = |dataset: &str, actual: &[f32], tolerance: f32| {
            let Some(expected) = row(dataset, actual.len()) else {
                return false;
            };
            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - e).abs() <= tolerance || a.is_nan() && e.is_nan(),
                    "{label}: {dataset}, column {i}: {a} against {e}"
                );
            }
            true
        };
        for line in &result.boundaries {
            let faces = line.face_ids.len();
            let name = format!("Boundary Conditions/{}", line.name);
            let stages = format!("{name} - Stage per Face");
            assert!(near(
                &stages,
                &line.base.stages[..faces],
                STAGE_TOLERANCE_FT
            ));
            let flows = &line.base.flows[..faces];
            let peak = flows.iter().fold(1.0_f32, |m, q| m.max(q.abs()));
            let per_face = format!("{name} - Flow per Face");
            assert!(near(&per_face, flows, FLOW_TOLERANCE * peak));
            let [stage, flow] = line.base.total[0];
            let expected = row(&name, 2).expect("a boundary line table");
            assert!((stage - expected[0]).abs() <= STAGE_TOLERANCE_FT, "{name}");
            assert!((flow - expected[1]).abs() <= FLOW_TOLERANCE * peak * faces as f32);
        }
        let cells = result.cell_count;
        let water = &result.water_surface[..cells];
        assert!(near("Water Surface", water, STAGE_TOLERANCE_FT));
        let faces = result.face_count;
        let flows = &result.face_flow[..faces];
        let peak = flows.iter().fold(1.0_f32, |m, q| m.max(q.abs()));
        let graded = near("Face Flow", flows, FLOW_TOLERANCE * peak);
        let stages = &result.face_water_surface[..faces];
        let sections = near("Face Water Surface", stages, SECTION_TOLERANCE_FT);
        eprintln!("{label}: first row matches (Face Flow {graded}, sections {sections})");
    }
}
