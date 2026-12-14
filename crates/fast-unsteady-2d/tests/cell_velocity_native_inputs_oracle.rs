//! The Cell Velocity rule fed the p06 native's own face values.
//!
//! Set `FAST_UNSTEADY_CV_NATIVE` to the one-core 7.0.2 p06 result HDF (it carries its geometry,
//! `Face Velocity`, `Face Flow`, `Face Water Surface` and the native `Cell Velocity`).
//! `FAST_UNSTEADY_CV_ROWS` is a comma list of rows (default `1,100,360,720`) or `all`.
//!
//! The native outputs are binary32, so the weights have to be rebuilt from them. Two ways, both
//! counted per row (cells within the reference tolerance in both components, then the same cells with a
//! purely relative 2e-6, then bitwise). The reference tolerance is `|a - b| <= 2e-6 * max(1, |b|)`, which is
//! an absolute 2e-6 ft/s below 1 ft/s:
//!
//! * `flow/velocity` (the gate): the weight of a moving face is `|Face Flow / Face Velocity|` and
//!   the weight of a face at rest is the engine's own face table area at the native
//!   `Face Water Surface`. This is the reference method, free of the binary32 rounding of the stage.
//! * `table` (reported only): the engine's table area at the binary32 `Face Water Surface` for
//!   every face. A stage rounded by up to 3.5e-5 ft moves a shallow face's area by more than
//!   2e-6 relative, so this variant misses cells the rule itself would get right.
//!
//! The test prints the misses and the status of the cells the reference test left open; it does not tune
//! anything. The reference counts for the same rows (18,066 cells with at least three faces) are the floor:
//! 18,066, 18,063, 18,054 and 18,063 at rows 1, 100, 360 and 720.

use fast_unsteady_2d::cell_velocity::{cell_velocity_of, wetted_face_area};
use fast_unsteady_2d::geometry::Geometry;
use fast_unsteady_bundle::hdf::H5;
use std::path::Path;

const BASE: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
/// The cells the rule leaves open.
const WATCH: [usize; 6] = [6507, 13249, 13288, 5474, 6858, 17740];

#[test]
fn p06_native_face_values_give_the_native_cell_velocity() {
    let Some(native) = std::env::var_os("FAST_UNSTEADY_CV_NATIVE") else {
        eprintln!("skipping cell-velocity oracle: set FAST_UNSTEADY_CV_NATIVE");
        return;
    };
    let h5 = H5::open(Path::new(&native)).unwrap();
    let geometry = Geometry::read(&h5).unwrap();
    let area = &geometry.areas[0];
    let mesh = &area.mesh;
    let root = format!("{BASE}/2D Flow Areas/{}", area.name);
    let (shape, velocity) = h5.f32_array(&format!("{root}/Face Velocity")).unwrap();
    let (_, stage) = h5.f32_array(&format!("{root}/Face Water Surface")).unwrap();
    let (_, flow) = h5.f32_array(&format!("{root}/Face Flow")).unwrap();
    let (cell_shape, native_x) = h5
        .f32_array(&format!("{root}/Cell Velocity - Velocity X"))
        .unwrap();
    let (_, native_y) = h5
        .f32_array(&format!("{root}/Cell Velocity - Velocity Y"))
        .unwrap();
    let (rows, faces, cells) = (shape[0] as usize, shape[1] as usize, cell_shape[1] as usize);
    assert_eq!(faces, mesh.faces.len());
    assert_eq!(cells, mesh.cells.len());
    let selected: Vec<usize> = match std::env::var("FAST_UNSTEADY_CV_ROWS").as_deref() {
        Ok("all") => (0..rows).collect(),
        Ok(list) => list.split(',').map(|r| r.trim().parse().unwrap()).collect(),
        Err(_) => vec![1, 100, 360, 720],
    };
    let reference_floor = |row: usize| match row {
        1 => 18_066,
        100 => 18_063,
        360 => 18_054,
        720 => 18_063,
        _ => 0,
    };
    let mut failures = Vec::new();
    for row in selected {
        let face_velocity: Vec<f64> = (0..faces)
            .map(|f| f64::from(velocity[row * faces + f]))
            .collect();
        let table_area: Vec<f64> = (0..faces)
            .map(|f| wetted_face_area(area, f, f64::from(stage[row * faces + f])))
            .collect();
        let ratio_area: Vec<f64> = (0..faces)
            .map(|f| {
                let v = velocity[row * faces + f];
                if v == 0.0 {
                    table_area[f]
                } else {
                    (f64::from(flow[row * faces + f]) / f64::from(v)).abs()
                }
            })
            .collect();
        let mut line = String::new();
        let mut gate_matched = 0;
        for (label, face_area) in [("flow/velocity", &ratio_area), ("table", &table_area)] {
            let (mut eligible, mut matched, mut strict, mut bitwise) = (0, 0, 0, 0);
            let mut missed = Vec::new();
            for cell in 0..mesh.physical_cell_count {
                if mesh.cell_faces(cell).len() < 3 {
                    continue;
                }
                eligible += 1;
                let [x, y] = cell_velocity_of(mesh, cell, &face_velocity, face_area);
                let (x, y) = (x as f32, y as f32);
                let (nx, ny) = (native_x[row * cells + cell], native_y[row * cells + cell]);
                // the reference tolerance: 2e-6 of the native value above 1 ft/s, 2e-6 ft/s below it.
                let close = |a: f32, b: f32| (a - b).abs() <= 2e-6 * b.abs().max(1.0);
                let tight = |a: f32, b: f32| (a - b).abs() <= 2e-6 * a.abs().max(b.abs());
                strict += usize::from(tight(x, nx) && tight(y, ny));
                if close(x, nx) && close(y, ny) {
                    matched += 1;
                    if x.to_bits() == nx.to_bits() && y.to_bits() == ny.to_bits() {
                        bitwise += 1;
                    }
                } else {
                    missed.push(cell);
                }
            }
            let watch: Vec<_> = WATCH.iter().map(|c| (*c, missed.contains(c))).collect();
            line += &format!(
                "\n  {label}: {matched} of {eligible} cells within the reference 2e-6, {strict} within 2e-6 \
                 relative, {bitwise} bitwise; \
                 misses {:?}; watch list (cell, missed) {watch:?}",
                &missed[..missed.len().min(40)]
            );
            if label == "flow/velocity" {
                gate_matched = matched;
            }
        }
        eprintln!("row {row}:{line}");
        let matched = gate_matched;
        if matched < reference_floor(row) {
            failures.push(format!(
                "row {row}: {matched} < the reference {}",
                reference_floor(row)
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
