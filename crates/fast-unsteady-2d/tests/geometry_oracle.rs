//! Native geometry fixture lives outside the checkout.

use fast_unsteady_2d::geometry::Geometry;
use std::path::Path;

#[test]
fn bald_eagle_p19_geometry() {
    let Some(path) = std::env::var_os("FAST_UNSTEADY_BE19_HDF") else {
        eprintln!("skipping: set FAST_UNSTEADY_BE19_HDF to the validation host 7.0.2 fixture");
        return;
    };
    let geometry = Geometry::open(Path::new(&path)).unwrap();
    assert_eq!(geometry.areas.len(), 1);
    let area = &geometry.areas[0];
    assert_eq!(area.name, "BaldEagleCr");
    let mesh = &area.mesh;
    assert_eq!(mesh.physical_cell_count, 3439);
    assert_eq!(mesh.cells.len(), 4026);
    assert_eq!(mesh.faces.len(), 7461);
    assert_eq!(mesh.face_points.len(), 4023);
    assert_eq!(mesh.boundary_cell(2), Some((304, 1)));
    assert_eq!(mesh.boundary_cell(0), None);
    assert_eq!(area.tables.cell_volume.curve(0).len(), 86);
    assert!(area.tables.cell_volume.curve(3439).is_empty());
    assert_eq!(area.tables.face_area.curve(0).len(), 12);
}

#[cfg(feature = "faer")]
#[test]
fn chippewa_presolve_bundle_and_native_topology() {
    use fast_unsteady_2d::{boundary, dw};
    use fast_unsteady_bundle::Bundle;
    let Some(path) = std::env::var_os("FAST_UNSTEADY_CHIPPEWA_BUNDLE") else {
        eprintln!("skipping: set FAST_UNSTEADY_CHIPPEWA_BUNDLE to the validation host fixture");
        return;
    };
    let bundle = Bundle::open(Path::new(&path), None).unwrap();
    let geometry = Geometry::from_bundle(&bundle).unwrap();
    let area = &geometry.areas[0];
    let mesh = &area.mesh;
    assert_eq!(
        (mesh.physical_cell_count, mesh.cells.len(), mesh.faces.len()),
        (354, 433, 814)
    );
    let solver = dw::DiffusionWave::new(area, dw::faer_solver()).unwrap();
    assert_eq!(solver.pattern().nnz(), 1089);
    assert_eq!(&solver.pattern().col_idx[..6], &[0, 1, 270, 336, 341, 344]);
    let boundaries = boundary::read(&bundle, &geometry).unwrap();
    let [upstream, downstream] = boundaries[0].as_slice() else {
        panic!("expected two BC lines");
    };
    assert_eq!(upstream.name, "Upstream");
    assert_eq!(downstream.name, "Downstream");
    assert_eq!(upstream.faces.len(), 5);
    assert_eq!(downstream.faces.len(), 8);
    if let boundary::BoundaryKind::Flow { series, .. } = &upstream.kind {
        assert_eq!(series.at(0.0), f64::from(18093.43_f32));
    } else {
        panic!("expected flow hydrograph");
    }
}
