//! Two-mesh connection layout against a one-core Windows HEC-RAS 7.0.2 BaldEagle p18 run.

use fast_unsteady_2d::geometry::Geometry;
use fast_unsteady_2d::mesh_connection::MeshConnection;
use fast_unsteady_bundle::{Bundle, hdf::H5};
use std::path::PathBuf;

const DAM: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/SA 2D Area Conn/Dam";

fn ints(h: &H5, path: &str) -> Vec<usize> {
    h.i32_array(&format!("{DAM}/{path}"))
        .unwrap()
        .1
        .into_iter()
        .map(|v| v as usize)
        .collect()
}

fn reals(h: &H5, path: &str) -> Vec<u32> {
    h.f32_array(&format!("{DAM}/{path}"))
        .unwrap()
        .1
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn text_cells(h: &H5, path: &str) -> Vec<usize> {
    let raw = h
        .dataset(&format!("{DAM}/{path}"))
        .unwrap()
        .unwrap()
        .read_raw_bytes()
        .unwrap();
    raw.chunks(10)
        .map(|item| String::from_utf8_lossy(item).trim().parse().unwrap())
        .collect()
}

#[test]
fn bald_eagle_p18_dam_layout() {
    let Some(cases) = std::env::var_os("FAST_UNSTEADY_BE_MESH_LINK_CASES").map(PathBuf::from)
    else {
        eprintln!("skipping p18 connection layout: set FAST_UNSTEADY_BE_MESH_LINK_CASES");
        return;
    };
    let bundle = Bundle::open(&cases.join("BE18/pre/BaldEagleDamBrk.p18.tmp.hdf"), None).unwrap();
    let native = H5::open(&cases.join("BE18/c1/BaldEagleDamBrk.p18.hdf")).unwrap();
    let geometry = Geometry::from_bundle(&bundle).unwrap();
    let links = MeshConnection::read_all(&bundle, &geometry).unwrap();
    assert_eq!(links.len(), 1);
    let dam = &links[0];
    assert_eq!(dam.name, "Dam");
    assert_eq!(
        dam.headwater.face_points,
        ints(&native, "Geometric Info/Headwater Face Points")
    );
    assert_eq!(
        dam.tailwater.face_points,
        ints(&native, "Geometric Info/Tailwater Face Points")
    );
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&dam.headwater.stations),
        reals(&native, "Geometric Info/Headwater Face Points Stations")
    );
    assert_eq!(
        bits(&dam.tailwater.stations),
        reals(&native, "Geometric Info/Tailwater Face Points Stations")
    );
    assert_eq!(dam.headwater.cells, ints(&native, "Headwater Cells"));
    assert_eq!(dam.tailwater.cells, ints(&native, "Tailwater Cells"));
    assert_eq!(
        bits(&dam.segment_stations),
        reals(&native, "HW TW Segments/HW TW Station")
    );
    let [hw, tw]: [Vec<usize>; 2] =
        [0, 1].map(|side| dam.segment_cells.iter().map(|cells| cells[side]).collect());
    assert_eq!(hw, text_cells(&native, "HW TW Segments/Headwater Cells"));
    assert_eq!(tw, text_cells(&native, "HW TW Segments/Tailwater Cells"));
    assert_eq!(dam.gates.len(), 1);
    let gate = &dam.gates[0];
    let path = format!("Geometric Info/Gates and Culverts/{}", gate.name);
    let [hw, tw]: [Vec<usize>; 2] = [
        gate.openings.iter().map(|o| o.headwater_cell).collect(),
        gate.openings.iter().map(|o| o.tailwater_cell).collect(),
    ];
    assert_eq!(hw, ints(&native, &format!("{path}/Gate CL Cell HW")));
    assert_eq!(tw, ints(&native, &format!("{path}/Gate CL Cell TW")));
}
