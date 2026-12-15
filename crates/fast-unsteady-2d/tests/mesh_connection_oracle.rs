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

/// Supplementary 7.0.1 archaeology — not a parity gate.
/// The 49 `lw_weir_` pieces of every step: start, end and crest elevations, from the Linux
/// 7.0.1 one-core p18 trace (validation job 78986, steps 12392-12396; all three steps agree).
const NATIVE_PIECES: [[u32; 4]; 49] = [
    [0x00000000, 0x437d03d8, 0x442ac000, 0x442ac000],
    [0x437d03d8, 0x440095c3, 0x442ac000, 0x442ac000],
    [0x440095c3, 0x445440a4, 0x442ac000, 0x442ac000],
    [0x445440a4, 0x4465cdc3, 0x442ac000, 0x442ac000],
    [0x4465cdc3, 0x4493f5c3, 0x442ac000, 0x442ac000],
    [0x4493f5c3, 0x44c28148, 0x442ac000, 0x442ac000],
    [0x44c28148, 0x44e5cdc3, 0x442ac000, 0x442ac000],
    [0x44e5cdc3, 0x44ed030a, 0x442ac000, 0x442ac000],
    [0x44ed030a, 0x44f10ccd, 0x442ac000, 0x442ac000],
    [0x44f10ccd, 0x44f43852, 0x442ac000, 0x442ac000],
    [0x44f43852, 0x45096a66, 0x442ac000, 0x442ac000],
    [0x45096a66, 0x450ca000, 0x442ac000, 0x442ac000],
    [0x450ca000, 0x450ca000, 0x442ac000, 0x44244000],
    [0x450ca000, 0x45096a66, 0x44244000, 0x44244000],
    [0x45096a66, 0x451a4e66, 0x44244000, 0x44244000],
    [0x451a4e66, 0x4529fa8f, 0x44244000, 0x44244000],
    [0x4529fa8f, 0x45322000, 0x44244000, 0x44244000],
    [0x45322000, 0x45322000, 0x44244000, 0x442ac000],
    [0x45322000, 0x45346ef6, 0x442ac000, 0x442ac000],
    [0x45346ef6, 0x4539bc29, 0x442ac000, 0x442ac000],
    [0x4539bc29, 0x45497dc3, 0x442ac000, 0x442ac000],
    [0x45497dc3, 0x454e8f85, 0x442ac000, 0x442ac000],
    [0x454e8f85, 0x4555b5ec, 0x442ac000, 0x442ac000],
    [0x4555b5ec, 0x4561ee14, 0x442ac000, 0x442ac000],
    [0x4561ee14, 0x4566e8a4, 0x442ac000, 0x442ac000],
    [0x4566e8a4, 0x45679e7a, 0x442ac000, 0x442ac000],
    [0x45679e7a, 0x456d4ee1, 0x442ac000, 0x442ac000],
    [0x456d4ee1, 0x457f41c3, 0x442ac000, 0x442ac000],
    [0x457f41c3, 0x458071c2, 0x442ac000, 0x442ac000],
    [0x458071c2, 0x458a3c14, 0x442ac000, 0x442ac000],
    [0x458a3c14, 0x458ac47b, 0x442ac000, 0x442ac000],
    [0x458ac47b, 0x458e62d7, 0x442ac000, 0x442ac000],
    [0x458e62d7, 0x4592899a, 0x442ac000, 0x442ac000],
    [0x4592899a, 0x4595e814, 0x442ac000, 0x442ac000],
    [0x4595e814, 0x459ec4f6, 0x442ac000, 0x442ac000],
    [0x459ec4f6, 0x45a0f63d, 0x442ac000, 0x442ac000],
    [0x45a0f63d, 0x45ab0052, 0x442ac000, 0x442ac000],
    [0x45ab0052, 0x45ac0466, 0x442ac000, 0x442ac000],
    [0x45ac0466, 0x45b60fa4, 0x442ac000, 0x442ac000],
    [0x45b60fa4, 0x45b7127a, 0x442ac000, 0x442ac000],
    [0x45b7127a, 0x45c11ef6, 0x442ac000, 0x442ac000],
    [0x45c11ef6, 0x45c2208f, 0x442ac000, 0x442ac000],
    [0x45c2208f, 0x45cc2c48, 0x442ac000, 0x442ac000],
    [0x45cc2c48, 0x45cd2ea4, 0x442ac000, 0x442ac000],
    [0x45cd2ea4, 0x45d7399a, 0x442ac000, 0x442ac000],
    [0x45d7399a, 0x45d83cb8, 0x442ac000, 0x442ac000],
    [0x45d83cb8, 0x45e10200, 0x442ac000, 0x442ac000],
    [0x45e10200, 0x45e31c85, 0x442ac000, 0x442ac000],
    [0x45e31c85, 0x45e88000, 0x442ac000, 0x442ac000],
];

#[test]
#[ignore = "supplementary 7.0.1 archaeology"]
fn bald_eagle_p18_crest_pieces() {
    let Some(cases) = std::env::var_os("FAST_UNSTEADY_BE_MESH_LINK_CASES").map(PathBuf::from)
    else {
        eprintln!("skipping p18 crest pieces: set FAST_UNSTEADY_BE_MESH_LINK_CASES");
        return;
    };
    let bundle = Bundle::open(&cases.join("BE18/pre/BaldEagleDamBrk.p18.tmp.hdf"), None).unwrap();
    let geometry = Geometry::from_bundle(&bundle).unwrap();
    let links = MeshConnection::read_all(&bundle, &geometry).unwrap();
    let pieces: Vec<[u32; 4]> = links[0]
        .crest_pieces()
        .unwrap()
        .iter()
        .map(|p| [p.start, p.end, p.crest[0], p.crest[1]].map(f32::to_bits))
        .collect();
    assert_eq!(pieces, NATIVE_PIECES);
}
