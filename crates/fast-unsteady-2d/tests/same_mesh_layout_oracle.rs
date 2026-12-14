//! Same-mesh connection layout against native's own connection outputs (design C, gate C1).
//!
//! Set `FAST_UNSTEADY_BE_MESH_LINK_CASES` to the retained BaldEagle cases root
//! (`BE03/{pre,c1}`: Sayers Dam with one sluice gate group; `BE04/{pre,c1}`: three levees in the
//! same mesh). The layout read from the preprocessed bundle must equal, bitwise, what native wrote
//! under `2D Hyd Conn/<name>` of the computed plan.

use fast_unsteady_2d::geometry::Geometry;
use fast_unsteady_2d::same_mesh_layout::SameMeshLayout;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::hdf::H5;
use std::path::PathBuf;

const BASE: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas";

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn ints(values: &[usize]) -> Vec<i32> {
    values.iter().map(|&v| i32::try_from(v).unwrap()).collect()
}

#[test]
fn retained_bald_eagle_layouts_match_native_outputs() {
    let Some(cases) = std::env::var_os("FAST_UNSTEADY_BE_MESH_LINK_CASES").map(PathBuf::from)
    else {
        eprintln!("skipping same-mesh layout cases: set FAST_UNSTEADY_BE_MESH_LINK_CASES");
        return;
    };
    for (plan, names, gated) in [
        ("03", &["Sayers Dam"][..], true),
        (
            "04",
            &["Lower Levee", "Middle Levee", "Upper Levee"][..],
            false,
        ),
    ] {
        let case = cases.join(format!("BE{plan}"));
        let bundle = Bundle::open(
            &case
                .join("pre")
                .join(format!("BaldEagleDamBrk.p{plan}.tmp.hdf")),
            None,
        )
        .unwrap();
        let geometry = Geometry::read(&bundle.h5).unwrap();
        let layouts = SameMeshLayout::read_all(&bundle, &geometry).unwrap();
        let read: Vec<_> = layouts.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(read, names, "p{plan}");
        let native =
            H5::open(&case.join("c1").join(format!("BaldEagleDamBrk.p{plan}.hdf"))).unwrap();
        for layout in &layouts {
            let area = &geometry.areas[layout.area].name;
            let root = format!("{BASE}/{area}/2D Hyd Conn/{}", layout.name);
            let info = format!("{root}/Geometric Info");
            let ctx = format!("p{plan} {}", layout.name);

            let pointer = native.attrs(&root).unwrap()["Node Pointer"]
                .as_i64()
                .unwrap();
            assert_eq!(
                i64::from(layout.node_pointer),
                pointer,
                "{ctx}: node pointer"
            );
            let start = native
                .attrs(&format!("{root}/Structure Variables"))
                .unwrap()["Starting Weir Sta"]
                .as_f64()
                .unwrap() as f32;
            assert_eq!(
                layout.starting_station().to_bits(),
                start.to_bits(),
                "{ctx}: start"
            );

            let points = ints(&layout.face_points);
            let stations = bits(&layout.output_stations());
            for side in ["Headwater", "Tailwater"] {
                let (_, p) = native
                    .i32_array(&format!("{info}/{side} Face Points"))
                    .unwrap();
                assert_eq!(points, p, "{ctx}: {side} face points");
                let (_, s) = native
                    .f32_array(&format!("{info}/{side} Face Points Stations"))
                    .unwrap();
                assert_eq!(stations, bits(&s), "{ctx}: {side} face-point stations");
            }
            let (_, s) = native
                .f32_array(&format!("{root}/HW TW Segments/HW TW Station"))
                .unwrap();
            assert_eq!(stations, bits(&s), "{ctx}: HW TW Station");
            let (_, hw) = native
                .i32_array(&format!("{root}/Headwater Cells"))
                .unwrap();
            let (_, tw) = native
                .i32_array(&format!("{root}/Tailwater Cells"))
                .unwrap();
            assert_eq!(ints(&layout.headwater_cells), hw, "{ctx}: headwater cells");
            assert_eq!(ints(&layout.tailwater_cells), tw, "{ctx}: tailwater cells");
            assert_eq!(layout.faces.len() + 1, layout.face_points.len(), "{ctx}");

            assert_eq!(layout.gates.is_empty(), !gated, "{ctx}: gate groups");
            for gate in &layout.gates {
                let cells = format!("{info}/Gates and Culverts/{}", gate.name);
                let (_, hw) = native
                    .i32_array(&format!("{cells}/Gate CL Cell HW"))
                    .unwrap();
                let (_, tw) = native
                    .i32_array(&format!("{cells}/Gate CL Cell TW"))
                    .unwrap();
                let read_hw: Vec<_> = gate.openings.iter().map(|o| o.headwater_cell).collect();
                let read_tw: Vec<_> = gate.openings.iter().map(|o| o.tailwater_cell).collect();
                assert_eq!(ints(&read_hw), hw, "{ctx}: {} HW cells", gate.name);
                assert_eq!(ints(&read_tw), tw, "{ctx}: {} TW cells", gate.name);
            }
        }
    }
}
