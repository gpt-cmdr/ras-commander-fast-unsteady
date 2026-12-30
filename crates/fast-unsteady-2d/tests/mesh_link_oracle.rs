//! Route BaldEagle p18 (two DW meshes joined by the gated ogee connection `Dam`) against the
//! one-core Windows HEC-RAS 7.0.2 run. Qualified so far: the gate discharge of every row before
//! the spillway first wets (row 346), the weir discharge of the first ten wetted rows, and both
//! meshes' starting water surfaces. The result tree is written when `FAST_UNSTEADY_BE18_OUT` is
//! set.

#![cfg(feature = "faer")]

use fast_unsteady_2d::{dw, model::Model};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_results::twod::DssIntervals;
use std::path::PathBuf;
use std::time::Instant;

#[test]
fn bald_eagle_p18_two_mesh_run() {
    let Some(cases) = std::env::var_os("FAST_UNSTEADY_BE_MESH_LINK_CASES").map(PathBuf::from)
    else {
        eprintln!("skipping p18 run: set FAST_UNSTEADY_BE_MESH_LINK_CASES");
        return;
    };
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    let bundle = Bundle::open(&cases.join("BE18/pre/BaldEagleDamBrk.p18.tmp.hdf"), None).unwrap();
    let native = H5::open(&cases.join("BE18/c1/BaldEagleDamBrk.p18.hdf")).unwrap();
    let mut model = Model::read(&bundle).unwrap();
    if let Ok(hours) = std::env::var("FAST_UNSTEADY_BE18_HOURS") {
        model.end = model
            .end
            .min(model.start + hours.parse::<i64>().unwrap() * 3600);
    }
    let solver = match std::env::var("FAST_UNSTEADY_DW_TRIAL_BACKEND").as_deref() {
        #[cfg(feature = "mkl-link")]
        Ok("mkl") => dw::mkl_solver,
        Ok("faer") | Err(std::env::VarError::NotPresent) => dw::faer_solver,
        other => panic!("unsupported p18 backend {other:?}"),
    };
    let start = Instant::now();
    let dss = DssIntervals::read(&bundle, model.base_step_seconds()).unwrap();
    let out = model
        .run_fixed_step_outputs(solver, dss.hydrograph_seconds)
        .unwrap();
    eprintln!("p18 engine wall {:.3} s", start.elapsed().as_secs_f64());
    let base = "Results/Unsteady/Output/Output Blocks/Base Output";
    let (_, structure) = native
        .f32_array(&format!(
            "{base}/Unsteady Time Series/SA 2D Area Conn/Dam/Structure Variables"
        ))
        .unwrap();
    let onset = 346.min(out.mesh_links.len());
    for (row, links) in out.mesh_links[..onset].iter().enumerate() {
        let (exchange, _) = &links[0];
        let native_gate = structure[row * 5 + 4];
        assert_eq!(exchange.weir_cfs, 0.0, "row {row} weir");
        // Bitwise until the one-ulp reservoir drift reaches the gate cell at row 44.
        if row < 44 {
            assert_eq!(
                exchange.gate_cfs.to_bits(),
                native_gate.to_bits(),
                "row {row} gate flow {} vs native {native_gate}",
                exchange.gate_cfs
            );
        } else {
            assert!(
                (exchange.gate_cfs - native_gate).abs() <= 1e-5 * native_gate,
                "row {row} gate flow {} vs native {native_gate}",
                exchange.gate_cfs
            );
        }
    }
    // Spillway onset: the sloped headwater lines give the native weir flow bitwise.
    for (row, links) in out.mesh_links.iter().enumerate().skip(346).take(10) {
        let (exchange, _) = &links[0];
        let native_weir = structure[row * 5 + 1];
        assert_eq!(
            exchange.weir_cfs.to_bits(),
            native_weir.to_bits(),
            "row {row} weir flow {} vs native {native_weir}",
            exchange.weir_cfs
        );
    }
    if let Some(dump) = std::env::var_os("FAST_UNSTEADY_BE18_DUMP") {
        // Per-row wetted pieces for fitting the reported weir variables.
        let mut text = String::new();
        for (row, links) in out.mesh_links.iter().enumerate() {
            for wet in &links[0].0.pieces {
                text += &format!(
                    "{row} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}
",
                    wet.piece.start,
                    wet.piece.end,
                    wet.piece.crest[0],
                    wet.discharge,
                    wet.stations[0],
                    wet.stations[1],
                    wet.water[0],
                    wet.water[1],
                    wet.mean_head,
                    wet.mean_tail,
                    wet.tail[0],
                    wet.tail[1]
                );
            }
        }
        std::fs::write(dump, text).unwrap();
    }
    let Some(out_path) = std::env::var_os("FAST_UNSTEADY_BE18_OUT") else {
        return;
    };
    let tree = model.fixed_step_result_tree(&bundle, &out).unwrap();
    let mut image =
        fast_unsteady_h5::image::read_image_passthrough(&bundle.summary.hdf, &["Results"]).unwrap();
    tree.apply(&mut image);
    fast_unsteady_h5::write_new(&image, std::path::Path::new(&out_path)).unwrap();
}
