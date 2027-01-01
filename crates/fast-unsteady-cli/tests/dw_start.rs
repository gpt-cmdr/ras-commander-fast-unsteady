//! Bit patterns in the unstepped 2D record and the first dry steps (issue #5).
#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{Scratch, plan, text, write_plan};
use fast_unsteady_bundle::hdf::H5;

const BLOCKS: &str = "Results/Unsteady/Output/Output Blocks";

#[test]
fn fresh_areas_report_no_extreme_cell_and_dry_dw_steps_keep_positive_zero() {
    let scratch = Scratch::new("dw-dry-start");
    for (name, wet, elm) in [
        ("dry", false, false),
        ("pool", true, false),
        ("warm", true, false),
        ("elm", false, true),
    ] {
        let dir = scratch.path(name);
        let mut file = plan(&[0., 0., 0., 50., 50., 0., 0.]);
        let warm = name == "warm";
        if warm {
            channel::set(
                &mut file,
                channel::PARAMETERS,
                fast_unsteady_h5::build::attr_i32("1D-2D Number of Warmup Steps", 2),
            );
        }
        if elm {
            channel::swe(&mut file);
        }
        // Put the inlet inverts above the bed so row 0 distinguishes a cell
        // stage from a face stage. Each inlet has three rows in its area table.
        if !elm {
            for (suffix, width, rows) in [
                ("Faces Minimum Elevation", 4, 2),
                ("Faces Area Elevation Values", 16, 6),
            ] {
                let table = file
                    .datasets
                    .iter_mut()
                    .find(|d| d.name.ends_with(suffix))
                    .unwrap();
                for row in table.data.chunks_exact_mut(width).take(rows) {
                    let z = f32::from_le_bytes(row[..4].try_into().unwrap());
                    row[..4].copy_from_slice(&(z + 0.25).to_le_bytes());
                }
            }
        }
        let input = write_plan(&dir, &file);
        if wet {
            let path = dir.join("Channel.b01");
            let header = std::fs::read_to_string(&path).unwrap();
            std::fs::write(path, header.replace("3.1E+38", "101")).unwrap();
        }
        let result = dir.join("result.hdf");
        let mut command = common::cli();
        command.args([
            "solve",
            text(&input),
            "--out",
            text(&result),
            "--solver",
            "faer",
        ]);
        if elm {
            command.args(["--allow-unqualified-feature", channel::SWE_KEY]);
        }
        let done = command.output().unwrap();
        assert!(
            done.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&done.stdout),
            String::from_utf8_lossy(&done.stderr)
        );
        let h = H5::open(&result).unwrap();
        if warm {
            let path = format!("{BLOCKS}/Base Output/Summary Output/2D Flow Areas/Mesh");
            let (shape, data) = h
                .f32_array(&format!("{path}/Starting Differences Velocity"))
                .unwrap();
            let mut rows = data.chunks_exact(shape[1] as usize);
            assert!(rows.next().unwrap().iter().all(|v| v.to_bits() == 0));
            let first = rows.next().unwrap();
            assert!(first.iter().any(|&v| v != 0.0));
            assert_eq!(rows.next().unwrap(), first);
            continue;
        }
        let check_cells = |root: &str| {
            for name in [
                "Inner Max Volume Residual Cell",
                "Outer Max Water Surface Correction Cell",
            ] {
                assert_eq!(h.i32_array(&format!("{root}/{name}")).unwrap().1[0], -1);
            }
        };
        check_cells(&format!("{BLOCKS}/Computation Block/2D Flow Areas/Mesh"));
        for block in ["Base Output", "DSS Hydrograph Output"] {
            let root = format!("{BLOCKS}/{block}/Unsteady Time Series/2D Flow Areas/Mesh");
            let read = |name: &str| h.f32_array(&format!("{root}/{name}")).unwrap().1;
            check_cells(&format!("{root}/Computations"));
            assert_eq!(read("Computations/Percent Active Cells")[0], 100.);
            if elm {
                continue;
            }
            let line = |suffix: &str| read(&format!("Boundary Conditions/In{suffix}"));
            let stage = if wet { 101. } else { 100. };
            let stages = line(" - Stage per Face");
            assert_eq!(&stages[..2], &[stage; 2]);
            if !wet {
                assert_eq!(&stages[2..4], &[100.25; 2]);
            }
            let flow = line("");
            assert_eq!(flow[0], stage);
            assert_eq!(flow[1].to_bits(), 0);
            assert_eq!(flow[3].to_bits(), 0);
            let faces = line(" - Flow per Face");
            assert!(faces[..2].iter().all(|q| q.to_bits() == 0));
            // Native negates the individual face flows on a solved step only.
            let bits = if wet { (-0.0_f32).to_bits() } else { 0 };
            assert!(faces[2..4].iter().all(|q| q.to_bits() == bits));
            assert!(faces.iter().any(|&q| q > 0.));
            if wet {
                assert_eq!(read("Boundary Conditions/Out")[1].to_bits(), 0);
                assert_eq!(
                    &read("Boundary Conditions/Out - Stage per Face")[..2],
                    &[101.; 2]
                );
            }
        }
        if elm {
            continue;
        }
        // Faces 0 and 1 are the inlet. The base rows alternate between dry, flowing and stopped.
        for name in [
            "Unsteady Time Series/2D Flow Areas/Mesh/Face Velocity",
            "Summary Output/2D Flow Areas/Mesh/Starting Differences Velocity",
        ] {
            let (shape, data) = h
                .f32_array(&format!("{BLOCKS}/Base Output/{name}"))
                .unwrap();
            let base = name.starts_with("Unsteady");
            assert_eq!(shape[0], if base { 4 } else { 3 });
            for (index, row) in data.chunks_exact(shape[1] as usize).enumerate() {
                if base && index == 2 {
                    assert!(row[..2].iter().any(|&v| v != 0.));
                    continue;
                }
                assert!(row[..2].iter().all(|v| v.to_bits() == 0), "{name}");
            }
        }
    }
}
