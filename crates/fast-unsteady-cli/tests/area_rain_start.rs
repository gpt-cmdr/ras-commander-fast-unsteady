//! An area rain record must not suppress the first row of an unramped inflow.
#![cfg(feature = "faer")]

#[path = "common/channel.rs"]
mod channel;
mod common;

use channel::{SWE_KEY, Scratch, area_rain, courant, plan, swe, text, write_plan};
use fast_unsteady_bundle::hdf::H5;

fn run_start(
    dir: &std::path::Path,
    elm: bool,
    adaptive: bool,
    pool: Option<f32>,
    start: f32,
) -> std::process::Output {
    let mut file = plan(&[start, 60., 70., 80., 90.]);
    area_rain(&mut file);
    if elm {
        swe(&mut file);
    }
    if adaptive {
        courant(&mut file);
    }
    let input = write_plan(dir, &file);
    if let Some(level) = pool {
        let path = dir.join("Channel.b01");
        let header = std::fs::read_to_string(&path).unwrap();
        std::fs::write(path, header.replace("3.1E+38", &level.to_string())).unwrap();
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
        "--allow-unqualified-feature",
        "bc.2d_precipitation_hydrograph",
    ]);
    if elm {
        command.args(["--allow-unqualified-feature", SWE_KEY]);
    }
    command.output().unwrap()
}

#[test]
fn unramped_inflow_with_area_rain_reports_the_start_without_advancing_the_mesh() {
    let scratch = Scratch::new("area-rain-start");
    for (elm, adaptive) in [(false, false), (false, true), (true, false), (true, true)] {
        for pool in [false, true] {
            let dir = scratch.path(&format!("elm-{elm}-adaptive-{adaptive}-pool-{pool}"));
            let done = run_start(&dir, elm, adaptive, pool.then_some(101.), 50.);
            assert!(
                done.status.success(),
                "{dir:?}\n{}\n{}",
                String::from_utf8_lossy(&done.stdout),
                String::from_utf8_lossy(&done.stderr)
            );
            let inlet = if pool { 101. } else { 100. };
            let outlet = if pool { 101. } else { 97.3 };
            let result = dir.join("result.hdf");
            let h = H5::open(&result).unwrap();
            for block in ["Base Output", "DSS Hydrograph Output"] {
                let root = format!(
                    "Results/Unsteady/Output/Output Blocks/{block}/Unsteady Time Series/2D Flow Areas/Mesh"
                );
                let read = |name: &str| h.f32_array(&format!("{root}/{name}")).unwrap().1;
                let line = |name: &str| read(&format!("Boundary Conditions/{name}"));
                // Both faces have the same section. The line gets the full start value.
                let inflow = line("In");
                assert_eq!(&inflow[..2], &[inlet, 50.]);
                assert_eq!(&line("In - Stage per Face")[..2], &[inlet; 2]);
                assert_eq!(&line("In - Flow per Face")[..2], &[25.; 2]);
                assert_eq!(&line("Out")[..2], &[outlet, 0.]);
                assert_eq!(&line("Out - Stage per Face")[..2], &[outlet; 2]);
                assert_eq!(&line("Out - Flow per Face")[..2], &[0.; 2]);
                assert_eq!(inflow[3], if block == "Base Output" { 70. } else { 60. });
                if block == "Base Output" {
                    assert_eq!(read("Computations/Percent Active Cells")[0], 100.);
                    assert_eq!(read("Computations/Time Step")[0], 30.);
                    let rain = read("Cell Cumulative Precipitation Depth");
                    assert_eq!(rain[0], 0.);
                    assert!(rain.iter().any(|&depth| depth > 0.));
                    assert_eq!(read("Water Surface")[0], inlet);
                    let (dims, velocity) = h.f32_array(&format!("{root}/Face Velocity")).unwrap();
                    let (initial, later) = velocity.split_at(dims[1] as usize);
                    assert!(initial.iter().all(|v| v.to_bits() == 0));
                    assert!(later.iter().any(|v| *v != 0.));
                }
            }
        }
    }
}

#[test]
fn initial_withdrawal_with_area_rain_needs_a_diffusion_wave_pool() {
    let scratch = Scratch::new("area-rain-withdrawal");
    let wet = scratch.path("wet");
    let done = run_start(&wet, false, false, Some(101.), -10.);
    assert!(
        done.status.success(),
        "{}",
        String::from_utf8_lossy(&done.stdout)
    );
    let h = H5::open(&wet.join("result.hdf")).unwrap();
    let path = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Mesh/Boundary Conditions/In";
    assert_eq!(&h.f32_array(path).unwrap().1[..2], &[101., -10.]);
    assert_eq!(
        &h.f32_array(&format!("{path} - Flow per Face")).unwrap().1[..2],
        &[-5.; 2]
    );
    // The lowest bed is 97.3 ft. Neither an elevation below it nor one
    // exactly at it supplies any water for an initial withdrawal.
    for (elm, pool) in [
        (false, None),
        (false, Some(90.)),
        (false, Some(97.3)),
        (true, None),
        (true, Some(101.)),
    ] {
        let dir = scratch.path(&format!("elm-{elm}-pool-{pool:?}"));
        let refused = run_start(&dir, elm, false, pool, -10.);
        let verdict = String::from_utf8_lossy(&refused.stdout);
        assert_eq!(refused.status.code(), Some(3), "{verdict}");
        assert!(
            verdict.contains("bc.precip_hydrograph_out_of_scope"),
            "{verdict}"
        );
        assert!(!dir.join("result.hdf").exists());
    }
}
