//! Solve a standalone SWE-ELM plan with faer and take its peak water surface and depth in memory:
//! no result file is written.
//!
//! `envelope_in_memory <PLAN_HDF> [THREADS] [RAW_FILE]`. With RAW_FILE the peak water surface
//! goes there as little-endian f64, to check it against a result HDF.

use fast_unsteady_2d::route::{Backend, Engine, Switches, admission::Gate, solve_with};
use fast_unsteady_bundle::Bundle;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let plan = args
        .first()
        .ok_or("usage: envelope_in_memory PLAN_HDF [THREADS] [RAW_FILE]")?;
    let threads = args.get(1).map_or(Ok(1), |t| t.parse());
    let threads = threads.map_err(|e| format!("THREADS: {e}"))?;
    let start = Instant::now();
    let bundle = Bundle::open(Path::new(plan), None).map_err(|e| e.to_string())?;
    // The compositions of the benchmark plans that `solve` admits only by name.
    let mut switches = Switches {
        envelope_only: true,
        allow_swe_rain: true,
        allow_swe_area_rain: true,
        ..Switches::default()
    };
    for gate in [Gate::SweNormalDepth, Gate::SweCurveNumber] {
        switches.swe_gates = switches.swe_gates.with(gate);
    }
    let solved = solve_with(
        &bundle,
        Engine::SweElm,
        Backend::Faer,
        threads,
        Default::default(),
        Default::default(),
        switches,
    )?
    .solved()?;
    for area in &solved.envelopes {
        let peak = |values: &[f64]| values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        println!(
            "{}: {} cells, highest water surface {} ft, greatest depth {} ft",
            area.area,
            area.maximum_water_surface.len(),
            peak(&area.maximum_water_surface),
            peak(&area.maximum_depth),
        );
    }
    println!(
        "run {:.2} s, total {:.2} s, no file written",
        solved.run_s,
        start.elapsed().as_secs_f64()
    );
    if let Some(path) = args.get(2) {
        let values = solved
            .envelopes
            .iter()
            .flat_map(|a| a.maximum_water_surface.iter());
        let raw: Vec<u8> = values.flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, raw).map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}
