//! Runs a prepared HEC-RAS 2025 file and writes the saved rows as raw little-endian `f32`:
//! `ras2025_probe in.r2r.h5 [out.bin [threads | device=N]]`. Depth, velocity and flow of the mesh come first,
//! then flow, velocity and outside depth of the culverts.
use fast_unsteady_swe_mode2::{PhysicsMode, UnqualifiedMode2Token, ras2025};
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let p = ras2025::load(args[1].as_ref()).unwrap_or_else(|e| panic!("{e}"));
    let token = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(
        PhysicsMode::Ras2025Explicit,
    );
    let how = args.get(3).map_or("1", String::as_str);
    let r = match how.strip_prefix("device=") {
        Some(n) => ras2025::gpu::run_on_device(&token, &p, n.parse().expect("device")),
        None => ras2025::run_on(&token, &p, how.parse().expect("threads")),
    }
    .unwrap_or_else(|e| panic!("{e}"));
    println!(
        "cells {} faces {} steps {} warm-up {} retries {} refined {} not entered {:.4e} rain {:e} missed {:e} volume error {:e} wall {:.3} s",
        p.mesh.nc,
        p.mesh.nf,
        r.steps,
        r.warm_up_steps,
        r.retries,
        r.refined,
        r.ledger.not_entered,
        r.ledger.rain,
        r.ledger.rain_missed,
        r.volume_error(),
        r.wall_s
    );
    if let Some(out) = args.get(2) {
        let mut f = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
        for rows in [
            &r.rows.depth,
            &r.rows.velocity,
            &r.rows.flow,
            &r.rows.culvert_flow,
            &r.rows.culvert_velocity,
            &r.rows.culvert_depth,
        ] {
            for v in rows.iter().flatten() {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
    }
}
