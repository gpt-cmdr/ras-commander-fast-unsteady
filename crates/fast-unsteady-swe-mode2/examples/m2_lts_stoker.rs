//! Bore speed, mass and work of local time steps on Stoker's dam break over split cells, next to
//! the global explicit scheme. Prints a table and writes the records.
//!
//! usage: m2_lts_stoker <records.json> [N ...]
//!
//! Two questions, kept apart:
//!
//! * What do the level interfaces cost? The base cells take the same step in every run of a group
//!   (`nominal`: Courant 0.31 on the bore, the step of the Mode 2 gate): the split run on local steps
//!   is set against the uniform mesh at that step and the split mesh with every cell on the small one.
//! * What does the length of the step cost? `limit` runs step every cell as far as `cfl` allows; the
//!   uniform mesh on global steps shows the same error without any level.

use fast_unsteady_swe_mode2::lts::Stepping;
use fast_unsteady_swe_mode2::lts_problems::{StokerSpec, stoker_lts};
use fast_unsteady_swe_mode2::lts_real::LtsOnCpu;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("m2_lts_stoker <records.json> [N ...]");
    let mut sizes: Vec<usize> = args.map(|a| a.parse().expect("a number")).collect();
    if sizes.is_empty() {
        sizes = vec![200, 400, 800];
    }
    let mut records = Vec::new();
    println!(
        "{:>5} {:>8} {:>8} {:>7} {:>2} {:>4} {:>5} {:>5} {:>5} {:>8} {:>6} {:>8} {:>9} {:>8} {:>5}",
        "N",
        "mesh",
        "step",
        "scheme",
        "L",
        "halo",
        "rings",
        "front",
        "cfl",
        "bore %",
        "width",
        "|dh| ft",
        "updates/c",
        "mass",
        "back"
    );
    for n in sizes {
        // microseconds of a base cell's step at the nominal Courant number
        let nominal = 62_500 * 200 / n as u64;
        let split = StokerSpec::split(n);
        let uniform = StokerSpec::uniform(n);
        let mut runs = vec![
            ("uniform", "nominal", Stepping::Global, 0, 1, 0, 0.85, 0.0),
            ("split", "nominal", Stepping::Global, 3, 1, 0, 0.85, 0.0),
            ("split", "nominal", Stepping::Local, 3, 1, 0, 0.85, 0.0),
            ("split", "nominal", Stepping::Local, 3, 2, 0, 0.85, 0.0),
        ];
        for cfl in [0.85, 0.8, 0.7, 0.6] {
            runs.push(("uniform", "limit", Stepping::Global, 0, 1, 0, cfl, 0.0));
            runs.push(("split", "limit", Stepping::Global, 0, 1, 0, cfl, 0.0));
            for l_max in [2, 3, 4, 5] {
                for rings in [0, 2, 4, 8] {
                    runs.push(("split", "limit", Stepping::Local, l_max, 1, rings, cfl, 0.0));
                }
                for front in [0.05, 0.1, 0.2, 0.5] {
                    runs.push(("split", "limit", Stepping::Local, l_max, 1, 4, cfl, front));
                }
            }
        }
        for (mesh, step, stepping, l_max, halo, rings, cfl, front) in runs {
            let spec = if mesh == "split" { &split } else { &uniform };
            let (mut r, _) = stoker_lts(&LtsOnCpu, spec, |c| {
                c.stepping = stepping;
                c.l_max = l_max;
                c.halo = halo;
                c.rings = rings;
                c.front = front;
                c.f_cfl = cfl;
                if step == "nominal" {
                    c.fixed_period_us = Some(nominal);
                }
            })
            .expect("a run");
            r["mesh"] = mesh.into();
            r["step"] = step.into();
            let f = |k: &str| r[k].as_f64().unwrap_or(f64::NAN);
            println!(
                "{n:>5} {mesh:>8} {step:>8} {:>7} {l_max:>2} {halo:>4} {rings:>5} {front:>5} {cfl:>5} {:>+8.3} {:>6.2} {:>8.4} {:>9.1} {:>8.1e} {:>5}",
                stepping.name(),
                f("bore_error_pct"),
                f("front_width_cells"),
                f("mean_abs_depth_error_ft"),
                f("updates_per_cell"),
                f("mass_drift"),
                r["rollbacks"],
            );
            records.push(r);
        }
    }
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&records).expect("records"),
    )
    .expect("writes");
}
