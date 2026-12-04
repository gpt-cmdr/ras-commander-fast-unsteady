//! Bundle read timing (perf workstream): `readbench <PLAN_HDF> [DATASET...]`.
//!
//! Opens the file with the bundle reader and times each listed dataset's first and second
//! full read (the second one shows the reader's decoded-dataset cache). Prints one line per
//! dataset: path, bytes, first and second read in ms.

use fast_unsteady_bundle::hdf::H5;
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t = Instant::now();
    let h = H5::open(Path::new(&args[0])).expect("open");
    println!("open {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
    let defaults = [
        "Geometry/Cross Sections/Property Tables/XSEC Value",
        "Geometry/Cross Sections/Property Tables/XSEC Info",
        "Geometry/Cross Sections/Property Tables/Cell Value",
        "Geometry/Cross Sections/Flow Distribution/Conveyance",
    ];
    let list: Vec<&str> = if args.len() > 1 {
        args[1..].iter().map(String::as_str).collect()
    } else {
        defaults.to_vec()
    };
    for path in list {
        let read = || -> Option<usize> {
            match h.f32_array(path) {
                Ok((_, v)) => Some(v.len() * 4),
                Err(_) => h.i32_array(path).ok().map(|(_, v)| v.len() * 4),
            }
        };
        let t = Instant::now();
        let bytes = read();
        let first = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let _ = read();
        let second = t.elapsed().as_secs_f64() * 1e3;
        println!("{path} bytes={bytes:?} first={first:.3} ms second={second:.3} ms");
    }
}
