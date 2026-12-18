//! HDF I/O A/B harness for the results path (perf workstream).
//!
//! `iobench <HDF> <OUT_DIR> [REPEAT]` rebuilds the image a solve writes: the plan part copied
//! as stored chunks (`read_image_passthrough`), and the `Results` subtree decoded, as the
//! results writer hands it over. It times each phase, writes the file, and checks that every
//! dataset of the written file decodes to the same bytes as the source. Prints one JSON line.
//!
//! Compressed bytes may differ between deflate backends; the decoded values may not.

use fast_unsteady_h5::{File, build, image, writer};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The image a solve writes, and the decode and passthrough read times.
fn solve_image(src: &Path) -> (File, f64, f64) {
    let t = Instant::now();
    let decoded = image::read_image(src).expect("read_image");
    let decode_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut img = image::read_image_passthrough(src, &["Results"]).expect("passthrough");
    let passthrough_s = t.elapsed().as_secs_f64();
    img.datasets.extend(
        decoded
            .datasets
            .into_iter()
            .filter(|d| d.name.starts_with("Results/")),
    );
    img.group_attrs.extend(
        decoded
            .group_attrs
            .into_iter()
            .filter(|(p, _)| p == "Results" || p.starts_with("Results/")),
    );
    // IOBENCH_RECHUNK: chunk the Results series as the results writer now does.
    if std::env::var_os("IOBENCH_RECHUNK").is_some() {
        for d in img.datasets.iter_mut().filter(|d| d.raw_chunks.is_none()) {
            if let (Some(shape), Some(_)) = (&d.shape, &d.storage.chunks) {
                d.storage.chunks = Some(build::result_chunks(shape, d.dtype.size() as usize));
            }
        }
    }
    (img, decode_s, passthrough_s)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let src = PathBuf::from(&args[0]);
    let out_dir = PathBuf::from(&args[1]);
    let repeat: usize = args.get(2).map_or(3, |s| s.parse().unwrap());
    std::fs::create_dir_all(&out_dir).unwrap();
    let (mut decode, mut pass, mut encode, mut write) = (vec![], vec![], vec![], vec![]);
    let mut results_bytes = 0;
    let mut last = PathBuf::new();
    for i in 0..repeat.max(1) {
        let (img, d, p) = solve_image(&src);
        results_bytes = img
            .datasets
            .iter()
            .filter(|d| d.raw_chunks.is_none())
            .map(|d| d.data.len())
            .sum::<usize>();
        decode.push(d);
        pass.push(p);
        let t = Instant::now();
        let bytes = writer::encode(&img);
        encode.push(t.elapsed().as_secs_f64());
        drop(bytes);
        last = out_dir.join(format!("iobench-{i}.hdf"));
        let _ = std::fs::remove_file(&last);
        let t = Instant::now();
        fast_unsteady_h5::write_new(&img, &last).unwrap();
        write.push(t.elapsed().as_secs_f64());
    }
    // Every dataset of the written file decodes to the source's bytes.
    let a = image::read_image(&src).unwrap();
    let b = image::read_image(&last).unwrap();
    let mut mismatched = Vec::new();
    for d in &a.datasets {
        match b.datasets.iter().find(|e| e.name == d.name) {
            Some(e) if e.data == d.data && e.shape == d.shape && e.dtype == d.dtype => {}
            _ => mismatched.push(d.name.clone()),
        }
    }
    if b.datasets.len() != a.datasets.len() {
        mismatched.push(format!(
            "dataset count {} vs {}",
            b.datasets.len(),
            a.datasets.len()
        ));
    }
    let size = std::fs::metadata(&last).unwrap().len();
    println!(
        "{{\"input\":{:?},\"repeat\":{},\"datasets\":{},\"results_raw_bytes\":{},\"output_bytes\":{},\"decode_all_s\":{:.6},\"passthrough_read_s\":{:.6},\"encode_s\":{:.6},\"encode_write_s\":{:.6},\"mismatched\":{:?},\"rayon_threads\":{:?}}}",
        src.display().to_string(),
        decode.len(),
        a.datasets.len(),
        results_bytes,
        size,
        median(decode),
        median(pass),
        median(encode),
        median(write),
        mismatched,
        std::env::var("RAYON_NUM_THREADS").unwrap_or_default(),
    );
    if std::env::var_os("IOBENCH_KEEP").is_none() {
        for i in 0..repeat.max(1) {
            let _ = std::fs::remove_file(out_dir.join(format!("iobench-{i}.hdf")));
        }
    }
    if !mismatched.is_empty() {
        std::process::exit(1);
    }
}
