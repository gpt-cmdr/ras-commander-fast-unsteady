//! Two solves of one plan by one build write the same file, byte for byte. One line may differ:
//! the engine's own run time, in the compute messages (and their RTF twin) of a plan with a
//! finite-difference reach
//! (docs/results-schema.md, "Repeated runs"). `harness/tree_compare.py` allows the same line and
//! nothing else.

#[cfg(feature = "faer")]
#[path = "common/channel.rs"]
mod channel;
mod common;

use fast_unsteady_h5::image::{read_image, read_image_passthrough};
use fast_unsteady_h5::{H5Type, writer};
use std::path::Path;

const MESSAGES: &str = "Results/Summary/Compute Messages (text)";
const WALL_TIME: &str = "Engine wall time (s): ";

/// Solves `plan` into `out` with `io_threads` threads compressing the file.
fn solve(plan: &Path, out: &Path, io_threads: &str) {
    let done = common::cli()
        .arg("solve")
        .arg(plan)
        .arg("--out")
        .arg(out)
        .env("FAST_UNSTEADY_IO_THREADS", io_threads)
        .output()
        .expect("start fast-unsteady");
    assert!(
        matches!(done.status.code(), Some(0 | 4)),
        "{}{}",
        String::from_utf8_lossy(&done.stdout),
        String::from_utf8_lossy(&done.stderr)
    );
}

/// The file encoded again with its stored chunks as they are and the run time blanked. A longer
/// or shorter time also changes the length of the message text, the size of its compressed chunk
/// and so the addresses after it, which encoding again evens out.
fn without_wall_time(path: &Path) -> Vec<u8> {
    let decoded = read_image(path).unwrap();
    let messages = decoded.datasets.iter().find(|d| d.name == MESSAGES);
    let text = String::from_utf8(messages.expect("compute messages").data.clone()).unwrap();
    let lines: Vec<&str> = text.split("\r\n").collect();
    let timed: Vec<&&str> = lines.iter().filter(|l| l.starts_with(WALL_TIME)).collect();
    assert_eq!(timed.len(), 1, "{text}");
    let seconds: f64 = timed[0][WALL_TIME.len()..].parse().expect("a run time");
    assert!(seconds > 0.0, "the run time is measured: {}", timed[0]);
    let blanked = text.replace(*timed[0], WALL_TIME);

    let mut image = read_image_passthrough(path, &[]).unwrap();
    let messages = image.datasets.iter_mut().find(|d| d.name == MESSAGES);
    let messages = messages.unwrap();
    messages.raw_chunks = None;
    messages.dtype = H5Type::Str {
        len: blanked.len() as u32,
    };
    messages.fill = vec![0; blanked.len()];
    messages.data = blanked.clone().into_bytes();
    // The RTF twin carries the same line; regenerate it from the blanked text.
    let rtf = fast_unsteady_results::rtf_of(&blanked);
    let rtf_ds = image
        .datasets
        .iter_mut()
        .find(|d| d.name == "Results/Summary/Compute Messages (rtf)")
        .expect("compute messages (rtf)");
    rtf_ds.raw_chunks = None;
    rtf_ds.dtype = H5Type::Str {
        len: rtf.len() as u32,
    };
    rtf_ds.fill = vec![0; rtf.len()];
    rtf_ds.data = rtf.into_bytes();
    writer::encode(&image)
}

/// This plan has no finite-difference reach, so nothing at all may differ.
#[cfg(feature = "faer")]
#[test]
fn a_2d_plan_gives_the_same_file_again() {
    let scratch = channel::Scratch::new("repeat");
    let plan = channel::plan(&channel::wave(400.0));
    let plan = channel::write_plan(&scratch.path("plan"), &plan);
    let files: Vec<Vec<u8>> = ["1", "4", "4"]
        .iter()
        .enumerate()
        .map(|(run, io_threads)| {
            let out = scratch.path(&format!("{run}.hdf"));
            solve(&plan, &out, io_threads);
            std::fs::read(out).unwrap()
        })
        .collect();
    // The permanent provenance record is part of those identical bytes: its banner heads
    // the compute messages of the repeated files.
    let decoded = read_image(&scratch.path("0.hdf")).unwrap();
    let messages = decoded
        .datasets
        .iter()
        .find(|d| d.name == MESSAGES)
        .unwrap();
    assert!(
        messages
            .data
            .starts_with(fast_unsteady_results::BANNER_PREFIX.as_bytes()),
        "the provenance banner opens the compute messages"
    );
    // Not assert_eq: it would print the files.
    assert!(files[0] == files[1], "one and four I/O threads");
    assert!(files[1] == files[2], "the same run again");
}

/// `FAST_UNSTEADY_JH_BUNDLE`: the plan HDF of JunctionHydraulics p04, a finite-difference plan.
#[test]
fn a_1d_plan_gives_the_same_file_again_but_for_its_run_time() {
    let Some(plan) = common::data_variable("FAST_UNSTEADY_JH_BUNDLE", "the repeated 1D solve")
    else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("fu-repeat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let files: Vec<Vec<u8>> = ["1", "4", "4", "4"]
        .iter()
        .enumerate()
        .map(|(run, io_threads)| {
            let out = dir.join(format!("{run}.hdf"));
            solve(Path::new(&plan), &out, io_threads);
            without_wall_time(&out)
        })
        .collect();
    let same = files.iter().all(|file| *file == files[0]);
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(same, "more than the run time differs");
}
