//! The fast chunked read (`chunked::read_v1_deflate`) returns exactly the bytes `hdf5-reader`'s
//! `read_raw_bytes` does, on every dataset it accepts.
//!
//! - A synthetic file from the writer: edge chunks, ranks 1 to 3, one-row chunks (the native
//!   `XSEC Value` layout), deflate and unfiltered storage, and the native result chunking.
//! - Real files when `FAST_UNSTEADY_CHUNKED_FILES` lists them (separated by `;`): every
//!   dataset of each, so a native plan HDF exercises HEC-RAS's own layouts.

use fast_unsteady_h5::build::f32_dataset;
use fast_unsteady_h5::chunked::read_v1_deflate;
use fast_unsteady_h5::{File, Storage, write_new};
use hdf5_reader::Hdf5File;
use hdf5_reader::group::Group;
use std::path::Path;

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("fu-h5-chunked-{}-{name}", std::process::id()));
    let _ = std::fs::remove_file(&d);
    d
}

/// Every dataset of a file, by path: (accepted by the fast path, compared).
fn check_file(path: &Path) -> (usize, usize) {
    let file = Hdf5File::from_vec(std::fs::read(path).unwrap()).unwrap();
    let mut accepted = 0;
    let mut total = 0;
    fn walk(file: &Hdf5File, g: Group, at: &str, accepted: &mut usize, total: &mut usize) {
        let (groups, datasets) = g.members().unwrap();
        for d in datasets {
            *total += 1;
            let name = format!("{at}/{}", d.name());
            if let Some(fast) = read_v1_deflate(file, &d) {
                *accepted += 1;
                let reference = d.read_raw_bytes().unwrap();
                assert!(fast == reference, "{name}: fast chunked read differs");
            }
        }
        for child in groups {
            let name = format!("{at}/{}", child.name());
            walk(file, child, &name, accepted, total);
        }
    }
    walk(
        &file,
        file.root_group().unwrap(),
        "",
        &mut accepted,
        &mut total,
    );
    (accepted, total)
}

#[test]
fn fast_chunked_read_matches_the_reader_on_written_layouts() {
    let mut f = File::default();
    let values = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32).sin() * 1e3).collect() };
    // (shape, chunk, deflate)
    let cases: [(&[u64], &[u64], Option<u32>); 12] = [
        (&[1000, 23], &[1, 23], Some(1)),
        (&[1000, 23], &[64, 23], Some(1)),
        (&[1001, 7], &[100, 3], Some(6)),
        (&[37], &[10], Some(1)),
        (&[37], &[10], None),
        (&[5, 6, 7], &[2, 4, 3], Some(1)),
        (&[433, 4026], &[12, 4026], Some(1)),
        // Cross the tiled scratch batch boundary with two clipped dimensions.
        (&[1031, 1031], &[64, 127], None),
        // One column per chunk, as HEC-RAS stores its property tables: small (read by one
        // thread), then large enough for the codec pool, in many bands and in one.
        (&[1001, 4], &[100, 1], Some(1)),
        (&[90_001, 4], &[137, 1], Some(1)),
        (&[90_001, 4], &[100_000, 1], Some(1)),
        // Chunks two columns wide, the last one past the end of the row.
        (&[501, 3], &[10, 2], Some(1)),
    ];
    for (i, (shape, chunk, deflate)) in cases.iter().enumerate() {
        let n = shape.iter().product::<u64>() as usize;
        let mut d = f32_dataset(&format!("Data/case{i}"), shape, &values(n), Vec::new());
        d.storage = Storage {
            chunks: Some(chunk.to_vec()),
            deflate: *deflate,
            shuffle: false,
        };
        f.datasets.push(d);
    }
    let path = scratch("layouts.hdf");
    write_new(&f, &path).unwrap();
    let (accepted, total) = check_file(&path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(total, cases.len());
    assert_eq!(
        accepted,
        cases.len(),
        "every written layout takes the fast path"
    );
}

#[test]
fn fast_chunked_read_matches_the_reader_on_listed_files() {
    let Ok(list) = std::env::var("FAST_UNSTEADY_CHUNKED_FILES") else {
        eprintln!("skipping: set FAST_UNSTEADY_CHUNKED_FILES");
        return;
    };
    for path in list.split(';').filter(|p| !p.is_empty()) {
        let (accepted, total) = check_file(Path::new(path));
        eprintln!("{path}: {accepted} of {total} datasets on the fast path, all equal");
        assert!(accepted > 0, "{path}: no dataset took the fast path");
    }
}
