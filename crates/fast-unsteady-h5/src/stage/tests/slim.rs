//! Synthetic rows only. Exercise the actual stage, HDF5 indexes and reader.
use super::*;
use crate::build::{f32_dataset, f32_streamed_dataset};
use crate::image::{read_image, read_image_passthrough};
use crate::slim::{FIM_SLIM_SERIES_ROOT, FIM_SLIM_SUMMARY_ROOT, apply_fim_slim_with_beds};

fn scratch() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("slim-stage-{}-{id}.h5", std::process::id()))
}

fn compare(rows: usize, policy: FimSlimPolicy) {
    let width = 16_391;
    let shape = [rows as u64, width as u64];
    let beds: Vec<_> = (0..width).map(|i| 90.12345 + (i % 13) as f32).collect();
    let config = SlimStage {
        policy: policy.clone(),
        beds: Some(Arc::new(BTreeMap::from([("Mesh".into(), beds.clone())]))),
    };
    let dest = scratch();
    let stage = Stage::start_slim(
        Arc::default(),
        &dest,
        StageOptions::default(),
        config.clone(),
    )
    .unwrap();
    let sink = stage.during(|| Sink::current().unwrap());
    let mut expected = File::default();
    let mut actual = File::default();
    let mut streamed = Vec::new();
    for leaf in ["Water Surface", "Depth", "Face Flow"] {
        let path = format!("{FIM_SLIM_SERIES_ROOT}/Mesh/{leaf}");
        let values: Vec<_> = (0..rows * width)
            .map(|i| {
                let bed = if leaf == "Water Surface" {
                    beds[i % width]
                } else {
                    0.0
                };
                match i % 11 {
                    0 => bed - 0.25,
                    1 => -0.0,
                    2 => f32::from_bits(0x7fc0_0123),
                    3 => f32::INFINITY,
                    _ => bed + (i % 157) as f32 * 0.00123,
                }
            })
            .collect();
        for (r, row) in values.chunks_exact(width).enumerate() {
            sink.send(vec![sink.row(path.clone(), r, row).unwrap().unwrap()])
                .unwrap();
        }
        expected
            .datasets
            .push(f32_dataset(&path, &shape, &values, vec![]));
        actual
            .datasets
            .push(f32_streamed_dataset(&path, &shape, vec![]));
        streamed.push(Streamed {
            path,
            rows,
            width,
            generation: sink.generation(),
        });
        if leaf != "Face Flow" {
            let mut summary = values[..width].to_vec();
            summary.resize(2 * width, 0.1234567);
            let d = f32_dataset(
                &format!("{FIM_SLIM_SUMMARY_ROOT}/Mesh/Maximum {leaf}"),
                &[2, width as u64],
                &summary,
                vec![],
            );
            expected.datasets.push(d.clone());
            actual.datasets.push(d);
        }
    }
    let beds = config.beds.as_deref();
    let expected_stats = apply_fim_slim_with_beds(&mut expected, &policy, beds);
    let mut stats = apply_fim_slim_with_beds(&mut actual, &policy, beds);
    let metrics = stage.finish(&actual, &streamed).unwrap();
    stats.add_values(&metrics.slim_values);
    assert_eq!(expected_stats, stats);
    assert!(stats.canonicalized_dry_values > 0);
    assert_eq!(stats.quantized_values > 0, policy.quantize_ft.is_some());
    assert_eq!(stats.rechunked_summaries, 2);
    let decoded = read_image(&dest).unwrap();
    let reference = scratch();
    crate::write_new(&expected, &reference).unwrap();
    let raw = read_image_passthrough(&dest, &[]).unwrap();
    let raw_reference = read_image_passthrough(&reference, &[]).unwrap();
    assert_eq!(raw.datasets.len(), raw_reference.datasets.len());
    for (a, b) in raw.datasets.iter().zip(&raw_reference.datasets) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.storage, b.storage);
        assert_eq!(a.raw_chunks, b.raw_chunks, "{}", a.name);
    }
    for d in &expected.datasets {
        let got = decoded.datasets.iter().find(|s| s.name == d.name).unwrap();
        assert_eq!(got.shape, d.shape);
        assert_eq!(got.storage, d.storage);
        assert!(got.data == d.data, "decoded bits differ in {}", d.name);
        if d.name.starts_with(FIM_SLIM_SERIES_ROOT) {
            assert_eq!(
                got.storage.chunks,
                Some(vec![
                    policy.time_chunk_steps.min(rows as u64),
                    policy.space_chunk_size
                ])
            );
            assert_eq!(got.storage.shuffle, policy.deflate_level > 0);
            assert_eq!(
                got.storage.deflate,
                (policy.deflate_level > 0).then_some(policy.deflate_level)
            );
        } else {
            assert_eq!(
                &got.data[width * 4..width * 4 + 4],
                &0.1234567f32.to_le_bytes()
            );
        }
    }
    std::fs::remove_file(dest).unwrap();
    std::fs::remove_file(reference).unwrap();
}

#[test]
fn exact_tiles_and_edge_padding_match_the_in_memory_encoder() {
    for rows in [1, 17, 32, 35] {
        for quantize_ft in [None, Some(0.0001)] {
            compare(
                rows,
                FimSlimPolicy {
                    quantize_ft,
                    ..Default::default()
                },
            );
        }
    }
    compare(
        17,
        FimSlimPolicy {
            deflate_level: 0,
            ..Default::default()
        },
    );
    compare(
        13,
        FimSlimPolicy {
            time_chunk_steps: 5,
            space_chunk_size: 4096,
            deflate_level: 7,
            ..Default::default()
        },
    );
}

fn peak(rows: usize) -> usize {
    let width = 16_391;
    let dest = scratch();
    let policy = FimSlimPolicy::default();
    let stage = Stage::start_slim(
        Arc::default(),
        &dest,
        StageOptions::default(),
        SlimStage {
            policy: policy.clone(),
            beds: None,
        },
    )
    .unwrap();
    let sink = stage.during(|| Sink::current().unwrap());
    let path = format!("{FIM_SLIM_SERIES_ROOT}/Mesh/Water Surface");
    let values = vec![1.0; width];
    for r in 0..rows {
        sink.send(vec![sink.row(path.clone(), r, &values).unwrap().unwrap()])
            .unwrap();
    }
    let mut image = File::default();
    image.datasets.push(f32_streamed_dataset(
        &path,
        &[rows as u64, width as u64],
        vec![],
    ));
    apply_fim_slim_with_beds(&mut image, &policy, None);
    let metrics = stage
        .finish(
            &image,
            &[Streamed {
                path,
                generation: sink.generation(),
                rows,
                width,
            }],
        )
        .unwrap();
    assert_eq!(metrics.rows, rows);
    std::fs::remove_file(dest).unwrap();
    metrics.peak_band_bytes / 4
}

#[test]
fn the_same_band_is_reused_for_ten_times_as_many_rows() {
    assert_eq!(peak(16), 16 * 16_391);
    assert_eq!(peak(160), 16 * 16_391);
}

#[test]
fn a_gap_cannot_publish_a_partial_band() {
    let dest = scratch();
    let policy = FimSlimPolicy::default();
    let stage = Stage::start_slim(
        Arc::default(),
        &dest,
        StageOptions::default(),
        SlimStage {
            policy: policy.clone(),
            beds: None,
        },
    )
    .unwrap();
    let sink = stage.during(|| Sink::current().unwrap());
    let path = format!("{FIM_SLIM_SERIES_ROOT}/Mesh/Water Surface");
    for r in [0, 2] {
        sink.send(vec![sink.row(path.clone(), r, &[0.0]).unwrap().unwrap()])
            .unwrap();
    }
    let mut image = File::default();
    image
        .datasets
        .push(f32_streamed_dataset(&path, &[2, 1], vec![]));
    apply_fim_slim_with_beds(&mut image, &policy, None);
    let result = stage.finish(
        &image,
        &[Streamed {
            path,
            generation: sink.generation(),
            rows: 2,
            width: 1,
        }],
    );
    assert!(result.unwrap_err().to_string().contains("incomplete"));
    assert!(!dest.exists());
}
