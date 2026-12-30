//! Streaming output memory does not grow with the number of output rows.
//!
//! A counting allocator (this test binary only) records the peak of live heap bytes while a
//! solve streams `T` rows of a few wide series through a stage, as the 2D drivers do: build a
//! row, send it, keep nothing. The peak at `T = 1000` must stay within a small margin of the
//! peak at `T = 50`. Holding the series in memory, as the unstaged path does, needs `T` rows per
//! series. The test prints both peaks and the in-memory size.
//!
//! The binary holds one test, so no other test allocates during the measurement.

use fast_unsteady_h5::build::f32_streamed_dataset;
use fast_unsteady_h5::stage::{Row, Sink, Stage, Streamed};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, layout, size) };
        if !q.is_null() {
            if size >= layout.size() {
                let live = LIVE.fetch_add(size - layout.size(), Ordering::Relaxed)
                    + (size - layout.size());
                PEAK.fetch_max(live, Ordering::Relaxed);
            } else {
                LIVE.fetch_sub(layout.size() - size, Ordering::Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const WIDTH: usize = 50_000;
const SERIES: [&str; 3] = ["Water Surface", "Face Velocity", "Face Flow"];

/// Stream `rows` rows of every series and publish the file. Returns the peak of live heap bytes
/// above the level at the start, through the solve and the final write.
fn peak_streaming(rows: usize) -> usize {
    let out = std::env::temp_dir().join(format!("fu-h5-memory-{}-{rows}.hdf", std::process::id()));
    let _ = std::fs::remove_file(&out);
    let template = Arc::new(fast_unsteady_h5::File::default());
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let stage = Stage::start(template.clone(), &out).unwrap();
    let generation = stage.during(|| {
        let sink = Sink::current().unwrap();
        let mut row = vec![0f32; WIDTH];
        for r in 0..rows {
            let batch = SERIES
                .iter()
                .enumerate()
                .map(|(s, name)| {
                    for (k, v) in row.iter_mut().enumerate() {
                        *v = ((r * 31 + k * 7 + s) % 1009) as f32 * 0.125;
                    }
                    Row::new(format!("Results/Area/{name}"), r, &row).unwrap()
                })
                .collect();
            sink.send(batch).unwrap();
        }
        sink.generation()
    });
    let mut image = template.as_ref().clone();
    let mut streamed = Vec::new();
    for name in SERIES {
        let path = format!("Results/Area/{name}");
        image.datasets.push(f32_streamed_dataset(
            &path,
            &[rows as u64, WIDTH as u64],
            Vec::new(),
        ));
        streamed.push(Streamed {
            path,
            generation,
            rows,
            width: WIDTH,
        });
    }
    let metrics = stage.finish(&image, &streamed).unwrap();
    assert_eq!(metrics.rows, rows * SERIES.len());
    let peak = PEAK.load(Ordering::Relaxed) - base;
    // The file holds every row.
    let file = fast_unsteady_h5::image::read_image(&out).unwrap();
    assert_eq!(file.datasets.len(), SERIES.len());
    for d in &file.datasets {
        assert_eq!(d.shape.as_deref(), Some(&[rows as u64, WIDTH as u64][..]));
        assert_eq!(d.data.len(), rows * WIDTH * 4);
    }
    drop(file);
    std::fs::remove_file(&out).unwrap();
    peak
}

#[test]
fn streamed_output_memory_is_flat_in_the_row_count() {
    // Warm the codec pool and every pool thread's compressor outside the measurement: those
    // buffers are held per thread, not per row.
    let _ = peak_streaming(200);
    let short = peak_streaming(50);
    let long = peak_streaming(1000);
    let in_memory = 1000 * WIDTH * 4 * SERIES.len();
    let mib = |b: usize| b as f64 / (1 << 20) as f64;
    let extra_chunks = 950 * SERIES.len();
    eprintln!(
        "streaming peak above start: T=50 {:.2} MiB, T=1000 {:.2} MiB ({} bytes per added \
         {}-byte chunk); the T=1000 series in memory: {:.1} MiB (x2 with the tree copy)",
        mib(short),
        mib(long),
        long.saturating_sub(short) / extra_chunks,
        WIDTH * 4,
        mib(in_memory)
    );
    // Only the chunk index and its B-tree grow with the row count, by at most 1 KiB a chunk
    // (each chunk being 200 KB of values); the rows in flight (one batch queued, one being
    // compressed, one being built) do not.
    assert!(
        long <= short + short / 4 + extra_chunks * 1024,
        "peak grew with the row count: {short} -> {long} bytes"
    );
    assert!(
        long * 20 < in_memory,
        "{long} bytes is not bounded by a few rows"
    );
}
